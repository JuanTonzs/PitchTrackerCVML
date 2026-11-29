import os
import shutil
import subprocess
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
 
import cv2
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field
 
from pitch_pipeline import analyze, classify, pick_arc
from test_clip import COLOR_NAMES, locate_arcs, render_video, run_detection

WEIGHTS = Path(os.environ.get("BASEBALL_WEIGHTS", "weights/best.pt"))
PITCH_MODEL = Path(os.environ.get("PITCH_MODEL", "pitch_model_side.joblib"))
DEVICE = os.environ.get("BASEBALL_DEVICE")
IMGSZ = int(os.environ.get("BASEBALL_IMGSZ", "1280"))
MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB", "500"))
KEEP_HOURS = float(os.environ.get("KEEP_HOURS", "24"))
CORS_ORIGINS = os.environ.get(
    "CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000,http://localhost:5173"
).split(",")
DATA_DIR = Path(os.environ.get("BASEBALL_DATA", "api_data"))
ALLOWED_EXT = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"}
 
UPLOAD_DIR = DATA_DIR / "uploads"
JOB_DIR = DATA_DIR / "jobs"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
JOB_DIR.mkdir(parents=True, exist_ok=True)
 
PITCH_NAMES = {
    "FB": "Fastball", "FF": "Four-seam fastball", "FT": "Two-seam fastball", "SI": "Sinker",
    "CT": "Cutter", "FC": "Cutter", "SL": "Slider", "CU": "Curveball", "KC": "Knuckle curve",
    "CH": "Changeup or splitter", "FS": "Splitter",
}
 

uploads: dict[str, dict] = {}
jobs: dict[str, "Job"] = {}
executor = ThreadPoolExecutor(max_workers=1)     
_model = None
_model_lock = threading.Lock()
 
 
def get_model():
    global _model
    with _model_lock:
        if _model is None:
            if not WEIGHTS.exists():
                raise FileNotFoundError(
                    f"The detector weights were not found at '{WEIGHTS}'. "
                    "Set BASEBALL_WEIGHTS to the path of your best.pt.")
            from ultralytics import YOLO
            _model = YOLO(str(WEIGHTS))
    return _model
 
 
class Job:
    def __init__(self, upload_id, plate, rubber, conf):
        self.id = uuid.uuid4().hex[:12]
        self.upload_id, self.plate, self.rubber, self.conf = upload_id, plate, rubber, conf
        self.status, self.stage, self.progress = "queued", "Waiting to start", 0.0
        self.result, self.error, self.video_path = None, None, None
        self.created = time.time()
 
    def public(self):
        return dict(id=self.id, status=self.status, stage=self.stage, progress=round(self.progress, 3),
                    result=self.result, error=self.error,
                    video_url=f"/api/jobs/{self.id}/video" if self.video_path else None)
 
 
class Point(BaseModel):
    x: float
    y: float
 
 
class JobRequest(BaseModel):
    upload_id: str
    plate_px: Point | None = None        
    rubber_px: Point | None = None     
    conf: float = Field(0.05, ge=0.01, le=0.9)
 
 

app = FastAPI(title="Pitch Tracker API")
app.add_middleware(CORSMiddleware, allow_origins=CORS_ORIGINS, allow_methods=["*"], allow_headers=["*"])
 
 
def probe_video(path: Path):
    cap = cv2.VideoCapture(str(path))
    try:
        ok, frame = cap.read()
        if not ok:
            return None
        h, w = frame.shape[:2]
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if fps <= 0 or frames <= 0:
            return None
        stamps = [cap.get(cv2.CAP_PROP_POS_MSEC)]
        for _ in range(30):
            if not cap.read()[0]:
                break
            stamps.append(cap.get(cv2.CAP_PROP_POS_MSEC))
        vfr = False
        if len(stamps) > 10 and stamps[-1] > stamps[0]:
            measured = 1000.0 * (len(stamps) - 1) / (stamps[-1] - stamps[0])
            vfr = abs(measured - fps) / fps > 0.05
        return dict(width=int(w), height=int(h), fps=float(fps), frame_count=frames,
                    duration_s=frames / fps, variable_frame_rate=bool(vfr))
    finally:
        cap.release()
 
 
def purge_expired():
    cutoff = time.time() - KEEP_HOURS * 3600
    for uid in [k for k, v in uploads.items() if v["created"] < cutoff]:
        Path(uploads[uid]["path"]).unlink(missing_ok=True)
        uploads.pop(uid, None)
    for jid in [k for k, v in jobs.items() if v.created < cutoff]:
        shutil.rmtree(JOB_DIR / jid, ignore_errors=True)
        jobs.pop(jid, None)
 
 
@app.get("/api/health")
def health():
    return dict(ok=True, weights_found=WEIGHTS.exists(), pitch_model_found=PITCH_MODEL.exists())
 
 
@app.post("/api/uploads")
async def create_upload(file: UploadFile):
    purge_expired()
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED_EXT:
        raise HTTPException(415, f"Unsupported file type '{ext}'. Use one of: {', '.join(sorted(ALLOWED_EXT))}.")
    upload_id = uuid.uuid4().hex[:12]
    dest = UPLOAD_DIR / f"{upload_id}{ext}"
    size, limit = 0, MAX_UPLOAD_MB * 1024 * 1024
    with dest.open("wb") as out:
        while chunk := await file.read(1024 * 1024):
            size += len(chunk)
            if size > limit:
                out.close()
                dest.unlink(missing_ok=True)
                raise HTTPException(413, f"That file is over the {MAX_UPLOAD_MB} MB limit. Trim the clip to the pitch.")
            out.write(chunk)
    info = probe_video(dest)
    if info is None:
        dest.unlink(missing_ok=True)
        raise HTTPException(422, "That file could not be read as a video. Try an .mp4 exported from your phone.")
    uploads[upload_id] = dict(path=str(dest), created=time.time(), name=file.filename, **info)
    return dict(upload_id=upload_id, name=file.filename, frame_url=f"/api/uploads/{upload_id}/frame", **info)
 
 
@app.get("/api/uploads/{upload_id}/frame")
def get_frame(upload_id: str, n: int = 0):
    up = uploads.get(upload_id)
    if up is None:
        raise HTTPException(404, "Upload not found. It may have expired; upload the clip again.")
    n = max(0, min(n, up["frame_count"] - 1))
    cap = cv2.VideoCapture(up["path"])
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, n)
        ok, frame = cap.read()
    finally:
        cap.release()
    if not ok:
        raise HTTPException(422, f"Could not read frame {n}.")
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return Response(buf.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "private, max-age=300"})
 
 
@app.post("/api/jobs")
def create_job(req: JobRequest):
    if req.upload_id not in uploads:
        raise HTTPException(404, "Upload not found. It may have expired; upload the clip again.")
    if (req.plate_px is None) != (req.rubber_px is None):
        raise HTTPException(422, "Mark both the plate and the rubber, or neither.")
    plate = (req.plate_px.x, req.plate_px.y) if req.plate_px else None
    rubber = (req.rubber_px.x, req.rubber_px.y) if req.rubber_px else None
    if plate and rubber and np.hypot(plate[0] - rubber[0], plate[1] - rubber[1]) < 100:
        raise HTTPException(422, "The plate and rubber marks are too close together. Mark the two ends of the pitch.")
    job = Job(req.upload_id, plate, rubber, req.conf)
    jobs[job.id] = job
    executor.submit(process_job, job.id)
    return dict(job_id=job.id)
 
 
@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "Job not found. It may have expired.")
    return job.public()
 
 
@app.get("/api/jobs/{job_id}/video")
def get_job_video(job_id: str):
    job = jobs.get(job_id)
    if job is None or not job.video_path or not Path(job.video_path).exists():
        raise HTTPException(404, "Video not available.")
    return FileResponse(job.video_path, media_type="video/mp4")
 
 

def encode_h264(src: Path, dst: Path):
    try:
        import imageio_ffmpeg
    except ImportError as e:
        raise RuntimeError("The imageio-ffmpeg package is not installed. Run: pip install imageio-ffmpeg") from e
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(src),
           "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",          # H.264 needs even dimensions
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(dst)]
    try:
        subprocess.run(cmd, check=True, capture_output=True)
    except subprocess.CalledProcessError as e:
        tail = (e.stderr or b"").decode(errors="replace").strip().splitlines()[-3:]
        raise RuntimeError("ffmpeg could not convert the video. " + " ".join(tail)) from e
 
 
def remove_quietly(path: Path, tries: int = 10):
    for _ in range(tries):
        try:
            path.unlink(missing_ok=True)
            return
        except OSError:
            time.sleep(0.2)
 
 
def arcs_dataframe(dets, arcs, fps):
    rows = []
    for k, a in enumerate(arcs, 1):
        for i in a["sel"]:
            fr, x, y, _, _, c = dets[i]
            rows.append(dict(arc_id=k, convincing=int(a["convincing"]), frame=int(fr),
                             time_s=fr / fps, x_px=float(x), y_px=float(y), conf=float(c)))
    return pd.DataFrame(rows)
 
 
def build_result(up, n_frames, dets, arcs, info, job):
    fps = up["fps"]
    result = dict(
        video=dict(width=up["width"], height=up["height"], fps=fps, frames=n_frames),
        detections=dict(total=int(len(dets)),
                        frames_with_ball_candidate=int(len(np.unique(dets[:, 0]))) if len(dets) else 0,
                        ignored_as_stationary=info["n_static"]),
        tracks=[dict(id=k, color=COLOR_NAMES[(k - 1) % len(COLOR_NAMES)], first_frame=a["first"],
                     last_frame=a["last"], points=a["n"], span_frames=a["span"],
                     coverage=round(a["coverage"], 3), speed_px_per_frame=round(a["speed_pf"], 1),
                     convincing=bool(a["convincing"])) for k, a in enumerate(arcs, 1)],
        selected_track=None, measurement=None, prediction=None, notes=[],
    )
    notes = result["notes"]
    if up.get("variable_frame_rate"):
        notes.append("This clip appears to have a variable frame rate (common in phone slow motion). "
                     "Speeds will be wrong until it is converted to a constant frame rate.")
    if not arcs:
        notes.append("No ball path was found. The model saw the ball in too few frames; try a closer, "
                     "better-lit clip with the ball against a plain background.")
        return result
    if not any(t["convincing"] for t in result["tracks"]):
        notes.append("None of the tracks is clearly better than chance, so treat the tracking as unreliable.")
 
    if job.plate is None:
        notes.append("Mark the plate and the pitching rubber to get speed, drop angle and the pitch guess.")
        return result
 
    g, arc_id = pick_arc(arcs_dataframe(dets, arcs, fps))
    result["selected_track"] = int(arc_id)
    feats, cal, warnings, diag = analyze(g, job.plate, job.rubber)
    notes.extend(warnings)
    if feats is None:
        return result
    result["measurement"] = dict(
        features={k: round(float(v), 3) for k, v in feats.items()},
        flight_covered=round(diag["coverage"], 3),
        calibration=dict(ft_per_px=round(cal["ft_per_px"], 5), tilt_deg=round(cal["tilt_deg"], 2),
                         mirrored=cal["mirrored"]),
    )
    if not PITCH_MODEL.exists():
        notes.append(f"No pitch model was found at '{PITCH_MODEL}', so the pitch type is not guessed. "
                     "Train one with: python pitch_classifier.py ./data/pitches.csv --feature-set side_shape "
                     "--out pitch_model_side.joblib")
        return result
    guess = classify(feats, str(PITCH_MODEL))
    if guess is None:
        notes.append("The pitch model needs measurements a side-view camera cannot provide. "
                     "Train it with --feature-set side_shape.")
        return result
    result["prediction"] = [dict(code=str(c), name=PITCH_NAMES.get(str(c), str(c)), probability=round(float(p), 4))
                            for c, p in guess]
    return result
 
 
def process_job(job_id: str):
    job = jobs[job_id]
    up = uploads[job.upload_id]
    out_dir = JOB_DIR / job.id
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        job.status, job.stage, job.progress = "running", "Loading the ball detector", 0.02
        model = get_model()
        total = max(up["frame_count"], 1)
 
        def on_frame(n):
            job.stage = "Finding the ball in each frame"
            job.progress = 0.05 + 0.65 * min(n / total, 1.0)
 
        dets, n_frames = run_detection(model, up["path"], job.conf, IMGSZ, DEVICE, on_frame)
 
        job.stage, job.progress = "Following the ball's path", 0.72
        arcs, info = locate_arcs(dets, up["fps"])
 
        job.stage, job.progress = "Drawing the tracking video", 0.78
        raw = out_dir / "raw.mp4"                                  
        try:
            render_video(up["path"], raw, dets, arcs, up["fps"])
            job.stage, job.progress = "Preparing the video for your browser", 0.9
            encode_h264(raw, out_dir / "tracked.mp4")
        finally:
            remove_quietly(raw)
 
        job.stage, job.progress = "Working out speed and pitch type", 0.96
        job.result = build_result(up, n_frames, dets, arcs, info, job)
        job.video_path = str(out_dir / "tracked.mp4")
        job.status, job.stage, job.progress = "done", "Done", 1.0
    except FileNotFoundError as e:
        job.status, job.error = "error", str(e)
    except Exception as e:                                        # report anything else to the page
        traceback.print_exc()                                     # full details in the uvicorn terminal
        job.status, job.error = "error", f"Analysis failed ({type(e).__name__}): {e}"
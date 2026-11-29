import argparse
import json
import os
import tempfile
 
import cv2
import joblib
import numpy as np
import pandas as pd
 
from pitch_classifier import PLATE_FRONT_FT, add_physics_features
from trajectory_features import COLS, SAMPLE_ROWS, START_Y_FT, track_features, true_path
 
RUBBER_Y_FT = 60.5             
RUBBER_Z_FT = 10 / 12             
 
 
def make_calibration(plate_px, rubber_px):
    flip = rubber_px[0] < plate_px[0]
    sgn = -1.0 if flip else 1.0
    P1 = complex(sgn * plate_px[0], -plate_px[1])
    P2 = complex(sgn * rubber_px[0], -rubber_px[1])
    Q1 = complex(PLATE_FRONT_FT, 0.0)
    Q2 = complex(RUBBER_Y_FT, RUBBER_Z_FT)
    A = (Q2 - Q1) / (P2 - P1)
 
    def to_feet(u, v):
        P = sgn * np.asarray(u, float) + 1j * (-np.asarray(v, float))
        Q = A * (P - P1) + Q1
        return Q.real, Q.imag
 
    info = dict(ft_per_px=float(abs(A)), tilt_deg=float(np.degrees(np.angle(A))), mirrored=bool(flip))
    return to_feet, info
 
 
# ---------------------------------------------------------------------------
# Step 2: choose which tracked arc is the pitch
# ---------------------------------------------------------------------------
def pick_arc(df, which=None):
    """test_clip.py can report several tracks (ball, hand...). Pick one."""
    if "arc_id" not in df.columns:
        return df.sort_values("frame"), None
    if which is not None:
        sub = df[df["arc_id"] == which]
        if sub.empty:
            raise SystemExit(f"No arc #{which}. Available: {sorted(df['arc_id'].unique())}")
        return sub.sort_values("frame"), which
    cand = df[df["convincing"] == 1] if "convincing" in df.columns else df
    if cand.empty:
        print("WARNING: no arc was marked convincing; choosing among all of them.")
        cand = df
    best, best_travel = None, -1.0
    for k, g in cand.groupby("arc_id"):
        g = g.sort_values("frame")
        travel = float(np.hypot(g["x_px"].iloc[-1] - g["x_px"].iloc[0], g["y_px"].iloc[-1] - g["y_px"].iloc[0]))
        if travel > best_travel:
            best, best_travel = k, travel
    return df[df["arc_id"] == best].sort_values("frame"), best
 
 
# ---------------------------------------------------------------------------
# Step 3: calibrate, fit, and sanity-check one pitch
# ---------------------------------------------------------------------------
def analyze(g, plate_px, rubber_px):
    to_feet, cal = make_calibration(plate_px, rubber_px)
    t = g["time_s"].values.astype(float)
    y_ft, z_ft = to_feet(g["x_px"].values, g["y_px"].values)    # x_px / y_px are the pixel column / row
    warnings = []
 
    if len(t) < 8:
        warnings.append(f"Only {len(t)} tracked points: the fit will be unreliable.")
    if np.polyfit(t, y_ft, 1)[0] > 0:
        warnings.append("The ball moves AWAY from the plate. Wrong arc (a batted ball?), or the plate "
                        "and rubber points are swapped.")
    span_lo, span_hi = max(y_ft.min(), PLATE_FRONT_FT), min(y_ft.max(), START_Y_FT)
    coverage = max(span_hi - span_lo, 0.0) / (START_Y_FT - PLATE_FRONT_FT)
    if coverage < 0.6:
        warnings.append(f"The track covers only {coverage:.0%} of the 50-ft flight. Speed and angle are "
                        "extrapolated, and the sag (bow) feature is very unreliable.")
    if abs(cal["tilt_deg"]) > 3:
        warnings.append(f"The calibration implies {cal['tilt_deg']:.1f} degrees of camera tilt. Check your "
                        "plate/rubber pixel positions, or level the camera.")
    fps_est = 1.0 / np.median(np.diff(t)) if len(t) > 1 else float("nan")
 
    feats = track_features(t, y_ft, z_ft)
    if feats is None:
        warnings.append("The fitted path is not physically sensible (it never slows down, or never reaches the plate).")
    else:
        if not 40 <= feats["avg_speed"] <= 110:
            warnings.append(f"Average speed {feats['avg_speed']:.0f} mph is implausible: check the calibration points and fps.")
    return feats, cal, warnings, dict(coverage=coverage, fps=fps_est, n=len(t))
 
 
def classify(feats, model_path):
    if not os.path.exists(model_path):
        print(f"\n(No model file '{model_path}'. Train one with:\n"
              f"   python pitch_classifier.py ./data/pitches.csv --feature-set side_shape --out {model_path})")
        return None
    bundle = joblib.load(model_path)
    need = bundle["features"]
    missing = [f for f in need if f not in feats]
    if missing:
        print(f"\nThis model needs {missing}, which a side-view track cannot provide.")
        print("Train a side-view model:  python pitch_classifier.py ./data/pitches.csv "
              "--feature-set side_shape --out pitch_model_side.joblib")
        return None
    X = np.array([[feats[f] for f in need]])
    proba = bundle["model"].predict_proba(X)[0]
    return sorted(zip(bundle["model"].classes_, proba), key=lambda p: -p[1])
 
 
def run(args):
    df = pd.read_csv(args.arc_csv)
    g, arc_id = pick_arc(df, args.arc)
    plate = tuple(float(v) for v in args.plate_px.split(","))
    rubber = tuple(float(v) for v in args.rubber_px.split(","))
    feats, cal, warnings, diag = analyze(g, plate, rubber)
 
    print(f"Arc used: #{arc_id}   {diag['n']} points   about {diag['fps']:.0f} fps (from the time column)")
    print(f"Calibration: {cal['ft_per_px']:.4f} ft/px, tilt {cal['tilt_deg']:.2f} deg, "
          f"{'mirrored' if cal['mirrored'] else 'plate on the left'}")
    for w in warnings:
        print("WARNING:", w)
    if feats is None:
        raise SystemExit(1)
 
    print("\nFeatures measured from the video:")
    units = dict(t_plate="s", avg_speed="mph", vaa="deg", pz="ft", z0="ft", bow_z_in="in")
    for k, v in feats.items():
        print(f"  {k:10s} {v:8.3f} {units.get(k, '')}")
 
    result = classify(feats, args.model)
    if result:
        print("\nPitch-type guess (probabilities):")
        for name, p in result:
            print(f"  {name:3s} {p:6.1%}")
    out = dict(arc=None if arc_id is None else int(arc_id), features=feats, calibration=cal,
               warnings=warnings, coverage=diag["coverage"],
               probabilities=None if not result else {n: float(p) for n, p in result})
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {args.out}")


 
def grid(video, frame_no, out):
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
    ok, fr = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"Could not read frame {frame_no} of {video}")
    h, w = fr.shape[:2]
    step = 100 if max(w, h) <= 2000 else 200
    scale = max(w, h) / 1400
    for x in range(0, w, step):
        cv2.line(fr, (x, 0), (x, h), (0, 255, 255), 1)
        cv2.putText(fr, str(x), (x + 4, int(22 * scale) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * scale, (0, 0, 255), 2)
    for y in range(0, h, step):
        cv2.line(fr, (0, y), (w, y), (0, 255, 255), 1)
        cv2.putText(fr, str(y), (4, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * scale, (0, 0, 255), 2)
    cv2.imwrite(out, fr)
    print(f"Saved {out} ({w}x{h}). Grid lines every {step} px; the numbers are pixel coordinates.")
    print("Read the (column, row) of the plate's front edge and of the rubber, then pass them as\n"
          "--plate-px COLUMN,ROW  --rubber-px COLUMN,ROW   (Paint's status bar shows exact pixels.)")
 
 
# ---------------------------------------------------------------------------
# Self-test: invent a camera, film a known pitch, recover the numbers
# ---------------------------------------------------------------------------
def real_to_pixel(Y, Z, u0, v0, ppf, tilt, mirrored):
    """The reverse of the calibration: where would a camera see the point (y, z)?"""
    Yp = Y - PLATE_FRONT_FT
    c, s = np.cos(tilt), np.sin(tilt)
    right = ppf * (c * Yp - s * Z)
    up = ppf * (s * Yp + c * Z)
    return u0 + (-right if mirrored else right), v0 - up
 
 
def selftest():
    row = add_physics_features(pd.DataFrame(SAMPLE_ROWS[:1], columns=COLS)).iloc[0]
    T = row["t_plate"]
    t = np.arange(0.1 * T, T, 1 / 60)                       # 60 fps, the last 90% of the flight
    _, y_true, z_true = true_path(row, t)
    rng = np.random.default_rng(0)
    ppf, tilt = 15.0, np.radians(1.5)                        # 15 pixels per foot, camera tilted 1.5 degrees
 
    for mirrored, u0 in [(False, 100.0), (True, 980.0)]:
        v0 = 700.0
        u, v = real_to_pixel(y_true, z_true, u0, v0, ppf, tilt, mirrored)
        u, v = u + rng.normal(0, 1.0, len(t)), v + rng.normal(0, 1.0, len(t))     # 1 px of tracking noise
        plate = real_to_pixel(PLATE_FRONT_FT, 0.0, u0, v0, ppf, tilt, mirrored)
        rubber = real_to_pixel(RUBBER_Y_FT, RUBBER_Z_FT, u0, v0, ppf, tilt, mirrored)
        g = pd.DataFrame(dict(arc_id=1, convincing=1, frame=np.arange(len(t)), time_s=t, x_px=u, y_px=v, conf=0.5))
 
        feats, cal, warnings, diag = analyze(g, plate, rubber)
        print(f"--- camera: {'plate on the RIGHT (mirrored)' if mirrored else 'plate on the LEFT'}, "
              f"1.5 deg tilt, 1 px noise ---")
        print(f"recovered scale {cal['ft_per_px']:.4f} ft/px (true {1 / ppf:.4f}), tilt {cal['tilt_deg']:.2f} deg, "
              f"track covers {diag['coverage']:.0%} of the flight")
        print(f"{'feature':10s} {'truth':>9s} {'recovered':>10s}")
        for k in ["avg_speed", "vaa", "pz", "z0", "bow_z_in"]:
            print(f"{k:10s} {row[k]:9.3f} {feats[k]:10.3f}")
        print()
 
    # Write a fake tracker output you can feed to the 'run' command yourself.
    g.to_csv("fake_arc_detections.csv", index=False)
    print("Wrote fake_arc_detections.csv. Try the real command on it:")
    print(f"  python pitch_pipeline.py run fake_arc_detections.csv --plate-px {plate[0]:.0f},{plate[1]:.0f} "
          f"--rubber-px {rubber[0]:.0f},{rubber[1]:.0f} --model pitch_model_side.joblib")
 
 
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g_ = sub.add_parser("grid")
    g_.add_argument("video")
    g_.add_argument("--frame", type=int, default=0)
    g_.add_argument("--out", default="grid.png")
    r_ = sub.add_parser("run")
    r_.add_argument("arc_csv", help="arc_detections.csv from test_clip.py")
    r_.add_argument("--plate-px", required=True, help="COLUMN,ROW of the front edge of home plate")
    r_.add_argument("--rubber-px", required=True, help="COLUMN,ROW of the top of the pitching rubber")
    r_.add_argument("--arc", type=int, default=None, help="which track to use (default: the convincing one that moves farthest)")
    r_.add_argument("--model", default="pitch_model_side.joblib")
    r_.add_argument("--out", default="pitch_result.json")
    sub.add_parser("selftest")
    args = ap.parse_args()
    if args.cmd == "grid":
        grid(args.video, args.frame, args.out)
    elif args.cmd == "run":
        run(args)
    else:
        selftest()
 
 
if __name__ == "__main__":
    main()
 
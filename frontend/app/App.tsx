"use client"


import { useEffect, useState  } from "react"
import { getHealth, startJob } from "./api"
import { CalibrationPicker  } from "./components/CalibrationPicker"
import { ProgressCard } from "./components/ProgressCard"
import { ResultPanel } from "./components/ResultPanel"
import { Steps } from "./components/Steps"
import { UploadDropzone } from "./components/UploadDropzone"
import type { Health, Point, UploadInfo } from "./types"
import { useJob } from "./hooks/useJob"
import { error } from "console"


export default function App() {
  const [health, setHealth] = useState<Health | null | undefined>(undefined);
  const [upload, setUpload] = useState<UploadInfo | null>(null);
  const [jobId, setJobId] = useState<string | null>(null);
  const [marked, setMarked] = useState(false);
  const [starting, setStarting] = useState(false);
  const [startError, setStartError] = useState<string | null>(null);
  const { job, error: pollError } = useJob(jobId);

  useEffect(() => {
    getHealth()
      .then(setHealth)
      .catch(() => setHealth(null))
  }, []);

  const analyze = async (plate: Point | null, rubber: Point | null) => {
    if (!upload) return;

    setStarting(true);
    setStartError(null);
    try {
      setJobId(await startJob(upload.upload_id, plate, rubber));
      setMarked(plate !== null && rubber !== null);
    } catch (e) {
      setStartError(e instanceof Error ? e.message : 'Could not start the analysis!');
    } finally {
      setStarting(false);
    }
  }




  const startOver = () => {
    setUpload(null);
    setJobId(null);
    setStartError(null);
  }


  const screen = !upload ? 'upload' : !jobId ? 'mark' : job?.status === 'done' ? 'result' : 'analyze';
  const stepNumber = screen === 'upload' ? 0 : screen === 'mark' ? 1 : 2;
  const analysisError = pollError ?? (job?.status === 'error' ? job.error : null);


  return (
    <div className="min-h-screen">
      <header className="border-b border-line">
        <div className="mx-auto max-w-5xl px-5 py-6 md:px-8"> 
          <h1 className="font-display text-5xl leading-none font-bold">Pitch Tracker</h1>
          <p className="mt-2 max-w-prose text-ink-soft">
            Upload a bullpen clip to see the ball&rsquo;s path, its speed and a guess at the pitch!
          </p>
          <div className="mt-5">
            <Steps current={stepNumber}/>
          </div>
        </div>
      </header>


      <main className="mx-auto max-w-5l px-5 py-8 md:px-8">
        {health === null && (
          <p role="alert" className="mb-8 max-w-prose border-1-4 border-stitch pl-3 text-stitch">
            Could not reach the server. Start it from the backend folder with: uvicorn api:app --port 8000
          </p>
        )}
        {health && !health.weights_found && (
          <p role="alert" className="mb-8 max-w-prose border-l-4 border-stitch pl-3 text-stitch">
            The server cannot find the detector weights (best.pt). Set BASEBALL_WEIGHTS to their path
            and restart the server.
          </p>
        )}

        {screen === 'upload' && <UploadDropzone onUploaded={setUpload} />}

        {upload && (
          <div hidden={screen !== 'mark'}>
            <CalibrationPicker
              upload={upload}
              error={startError}
              busy={starting}
              onAnalyze={analyze}
              onBack={startOver}
            />
          </div>
        )}

        {screen === 'analyze' && (
          <ProgressCard
            stage={job?.stage ?? 'Starting'}
            progress={job?.progress ?? 0}
            error={analysisError}
            onBack={() => setJobId(null)}
          />
        )}

        {screen === 'result' && job && <ResultPanel job={job} marked={marked} onReset={startOver} />}
      </main>
    </div>
  );
}
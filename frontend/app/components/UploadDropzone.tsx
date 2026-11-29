import { useRef, useState, type DragEvent } from 'react'
import { uploadVideo } from '../api'
import type { UploadInfo } from '../types'
import { percent } from '../lib/format'

export function UploadDropzone({ onUploaded }: { onUploaded: (info: UploadInfo) => void }) {
  const inputRef = useRef<HTMLInputElement>(null)
  const [dragging, setDragging] = useState(false)
  const [progress, setProgress] = useState<number | null>(null)
  const [error, setError] = useState<string | null>(null)

  const send = async (file: File) => {
    setError(null)
    setProgress(0)
    try {
      onUploaded(await uploadVideo(file, setProgress))
    } catch (e) {
      setError(e instanceof Error ? e.message : 'The upload failed.')
      setProgress(null)
    }
  }

  const onDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault()
    setDragging(false)
    const file = e.dataTransfer.files[0]
    if (file) void send(file)
  }

  const uploading = progress !== null

  return (
    <section aria-labelledby="upload-heading">
      <h2 id="upload-heading" className="font-display text-4xl leading-tight font-bold">
        Choose a pitching clip
      </h2>
      <div
        onDragOver={(e) => {
          e.preventDefault()
          setDragging(true)
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={onDrop}
        className={`mt-5 border-2 border-dashed px-6 py-12 ${
          dragging ? 'border-board bg-paper' : 'border-line bg-paper/60'
        }`}
      >
        {uploading ? (
          <div role="status" aria-live="polite" className="max-w-md">
            <p className="font-bold">Uploading {percent(progress)}</p>
            <div className="mt-3 h-2 bg-line">
              <div
                className="h-full bg-board transition-[width]"
                style={{ width: percent(progress) }}
              />
            </div>
          </div>
        ) : (
          <>
            <p className="max-w-prose text-lg">Drag a video here, or pick one from your device.</p>
            <button
              type="button"
              onClick={() => inputRef.current?.click()}
              className="mt-4 rounded-sm bg-board px-5 py-3 font-bold text-chalk hover:bg-board-deep"
            >
              Choose a video
            </button>
            <input
              ref={inputRef}
              type="file"
              accept="video/*,.mp4,.mov,.m4v,.avi,.mkv,.webm"
              className="hidden"
              aria-label="Video file"
              onChange={(e) => {
                const file = e.target.files?.[0]
                if (file) void send(file)
                e.target.value = ''
              }}
            />
          </>
        )}
      </div>
      {error && (
        <p role="alert" className="mt-4 max-w-prose border-l-4 border-stitch pl-3 text-stitch">
          {error}
        </p>
      )}
      <p className="mt-5 max-w-prose text-ink-soft">
        This works best with one pitch per clip, filmed from the side: camera on a tripod, square to
        the line between the mound and the plate, at 60 frames per second or more.
      </p>
    </section>
  )
}

import { useEffect, useRef } from 'react'
import { percent } from '../lib/format'

interface Props {
  stage: string
  progress: number
  error: string | null
  onBack: () => void
}

export function ProgressCard({ stage, progress, error, onBack }: Props) {
  const headingRef = useRef<HTMLHeadingElement>(null)
  useEffect(() => headingRef.current?.focus(), [])

  return (
    <section aria-labelledby="progress-heading" className="max-w-xl">
      <h2
        id="progress-heading"
        ref={headingRef}
        tabIndex={-1}
        className="font-display text-4xl leading-tight font-bold outline-none"
      >
        {error ? 'The analysis stopped' : 'Analyzing your clip'}
      </h2>
      {error ? (
        <>
          <p role="alert" className="mt-4 border-l-4 border-stitch pl-3 text-stitch">
            {error}
          </p>
          <button
            type="button"
            onClick={onBack}
            className="mt-5 rounded-sm bg-board px-5 py-3 font-bold text-chalk hover:bg-board-deep"
          >
            Back to the marks
          </button>
        </>
      ) : (
        <div className="mt-4" role="status" aria-live="polite">
          <p>{stage}</p>
          <div
            className="mt-3 h-2 bg-line"
            role="progressbar"
            aria-label="Analysis progress"
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={Math.round(progress * 100)}
          >
            <div className="h-full bg-board transition-[width]" style={{ width: percent(progress) }} />
          </div>
          <p className="mt-2 text-sm text-ink-soft">
            {percent(progress)}. Detection runs on every frame, so a long clip takes a while.
          </p>
        </div>
      )}
    </section>
  )
}

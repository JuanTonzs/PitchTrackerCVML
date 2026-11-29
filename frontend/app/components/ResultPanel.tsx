import { useEffect, useRef } from 'react'
import { assetUrl } from '../api'
import { fixed, percent } from '../lib/format'
import type { Job, Track } from '../types'
import { Scoreboard } from './Scoreboard'

// The same three colors the backend draws on the video, in the same order.
const TRACK_COLORS: Record<Track['color'], string> = {
  yellow: 'bg-[#e6b800]',
  magenta: 'bg-[#c400c4]',
  cyan: 'bg-[#00a8b8]',
}

interface Props {
  job: Job
  marked: boolean // did the person mark the plate and rubber?
  onReset: () => void
}

export function ResultPanel({ job, marked, onReset }: Props) {
  const headingRef = useRef<HTMLHeadingElement>(null)
  useEffect(() => headingRef.current?.focus(), [])

  const result = job.result
  if (!result) return null

  const features = result.measurement?.features
  const rows: [string, string][] = []
  if (features) {
    const add = (label: string, key: string, show: (v: number) => string) => {
      const v = features[key]
      if (typeof v === 'number') rows.push([label, show(v)])
    }
    add('Average speed', 'avg_speed', (v) => `${fixed(v)} mph`)
    add('Angle of drop', 'vaa', (v) => `${fixed(Math.abs(v))}° ${v < 0 ? 'downward' : 'upward'}`)
    add('Height at the plate', 'pz', (v) => `${fixed(v)} ft`)
    add('Height 50 ft from the plate', 'z0', (v) => `${fixed(v)} ft`)
    add('Flight time, 50 ft to the plate', 't_plate', (v) => `${fixed(v, 2)} s`)
  }

  let emptyReason = 'The pitch model is not available on the server. See the notes below.'
  if (result.tracks.length === 0) {
    emptyReason = 'The ball was not found in this clip, so there is nothing to measure.'
  } else if (!marked) {
    emptyReason = 'Mark the plate and the pitching rubber to get speed, drop angle and a pitch guess.'
  } else if (!result.measurement) {
    emptyReason = 'The ball’s path could not be measured. See the notes below.'
  }

  return (
    <section aria-labelledby="result-heading">
      <h2
        id="result-heading"
        ref={headingRef}
        tabIndex={-1}
        className="font-display text-4xl leading-tight font-bold outline-none"
      >
        Results
      </h2>

      <div className="mt-6 grid gap-8 lg:grid-cols-[minmax(0,1fr)_22rem]">
        <div>
          {job.video_url && (
            <video
              controls
              playsInline
              preload="metadata"
              src={assetUrl(job.video_url)}
              className="mx-auto block max-h-[75vh] w-auto max-w-full bg-ink"
            >
              Your browser cannot play this video.
            </video>
          )}
          <p className="mt-3 max-w-prose text-sm text-ink-soft">
            The video shows every path the tracker found, in the colors listed under &ldquo;What the
            tracker followed&rdquo;. Gray circles are detections it rejected.
          </p>
        </div>
        <Scoreboard guesses={result.prediction} emptyReason={emptyReason} />
      </div>

      {rows.length > 0 && (
        <div className="mt-10">
          <h3 className="font-display text-3xl leading-tight font-bold">Measurements</h3>
          <dl className="mt-3 grid max-w-lg grid-cols-[1fr_auto] gap-x-6">
            {rows.map(([label, value]) => (
              <div key={label} className="col-span-2 grid grid-cols-subgrid border-b border-line py-2">
                <dt className="text-ink-soft">{label}</dt>
                <dd className="text-right font-bold tabular-nums">{value}</dd>
              </div>
            ))}
          </dl>
          {result.measurement && (
            <details className="mt-3 max-w-lg">
              <summary className="cursor-pointer underline">How these were measured</summary>
              <p className="mt-2 text-sm text-ink-soft">
                The ball&rsquo;s path was fitted with a curve and converted to feet using your plate and
                rubber marks (one pixel is {fixed(result.measurement.calibration.ft_per_px, 3)} ft;
                the camera looks tilted by {fixed(Math.abs(result.measurement.calibration.tilt_deg))}°).
                The tracker covered {percent(result.measurement.flight_covered)} of the 50-foot flight.
                Speed is the average over that distance, which is lower than the speed at release.
              </p>
            </details>
          )}
        </div>
      )}

      {result.tracks.length > 0 && (
        <div className="mt-10">
          <h3 className="font-display text-3xl leading-tight font-bold">What the tracker followed</h3>
          <ul className="mt-3 max-w-prose space-y-2">
            {result.tracks.map((t) => (
              <li key={t.id} className="flex items-start gap-3">
                <span
                  className={`mt-1.5 h-3 w-3 shrink-0 rounded-full ${TRACK_COLORS[t.color]}`}
                  aria-hidden="true"
                />
                <span>
                  Track {t.id} ({t.color})
                  {t.id === result.selected_track ? ', used for the measurements' : ''}: the ball was
                  followed in {t.points} of {t.span_frames} frames.
                  {!t.convincing && ' This track is not clearly better than chance.'}
                </span>
              </li>
            ))}
          </ul>
        </div>
      )}

      {result.notes.length > 0 && (
        <div className="mt-10">
          <h3 className="font-display text-3xl leading-tight font-bold">Notes</h3>
          <ul className="mt-3 max-w-prose space-y-3">
            {result.notes.map((n) => (
              <li key={n} className="border-l-4 border-ink-soft pl-3">
                {n}
              </li>
            ))}
          </ul>
        </div>
      )}

      <button
        type="button"
        onClick={onReset}
        className="mt-10 rounded-sm bg-board px-5 py-3 font-bold text-chalk hover:bg-board-deep"
      >
        Analyze another clip
      </button>
    </section>
  )
}

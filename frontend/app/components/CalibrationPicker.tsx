import { useEffect, useRef, useState, type MouseEvent } from 'react'
import { assetUrl } from '../api'
import { clickToVideoPixels, videoPixelsToPercent } from '../lib/coords'
import type { Point, UploadInfo } from '../types'

type Tool = 'plate' | 'rubber'

interface Props {
  upload: UploadInfo
  error: string | null
  busy: boolean
  onAnalyze: (plate: Point | null, rubber: Point | null) => void
  onBack: () => void
}

const LABELS: Record<Tool, string> = { plate: 'Home plate', rubber: 'Pitching rubber' }

export function CalibrationPicker({ upload, error, busy, onAnalyze, onBack }: Props) {
  const headingRef = useRef<HTMLHeadingElement>(null)
  const [frame, setFrame] = useState(0)
  const [tool, setTool] = useState<Tool>('plate')
  const [plate, setPlate] = useState<Point | null>(null)
  const [rubber, setRubber] = useState<Point | null>(null)

  useEffect(() => headingRef.current?.focus(), [])

  const points: Record<Tool, Point | null> = { plate, rubber }
  const setPoint = (which: Tool, p: Point | null) => (which === 'plate' ? setPlate(p) : setRubber(p))

  const onImageClick = (e: MouseEvent<HTMLDivElement>) => {
    const p = clickToVideoPixels(e.clientX, e.clientY, e.currentTarget.getBoundingClientRect(), upload)
    setPoint(tool, p)
    if (tool === 'plate' && !rubber) setTool('rubber')
  }

  const gap = plate && rubber ? Math.hypot(plate.x - rubber.x, plate.y - rubber.y) : null
  const tooClose = gap !== null && gap < upload.width * 0.25
  const ready = plate !== null && rubber !== null

  const numberField = (which: Tool, axis: 'x' | 'y') => (
    <label className="flex items-center gap-1 text-sm">
      {axis}
      <input
        type="number"
        min={0}
        max={axis === 'x' ? upload.width : upload.height}
        value={points[which] ? Math.round(points[which][axis]) : ''}
        onChange={(e) => {
          if (e.target.value === '') return
          const current = points[which] ?? { x: 0, y: 0 }
          setPoint(which, { ...current, [axis]: Number(e.target.value) })
        }}
        className="w-20 rounded-sm border border-line bg-paper px-2 py-1"
      />
    </label>
  )

  return (
    <section aria-labelledby="mark-heading">
      <h2
        id="mark-heading"
        ref={headingRef}
        tabIndex={-1}
        className="font-display text-4xl leading-tight font-bold outline-none"
      >
        Mark the field
      </h2>
      <p className="mt-2 max-w-prose text-ink-soft">
        Click the front edge of home plate on the ground, then the top of the pitching rubber. These
        two points set the scale, so the ball&rsquo;s path can be measured in feet.
      </p>

      <div className="mt-6 grid gap-8 lg:grid-cols-[minmax(0,1fr)_20rem]">
        <div>
          <div
            onClick={onImageClick}
            className="relative cursor-crosshair select-none"
            role="img"
            aria-label="Frame from your video. Click to place the selected mark."
          >
            {/* A plain <img> on purpose: the frame comes from the API at its real size, and clicks are
                mapped from this exact element, so next/image's resizing would only get in the way. */}
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img
              src={`${assetUrl(upload.frame_url)}?n=${frame}`}
              alt=""
              draggable={false}
              className="block w-full"
            />
            {(['plate', 'rubber'] as Tool[]).map((which) => {
              const p = points[which]
              if (!p) return null
              return (
                <span
                  key={which}
                  style={videoPixelsToPercent(p, upload)}
                  className="pointer-events-none absolute -translate-x-1/2 -translate-y-1/2"
                >
                  <span className="block h-5 w-5 rounded-full border-2 border-white bg-stitch/80 shadow-[0_0_0_2px_var(--color-ink)]" />
                  <span className="absolute top-6 left-1/2 -translate-x-1/2 bg-ink px-1.5 py-0.5 text-xs whitespace-nowrap text-white">
                    {LABELS[which]}
                  </span>
                </span>
              )
            })}
          </div>
          <label className="mt-3 block">
            <span className="text-sm text-ink-soft">
              Frame {frame + 1} of {upload.frame_count}. Pick one where the plate and rubber are clear.
            </span>
            <input
              type="range"
              min={0}
              max={Math.max(upload.frame_count - 1, 0)}
              value={frame}
              onChange={(e) => setFrame(Number(e.target.value))}
              className="mt-1 block w-full accent-board"
            />
          </label>
        </div>

        <div className="space-y-5">
          {(['plate', 'rubber'] as Tool[]).map((which) => (
            <div key={which}>
              <button
                type="button"
                aria-pressed={tool === which}
                onClick={() => setTool(which)}
                className={`w-full rounded-sm border-2 px-4 py-3 text-left font-bold ${
                  tool === which ? 'border-board bg-paper' : 'border-line bg-transparent'
                }`}
              >
                {LABELS[which]}
                <span className="block text-sm font-normal text-ink-soft">
                  {points[which]
                    ? `Set at ${Math.round(points[which].x)}, ${Math.round(points[which].y)}`
                    : 'Not set yet'}
                </span>
              </button>
              <div className="mt-2 flex gap-3">
                {numberField(which, 'x')}
                {numberField(which, 'y')}
              </div>
            </div>
          ))}

          {tooClose && (
            <p className="border-l-4 border-stitch pl-3 text-sm text-stitch">
              These marks are close together. Put one at the plate and one at the rubber, at opposite
              ends of the pitch.
            </p>
          )}
          {error && (
            <p role="alert" className="border-l-4 border-stitch pl-3 text-sm text-stitch">
              {error}
            </p>
          )}

          <div className="flex flex-col gap-3">
            <button
              type="button"
              disabled={!ready || busy}
              onClick={() => onAnalyze(plate, rubber)}
              className="rounded-sm bg-board px-5 py-3 font-bold text-chalk hover:bg-board-deep disabled:opacity-40"
            >
              {busy ? 'Starting' : 'Analyze pitch'}
            </button>
            <button
              type="button"
              disabled={busy}
              onClick={() => onAnalyze(null, null)}
              className="rounded-sm border-2 border-line px-5 py-3 font-bold hover:border-board disabled:opacity-40"
            >
              Track the ball only
            </button>
            <button type="button" onClick={onBack} className="text-left underline">
              Use a different video
            </button>
          </div>
        </div>
      </div>
    </section>
  )
}

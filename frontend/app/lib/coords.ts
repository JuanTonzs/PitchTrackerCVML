import type { Point, VideoSize } from '../types'

const clamp = (v: number, lo: number, hi: number) => Math.min(Math.max(v, lo), hi)



export function clickToVideoPixels(
  clientX: number,
  clientY: number, 
  rect: { left: number; top: number; width: number; height: number },
  video: VideoSize,
): Point {
  return {
    x: clamp(((clientX - rect.left) / rect.width) * video.width, 0, video.width),
    y: clamp(((clientY - rect.top) / rect.height) * video.height, 0, video.height),
  }
}

export function videoPixelsToPercent(p: Point, video: VideoSize) {
  return { left: `${(p.x / video.width) * 100}%`, top: `${(p.y / video.height) * 100}%` }
}
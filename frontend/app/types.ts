export interface Point {
  x: number
  y: number
}

export interface VideoSize {
  width: number
  height: number
}

export interface UploadInfo extends VideoSize {
  upload_id: string
  name: string
  frame_url: string
  fps: number
  frame_count: number
  duration_s: number
  variable_frame_rate: boolean
}


export interface Track {
  id: number
  color: 'yellow' | 'magenta' | 'cyan'
  first_frame: number
  last_frame: number
  points: number
  span_frames: number
  coverage: number
  speed_px_per_frame: number
  convincing: boolean
}


export interface Measurement {
  featuer: Record<string, number>
  flight_covered: number
  calibration: { ft_per_px: number; tile_deg: number; mirrored: boolean}
}


export interface Guess {
  code: string
  name: string
  probability: number
}


export interface AnalysisResult {
  video: VideoSize & { fps: number; frames: number }
  detections: { total: number; frames_with_ball_candidate: number; ignored_as_stationary: number }
  tracks: Track[]
  selected_track: number | null
  measurement: Measurement | null
  prediction: Guess[] | null
  notes: string[]
}

export type JobStatus = 'queued' | 'running' | 'done' | 'error'

export interface Job {
  id: string
  status: JobStatus
  stage: string
  progress: number
  result: AnalysisResult | null
  error: string | null
  video_url: string | null
}


export interface Health {
  ok: boolean
  weights_found: boolean
  pitch_model_boolean: boolean
}


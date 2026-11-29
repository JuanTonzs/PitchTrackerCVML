import type { Health, Job, Point, UploadInfo } from './types'

const BASE: string = process.env.NEXT_PUBLIC_API_BASE ?? 'http://localhost:8000'

export const assetUrl = (path: string) => `${BASE}${path}`

function detailOf(body: unknown, fallback: string): string {
  if (typeof body === 'object' && body !== null && 'detail' in body) {
    const detail = (body as { detail: unknown }).detail
    if (typeof detail === 'string') return detail
  }
  return fallback
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response
  try {
    res = await fetch(`${BASE}${path}`, init)
  } catch {
    throw new Error('Could not reach the server. Start it with: uvicorn api:app --port 8000')
  }
  const body: unknown = await res.json().catch(() => null)
  if (!res.ok) throw new Error(detailOf(body, `The server returned an error (${res.status}).`))
  return body as T
}

export const getHealth = () => request<Health>('/api/health')

export const getJob = (id: string) => request<Job>(`/api/jobs/${id}`)

export async function startJob(
  uploadId: string,
  plate: Point | null,
  rubber: Point | null,
): Promise<string> {
  const body = {
    upload_id: uploadId,
    plate_px: plate,
    rubber_px: rubber,
  }
  const { job_id } = await request<{ job_id: string }>('/api/jobs', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
  return job_id
}


export function uploadVideo(file: File, onProgress: (fraction: number) => void): Promise<UploadInfo> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest()
    xhr.open('POST', `${BASE}/api/uploads`)
    xhr.upload.onprogress = (e) => {
      if (e.lengthComputable) onProgress(e.loaded / e.total)
    }
    xhr.onload = () => {
      let body: unknown = null
      try {
        body = JSON.parse(xhr.responseText)
      } catch {
      }
      if (xhr.status >= 200 && xhr.status < 300 && body) resolve(body as UploadInfo)
      else reject(new Error(detailOf(body, `The upload failed (${xhr.status}).`)))
    }
    xhr.onerror = () =>
      reject(new Error('Could not reach the server. Start it with: uvicorn api:app --port 8000'))
    const form = new FormData()
    form.append('file', file)
    xhr.send(form)
  })
}

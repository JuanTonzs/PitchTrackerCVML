import { useEffect, useState } from 'react'
import { getJob } from '../api'
import type { Job } from '../types'

interface Snapshot {
  jobId: string
  job: Job | null
  error: string | null
}

export function useJob(jobId: string | null) {
  const [snapshot, setSnapshot] = useState<Snapshot | null>(null)

  useEffect(() => {
    if (!jobId) return

    let cancelled = false
    let timer: number | undefined
    let failures = 0

    const poll = async () => {
      try {
        const latest = await getJob(jobId)
        if (cancelled) return
        failures = 0
        setSnapshot({ jobId, job: latest, error: null })
        if (latest.status === 'done' || latest.status === 'error') return
      } catch (e) {
        failures += 1
        if (failures >= 5) {
          const message = e instanceof Error ? e.message : 'Lost contact with the server.'
          if (!cancelled) setSnapshot({ jobId, job: null, error: message })
          return
        }
      }
      timer = window.setTimeout(poll, 600)
    }

    void poll()
    return () => {
      cancelled = true
      if (timer !== undefined) window.clearTimeout(timer)
    }
  }, [jobId])

  const current = snapshot && snapshot.jobId === jobId ? snapshot : null
  return { job: current?.job ?? null, error: current?.error ?? null }
}
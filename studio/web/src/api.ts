import { useEffect, useState } from 'react'

export interface Capability {
  name: string
  kind: 'Model' | 'Codec'
}

export interface Overview {
  studio_version: '0.9.0-rc.1'
  engine_version: string
  mode: 'synthetic'
  recording_id: string
  seed: number
  sample_rate_hz: number
  duration_s: number
  channel_names: string[]
  window_s: number
  inventory: Capability[]
  active_runs: number
}

export interface Marker {
  start_s: number
  end_s: number
  kind: 'synthetic_annotation'
}

export interface SignalWindow {
  recording_id: string
  mode: 'synthetic'
  start_s: number
  end_s: number
  sample_rate_hz: number
  channel_names: string[]
  samples_uv: number[][]
  markers: Marker[]
}

type Resource<T> =
  | { status: 'loading' }
  | { status: 'ready'; data: T }
  | { status: 'error' }

export function useLocalResource<T>(url: string | undefined) {
  const [attempt, setAttempt] = useState(0)
  const [result, setResult] = useState<{ url: string; attempt: number; resource: Resource<T> }>()

  useEffect(() => {
    if (!url) return
    const controller = new AbortController()
    const signal = AbortSignal.any([controller.signal, AbortSignal.timeout(8000)])
    fetch(url, { signal, cache: 'no-store', redirect: 'error' })
      .then(async response => {
        if (!response.ok) throw new Error('Local API request failed')
        const data: T = await response.json()
        if (!controller.signal.aborted) {
          setResult({ url, attempt, resource: { status: 'ready', data } })
        }
      })
      .catch(() => {
        if (!controller.signal.aborted) {
          setResult({ url, attempt, resource: { status: 'error' } })
        }
      })
    return () => controller.abort()
  }, [url, attempt])

  const resource: Resource<T> = result && result.url === url && result.attempt === attempt
    ? result.resource : { status: 'loading' }
  return { resource, retry: () => setAttempt(value => value + 1) }
}

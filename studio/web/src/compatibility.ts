import { useEffect, useState } from 'react'
import contract from './studio-contract.json'

type Connection =
  | { status: 'checking' }
  | { status: 'ready' }
  | { status: 'error'; message: string }

export async function verifyApi(signal: AbortSignal, request: typeof fetch = fetch): Promise<void> {
  const options = { signal, cache: 'no-store', redirect: 'error' } as const
  const response = await request('/api/v1/readiness', options)
  if (response.status === 404) throw new Error('This API does not expose the required readiness contract.')
  if (response.status === 503) throw new Error('The API is missing required routes or verified artifacts.')
  if (!response.ok) throw new Error('The local API readiness check failed.')
  const result = await response.json()
  if (result.studio_version !== contract.studio_version || result.api_schema !== contract.api_schema
    || result.report_schema !== contract.report_schema || result.engine_version !== contract.engine_version) {
    throw new Error('Frontend and API release or schema mismatch. Start both from the same NeuroTrace checkout.')
  }
  if (result.ready !== true) throw new Error('The API readiness check did not complete.')
  await Promise.all(Object.entries(contract.required_routes).map(async ([path, method]) => {
    const probe = await request(path, { ...options, method: 'HEAD' })
    if (probe.status !== 204 || probe.headers.get('X-NeuroTrace-Method') !== method) {
      throw new Error(`Required API endpoint is unavailable: ${path}.`)
    }
  }))
}

export function useCompatibility() {
  const [attempt, setAttempt] = useState(0)
  const [connection, setConnection] = useState<Connection>({ status: 'checking' })
  useEffect(() => {
    const controller = new AbortController()
    let timer: number | undefined
    async function check() {
      try {
        await verifyApi(AbortSignal.any([controller.signal, AbortSignal.timeout(6000)]))
        if (!controller.signal.aborted) setConnection({ status: 'ready' })
      } catch (failure) {
        if (!controller.signal.aborted) {
          const message = failure instanceof Error && failure.name === 'Error'
            ? failure.message : 'The local API is unavailable.'
          setConnection({ status: 'error', message })
        }
      } finally {
        if (!controller.signal.aborted) timer = window.setTimeout(check, 15000)
      }
    }
    void check()
    return () => { controller.abort(); window.clearTimeout(timer) }
  }, [attempt])
  return {
    connection,
    retry: () => { setConnection({ status: 'checking' }); setAttempt(value => value + 1) },
  }
}

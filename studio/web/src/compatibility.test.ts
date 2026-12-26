import { describe, expect, it, vi } from 'vitest'
import { verifyApi } from './compatibility'
import contract from './studio-contract.json'

function mockApi(version = contract.studio_version, missing = '') {
  return vi.fn<typeof fetch>(async (path, options) => {
    if (path === '/api/v1/readiness') {
      return Response.json({ ...contract, studio_version: version, ready: true })
    }
    if (path === missing) return new Response(null, { status: 404 })
    const method = contract.required_routes[path as keyof typeof contract.required_routes]
    return new Response(null, { status: options?.method === 'HEAD' ? 204 : 400, headers: { 'X-NeuroTrace-Method': method } })
  })
}

describe('local API compatibility', () => {
  it('probes every required endpoint including the action route', async () => {
    const request = mockApi()
    await expect(verifyApi(new AbortController().signal, request)).resolves.toBeUndefined()
    expect(request.mock.calls).toHaveLength(Object.keys(contract.required_routes).length + 1)
  })

  it('rejects old releases and partially routed proxies', async () => {
    await expect(verifyApi(new AbortController().signal, mockApi('0.8.0'))).rejects.toThrow('mismatch')
    await expect(verifyApi(new AbortController().signal, mockApi(undefined, '/api/v1/research/export'))).rejects.toThrow('/api/v1/research/export')
  })
})

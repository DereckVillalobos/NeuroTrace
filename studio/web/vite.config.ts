import { fileURLToPath } from 'node:url'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'
import { defineConfig } from 'vite'

const api = { '/api': 'http://127.0.0.1:8765' }
export const testApiPort = 18765
export const testPreviewPort = 14173
const headers = {
  'Content-Security-Policy': [
    "default-src 'self'", "script-src 'self'", "style-src 'self' 'unsafe-inline'",
    "font-src 'self'", "img-src 'self' data: blob:", "connect-src 'self'",
    "object-src 'none'", "frame-ancestors 'none'", "base-uri 'none'", "form-action 'none'",
  ].join('; '),
  'Referrer-Policy': 'no-referrer',
  'X-Content-Type-Options': 'nosniff',
}

function releasePort(name: string, fallback: number) {
  const value = Number(process.env[name] ?? fallback)
  if (!Number.isInteger(value) || value < 1024 || value > 65535) throw new Error(`Invalid ${name}`)
  return value
}

export default defineConfig(({ mode }) => ({
  plugins: [react(), tailwindcss()],
  server: {
    host: '127.0.0.1', port: 5173, strictPort: true, proxy: api, cors: false,
    fs: { allow: [fileURLToPath(new URL('.', import.meta.url))] },
  },
  preview: {
    host: '127.0.0.1',
    port: mode === 'e2e' ? testPreviewPort : mode === 'release' ? releasePort('NEUROTRACE_WEB_PORT', 5173) : 4173,
    strictPort: true,
    proxy: mode === 'e2e' ? { '/api': `http://127.0.0.1:${testApiPort}` }
      : mode === 'release' ? { '/api': `http://127.0.0.1:${releasePort('NEUROTRACE_API_PORT', 8765)}` } : api,
    cors: false,
    headers: mode === 'release' && process.env.NEUROTRACE_STUDIO_INSTANCE
      ? { ...headers, 'X-NeuroTrace-Instance': process.env.NEUROTRACE_STUDIO_INSTANCE } : headers,
  },
}))

import { defineConfig, devices } from '@playwright/test'
import { testApiPort, testPreviewPort } from './vite.config'

export default defineConfig({
  testDir: './e2e',
  use: {
    baseURL: `http://127.0.0.1:${testPreviewPort}`,
    ...devices['Desktop Chrome'],
    viewport: { width: 1440, height: 900 },
    trace: 'retain-on-failure',
  },
  webServer: [
    {
      command: `${process.env.STUDIO_PYTHON ?? 'python'} -m uvicorn studio.api.main:app --host 127.0.0.1 --port ${testApiPort} --no-access-log`,
      cwd: '../..',
      url: `http://127.0.0.1:${testApiPort}/api/v1/overview`,
      reuseExistingServer: false,
    },
    {
      command: 'npm run build && npm exec vite preview -- --mode e2e',
      url: `http://127.0.0.1:${testPreviewPort}`,
      reuseExistingServer: false,
    },
  ],
})

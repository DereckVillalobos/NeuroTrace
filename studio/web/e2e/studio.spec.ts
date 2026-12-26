import { expect, test } from '@playwright/test'
import AxeBuilder from '@axe-core/playwright'
import { resolve } from 'node:path'
import type { Overview, SignalWindow } from '../src/api'
import { amplitudeLimit } from '../src/signal'
import { syntheticProfile } from '../src/syntheticProfile'

const screenshotDir = process.env.STUDIO_SCREENSHOTS

test('renders the real synthetic API, plots six channels, and changes windows', async ({ page, baseURL }) => {
  const unexpected = new Set<string>()
  const browserErrors: string[] = []
  page.on('request', request => {
    if (!request.url().startsWith(`${baseURL}/`)) unexpected.add(request.url())
  })
  page.on('pageerror', error => browserErrors.push(error.message))
  page.on('console', message => {
    if (message.type() === 'error') browserErrors.push(message.text())
  })

  await page.goto('/')
  await expect(page.getByRole('heading', { name: 'Research Overview' })).toBeVisible()
  await expect(page.getByText('API connected')).toBeVisible()
  await expect(page.getByText('Experimental research software. Not for clinical diagnosis.')).toBeInViewport()
  await expect(page.locator('.scatterlayer .trace')).toHaveCount(6)
  await expect(page.getByText('Synthetic annotation from 22 to 32 seconds.', { exact: false })).toHaveCount(1)
  await expect(page.getByText('Fixed channel scale ±150 µV', { exact: true })).toBeVisible()
  if (screenshotDir) {
    await page.screenshot({ path: resolve(screenshotDir, 'overview-desktop.png'), fullPage: true })
  }
  const next = page.getByRole('button', { name: 'Next signal window' })
  await next.focus()
  const nextWindow = page.waitForResponse(response => response.url().includes('start_s=24') && response.ok())
  await next.press('Enter')
  await nextWindow
  await expect(next).toBeFocused()
  await expect(page.getByLabel('Current signal window')).toHaveText('00:24 – 00:28')
  await expect(page.locator('.scatterlayer .trace')).toHaveCount(6)
  const position = page.getByRole('slider', { name: 'Recording position' })
  await position.focus()
  await position.press('ArrowRight')
  await expect(position).toHaveAttribute('aria-valuetext', '00:25 – 00:29')
  const track = await position.boundingBox()
  if (!track) throw new Error('The recording ruler is unavailable')
  await position.click({ position: { x: track.width / 2, y: track.height / 2 } })
  await expect(page.getByLabel('Current signal window')).toHaveText('01:00 – 01:04')
  await page.mouse.move(track.x + track.width / 2, track.y + track.height / 2)
  await page.mouse.down()
  await page.mouse.move(track.x + track.width * 0.75, track.y + track.height / 2, { steps: 4 })
  await expect(position).toHaveAttribute('aria-valuetext', '01:30 – 01:34')
  await expect(page.getByLabel('Current signal window')).toHaveText('01:00 – 01:04')
  await page.mouse.up()
  await expect(page.getByLabel('Current signal window')).toHaveText('01:30 – 01:34')
  const annotation = page.getByRole('button', { name: /A02/ })
  await annotation.click()
  await expect(annotation).toContainText('In window')
  await expect(page.getByLabel('Current signal window')).toHaveText('01:15 – 01:19')
  await expect(page.getByText('Synthetic annotation from 75 to 84 seconds.', { exact: false })).toHaveCount(1)
  await expect(page.getByText('Fixed channel scale ±150 µV', { exact: true })).toBeVisible()
  const record = page.getByRole('tab', { name: 'Record' })
  await record.focus()
  await record.press('ArrowRight')
  await expect(page.getByRole('tab', { name: 'Engine' })).toBeFocused()
  await expect(page.getByRole('heading', { name: 'Engine inventory' })).toBeVisible()
  await page.getByRole('tab', { name: 'Audits' }).click()
  await expect(page.getByRole('heading', { name: 'Audit history' })).toBeVisible()

  const a11y = await new AxeBuilder({ page }).withTags(['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa']).analyze()
  expect(a11y.violations).toEqual([])
  expect([...unexpected]).toEqual([])
  expect(browserErrors).toEqual([])
})

test('shows an API failure and can retry successfully', async ({ page }) => {
  await page.route('**/api/v1/overview', route => route.fulfill({ status: 503 }))
  await page.goto('/')
  await expect(page.getByRole('alert')).toContainText('The local API is unavailable')
  await page.unroute('**/api/v1/overview')
  await page.getByRole('button', { name: 'Retry' }).click()
  await expect(page.getByText('API connected')).toBeVisible()
  await expect(page.locator('.scatterlayer .trace')).toHaveCount(6)
})

test('fits a mobile viewport and exposes pending scope from the navigation', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 })
  await page.emulateMedia({ reducedMotion: 'reduce' })
  await page.goto('/')
  await expect(page.locator('.scatterlayer .trace')).toHaveCount(6)
  await expect(page.getByText('Experimental research software. Not for clinical diagnosis.')).toBeInViewport()
  await expect(page.getByRole('navigation', { name: 'Research Studio' })).toBeVisible()
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(390)
  await expect(page.locator('.xtick', { hasText: '20.5 s' })).toHaveCount(0)
  await expect(page.locator('.xtick', { hasText: '21 s' })).toHaveCount(1)
  if (screenshotDir) {
    await page.screenshot({ path: resolve(screenshotDir, 'overview-mobile.png'), fullPage: true })
  }
  const a11y = await new AxeBuilder({ page }).withTags(['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa']).analyze()
  expect(a11y.violations).toEqual([])
  await page.getByRole('navigation').getByRole('link', { name: 'Compression Studio' }).click()
  await expect(page.getByRole('heading', { name: 'Compression Studio' })).toBeFocused()
  await expect(page.getByRole('heading', { name: 'Precomputed measurement' })).toBeVisible()
  await page.goBack()
  await expect(page.getByRole('heading', { name: 'Research Overview' })).toBeVisible()
  await page.setViewportSize({ width: 320, height: 650 })
  await expect(page.locator('.scatterlayer .trace')).toHaveCount(6)
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(320)
  await expect.poll(async () => {
    const graph = await page.locator('.signal-plot').boundingBox()
    const svg = await page.locator('.signal-plot .main-svg').first().boundingBox()
    return graph && svg ? Math.abs(graph.width - svg.width) : Infinity
  }).toBeLessThan(2)
})

test('keeps the research context available when the signal request fails', async ({ page }) => {
  let release!: () => void
  const pause = new Promise<void>(resolve => { release = resolve })
  const signalUrl = '**/api/v1/synthetic/window?*'
  await page.route(signalUrl, async route => {
    await pause
    await route.fulfill({ status: 503 })
  })
  try {
    await page.goto('/')
    await expect(page.getByText('Loading signal window…')).toBeVisible()
  } finally {
    release()
  }
  await expect(page.getByRole('alert')).toContainText('The local API could not load this window.')
  await expect(page.getByRole('heading', { name: 'Active dataset' })).toBeVisible()
  await page.getByRole('tab', { name: 'Engine' }).click()
  await expect(page.getByRole('heading', { name: 'Engine inventory' })).toBeVisible()
  await page.unroute(signalUrl)
  await page.getByRole('button', { name: 'Retry' }).click()
  await expect(page.locator('.scatterlayer .trace')).toHaveCount(6)
})

test('verifies the seeded recording profile against all real synthetic windows', async ({ request }) => {
  const overviewResponse = await request.get('/api/v1/overview')
  expect(overviewResponse.ok()).toBeTruthy()
  const overview: Overview = await overviewResponse.json()
  const profile = syntheticProfile(overview)
  expect(profile).toBeDefined()
  const markers = new Map<number, SignalWindow['markers'][number]>()
  let scale = 0
  for (let start = 0; start + overview.window_s <= overview.duration_s; start += overview.window_s) {
    const response = await request.get('/api/v1/synthetic/window', { params: { start_s: start } })
    expect(response.ok()).toBeTruthy()
    const window: SignalWindow = await response.json()
    for (const marker of window.markers) markers.set(marker.start_s, marker)
    scale = Math.max(scale, amplitudeLimit(window))
  }
  expect([...markers.values()]).toEqual(profile?.markers)
  expect(scale).toBe(profile?.amplitudeUv)
})


test('renders an empty synthetic window without a misleading flat trace', async ({ page }) => {
  await page.route('**/api/v1/synthetic/window?*', async route => {
    const response = await route.fetch()
    const window = await response.json()
    await route.fulfill({ response, json: { ...window, samples_uv: [], markers: [] } })
  })
  await page.goto('/')
  await expect(page.getByText('No samples are available for this window.')).toBeVisible()
  await expect(page.locator('.scatterlayer .trace')).toHaveCount(0)
})

import { expect, test } from '@playwright/test'
import AxeBuilder from '@axe-core/playwright'
import { resolve } from 'node:path'

test('explores aligned original and band-pass traces with channel and view controls', async ({ page }) => {
  await page.goto('/#explorer')
  await expect(page.locator('.scatterlayer .trace')).toHaveCount(6)
  await page.getByRole('checkbox', { name: 'sim-1', exact: true }).uncheck()
  await expect(page.locator('.scatterlayer .trace')).toHaveCount(5)
  await page.getByRole('checkbox', { name: 'Band-pass' }).check()
  await expect(page.locator('.scatterlayer .trace')).toHaveCount(10)
  await page.getByRole('checkbox', { name: 'Original' }).uncheck()
  await expect(page.locator('.scatterlayer .trace')).toHaveCount(5)
  await page.getByRole('combobox', { name: 'View', exact: true }).selectOption('2')
  await expect(page.locator('.scatterlayer .trace')).toHaveCount(5)
  await expect(page.getByText('Band-pass 0.5–45 Hz · zero phase')).toBeVisible()
  if (screenshots) await page.screenshot({ path: resolve(screenshots, 'explorer-bandpass.png'), fullPage: true })
})

test('compares simultaneous synthetic codecs, controls visibility and identifies executed results', async ({ page, request }) => {
  await page.goto('/#compression')
  await expect(page.getByRole('heading', { name: 'Precomputed measurement' })).toBeVisible()
  await expect(page.locator('.compression-plot .trace')).toHaveCount(7)
  const visibility = page.getByRole('group', { name: 'Visible traces' })
  await visibility.getByRole('checkbox', { name: 'Uniform' }).uncheck()
  await expect(page.locator('.compression-plot .trace')).toHaveCount(5)
  await page.getByRole('checkbox', { name: 'Same scale for both panes' }).check()
  await expect(page.getByText(/Same scale · amplitude/)).toBeVisible()
  await page.getByRole('button', { name: 'Power spectrum' }).click()
  await expect(page.getByText('Shared auto-scale · Welch · 256 samples per segment')).toBeVisible()
  await expect(page.locator('.compression-plot .trace')).toHaveCount(3)
  if (screenshots) await page.screenshot({ path: resolve(screenshots, 'compression-spectrum.png') })
  const capabilities = await (await request.get('/api/v1/compression/capabilities')).json()
  if (capabilities.autoencoder_available) await page.getByRole('checkbox', { name: 'Autoencoder' }).check()
  await page.getByLabel('Start (s)').fill('25')
  await page.getByRole('button', { name: 'Run comparison' }).click()
  await expect(page.getByRole('heading', { name: 'Executed in Studio' })).toBeVisible({ timeout: 15000 })
  await expect(page.getByText('00:25–00:29', { exact: false })).toBeVisible()
  const metrics = page.getByRole('table')
  await expect(metrics.getByRole('rowheader', { name: 'Storage saved' })).toBeVisible()
  if (capabilities.autoencoder_available) {
    await expect(metrics.getByRole('columnheader', { name: /Autoencoder/ })).toBeVisible()
    await expect(page.getByText(/Verified synthetic model SHA-256/)).toBeVisible()
  }
  if (screenshots) await page.screenshot({ path: resolve(screenshots, 'compression-executed.png'), fullPage: true })
  await page.getByRole('button', { name: 'Return to precomputed measurement' }).click()
  await expect(page.getByRole('heading', { name: 'Precomputed measurement' })).toBeVisible()
})

const screenshots = process.env.STUDIO_SCREENSHOTS

const modules = ['overview', 'explorer', 'compression', 'models', 'analytics', 'reports', 'privacy'] as const
for (const viewport of [{ name: 'desktop', width: 1440, height: 900 }, { name: 'mobile', width: 390, height: 844 }]) {
  test(`renders and captures all Graphite modules on ${viewport.name}`, async ({ page, baseURL }) => {
    await page.setViewportSize(viewport)
    await page.emulateMedia({ reducedMotion: 'reduce' })
    const external = new Set<string>()
    page.on('request', request => { if (!request.url().startsWith(`${baseURL}/`)) external.add(request.url()) })
    for (const module of modules) {
      const began = performance.now()
      await page.goto('/#' + module)
      await expect(page.getByRole('heading', { level: 1 })).toBeVisible()
      if (module === 'overview' || module === 'explorer') await expect(page.locator('.signal-plot .scatterlayer .trace')).toHaveCount(6)
      if (module === 'compression') await expect(page.locator('.compression-plot .trace')).toHaveCount(7)
      if (module === 'overview' || module === 'explorer' || module === 'compression') {
        console.log(`Graphite ${module}/${viewport.name}: first plot ${Math.round(performance.now() - began)} ms`)
      }
      if (module === 'analytics') await expect(page.getByRole('table').getByRole('row')).toHaveCount(13)
      if (module === 'models' || module === 'analytics') await expect(page.locator('.intelligence-plot .trace').first()).toBeVisible()
      if (module === 'reports') await expect(page.getByRole('link', { name: 'Download synthetic JSON' })).toBeVisible()
      if (module === 'privacy') await expect(page.getByRole('heading', { name: 'Local dependencies' })).toBeVisible()
      await expect(page.getByRole('navigation', { name: 'Research Studio' })).toBeInViewport()
      expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(viewport.width)
      const audit = await new AxeBuilder({ page }).withTags(['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa']).analyze()
      expect(audit.violations.map(item => item.id)).toEqual([])
      const path = process.env.STUDIO_SCREENSHOTS
      if (path) await page.screenshot({ path: resolve(path, `${module}-${viewport.name}.png`), fullPage: viewport.name === 'mobile' || module === 'compression' || module === 'explorer' || module === 'models' || module === 'analytics' || module === 'reports' })
      await page.evaluate(() => window.scrollTo(0, document.documentElement.scrollHeight))
      await expect(page.getByRole('navigation', { name: 'Research Studio' })).toBeInViewport()
    }
    expect([...external]).toEqual([])
  })
}

import { expect, test } from '@playwright/test'
import { createHash } from 'node:crypto'
import { resolve } from 'node:path'

const screenshotDir = process.env.STUDIO_SCREENSHOTS

test('changes classifier and curve while retaining development confusion and model metrics', async ({ page }) => {
  await page.goto('/#models')
  await expect(page.getByRole('rowheader', { name: 'RBF SVM' })).toBeVisible()
  await expect(page.getByRole('heading', { name: 'Confusion matrix' })).toBeVisible()
  await expect(page.locator('.intelligence-plot .trace')).toHaveCount(2)
  await page.getByRole('combobox', { name: 'Curve' }).selectOption('learning')
  await expect(page.getByText('Fit loss · Compact CNN · fit groups only')).toBeVisible()
  await expect(page.locator('.intelligence-plot .trace')).toHaveCount(1)
  await page.getByRole('combobox', { name: 'Classifier' }).selectOption('svm')
  await page.getByRole('combobox', { name: 'Curve' }).selectOption('roc')
  await expect(page.getByText('ROC · RBF SVM · held-out synthetic development')).toBeVisible()
  await expect(page.locator('.intelligence-plot .trace')).toHaveCount(2)
})

test('uses the design Pareto front, paired detection and measured decoder projection', async ({ page }) => {
  await page.goto('/#analytics')
  await expect(page.getByText('Dotted line · non-dominated design points in rate and RMSE')).toBeVisible()
  await expect(page.locator('.intelligence-plot .trace')).toHaveCount(5)
  await page.getByRole('combobox', { name: 'Rate' }).selectOption('bits_per_sample_with_decoder')
  await page.getByRole('combobox', { name: 'Groups' }).selectOption('development')
  await expect(page.getByText('Development observations · independent of Pareto selection')).toBeVisible()
  await expect(page.locator('.intelligence-plot .trace')).toHaveCount(4)
  const analysis = page.getByRole('combobox', { name: 'Analysis' })
  await analysis.selectOption('detection')
  await expect(page.getByText('Dotted line · detector on original windows')).toBeVisible()
  await expect(page.locator('.intelligence-plot .trace')).toHaveCount(5)
  if (screenshotDir) await page.screenshot({ path: resolve(screenshotDir, 'analytics-detection.png') })
  await analysis.selectOption('amortization')
  await expect(page.getByText('Projection from measured stream and decoder bytes')).toBeVisible()
  await expect(page.locator('.intelligence-plot .trace')).toHaveCount(2)
  if (screenshotDir) await page.screenshot({ path: resolve(screenshotDir, 'analytics-amortization.png') })
})

test('downloads the authorized JSON and reads capability status from FastAPI', async ({ page, request }) => {
  const metadata = await (await request.get('/api/v1/research/report')).json()
  await page.goto('/#reports')
  await expect(page.getByRole('heading', { name: 'Autoencoder reconstruction audit' })).toBeVisible()
  const downloadEvent = page.waitForEvent('download')
  await page.getByRole('link', { name: 'Download synthetic JSON' }).click()
  const download = await downloadEvent
  expect(download.suggestedFilename()).toBe('neurotrace-synthetic-v0.8.json')
  const stream = await download.createReadStream()
  const hash = createHash('sha256')
  for await (const chunk of stream) hash.update(chunk)
  expect(hash.digest('hex')).toBe(metadata.sha256)
  await page.getByRole('link', { name: 'Settings & Privacy', exact: true }).click()
  await expect(page.getByRole('heading', { name: 'Local dependencies' })).toBeVisible()
  await expect(page.getByText('Reserved', { exact: true })).toBeVisible()
  await expect(page.getByText('torch', { exact: true })).toBeVisible()
})

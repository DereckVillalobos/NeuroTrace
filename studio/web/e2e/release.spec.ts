import { expect, test } from '@playwright/test'

test('blocks a partial proxy, then recovers on retry', async ({ page }) => {
  const path = '**/api/v1/research/export'
  await page.route(path, route => route.fulfill({ status: 404 }))
  await page.goto('/')
  await expect(page.getByRole('alert')).toContainText('Required API endpoint')
  await expect(page.getByText('API connected', { exact: true })).toHaveCount(0)
  await page.unroute(path)
  await page.getByRole('button', { name: 'Retry' }).click()
  await expect(page.getByText('API connected', { exact: true })).toBeVisible()
  await expect(page.locator('.signal-plot .trace')).toHaveCount(6)
})

test('refuses a mismatched frontend and API schema', async ({ page }) => {
  await page.route('**/api/v1/readiness', async route => {
    const response = await route.fetch()
    const state = await response.json()
    await route.fulfill({ response, json: { ...state, api_schema: -1 } })
  })
  await page.goto('/')
  await expect(page.getByRole('alert')).toContainText('release or schema mismatch')
  await expect(page.getByText('API connected', { exact: true })).toHaveCount(0)
})

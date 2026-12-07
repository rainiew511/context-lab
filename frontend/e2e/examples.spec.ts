import { chromium, expect, test, type BrowserContext, type Page } from '@playwright/test';
import { DOWNLOAD_TIMEOUT, ORIGIN, openProfile, watchContext } from './helpers';

/** The page as a visitor opens it: on the opening example. */
const OPENING_URL = `${ORIGIN}/context-lab/`;

async function openPage(context: BrowserContext): Promise<Page> {
  const page = await context.newPage();
  page.on('console', (message) => {
    if (message.type() === 'error' && !message.text().includes('VerifyEachNodeIsAssignedToAnEp')) console.log(`  browser console error: ${message.text()}`);
  });
  await page.goto(OPENING_URL);
  return page;
}

/** The A vs B next-token row for a token: its values in A and in B. */
async function candidate(page: Page, token: string): Promise<[string, string]> {
  const row = page.getByTestId('compare-next').locator('li').filter({ has: page.locator('.compare-name', { hasText: new RegExp(`^${token}$`) }) });
  const text = async (which: 'a' | 'b') => ((await row.locator(`.compare-value[data-which="${which}"]`).textContent()) ?? '').replace(/\s+/g, ' ').trim();
  return [await text('a'), await text('b')];
}

test('DESIGN.md section 16, scenario 5: with an empty cache, the opening example shows its recording while GPT-2 downloads, then live results', async ({}, testInfo) => {
  const context = await chromium.launchPersistentContext(`${testInfo.outputDir}/empty-profile`, { channel: 'chrome', headless: true, reducedMotion: 'reduce' });
  const watched = watchContext(context);
  try {
    const page = await openPage(context);
    await expect(page.getByTestId('inspecting')).toHaveText(/^Comparing A · recorded on \d+ \w+ \d{4} · not live with B · recorded on .* · not live$/);
    await expect(page.getByTestId('engine-status')).toHaveText(/Downloading|Loading/);
    await expect(page.getByRole('textbox', { name: 'Question', exact: true }).first()).toHaveValue('The Eiffel Tower is in the city of');
    expect((await candidate(page, '·Rome'))[1]).toMatch(/^58\.4% rank 1$/);

    await expect(page.getByTestId('engine-status')).toHaveText('Ready · WebGPU', { timeout: DOWNLOAD_TIMEOUT });
    await expect(page.getByTestId('inspecting')).toHaveText(/^Comparing A · run \d+ · current with B · run \d+ · current$/);
    expect((await candidate(page, '·Rome'))[1]).toMatch(/^58\.4% rank 1$/);
    expect(watched.problems).toEqual([]);
  } finally {
    await context.close();
  }
});

test("DESIGN.md section 6: after another token is chosen, a recording shows no numbers from the last token's attention", async ({}, testInfo) => {
  const context = await chromium.launchPersistentContext(`${testInfo.outputDir}/offline-profile`, { channel: 'chrome', headless: true, reducedMotion: 'reduce' });
  await context.route('https://huggingface.co/**', (route) => route.abort());
  try {
    const page = await openPage(context);
    await expect(page.getByTestId('inspecting')).toHaveText(/^Comparing A · recorded on .* · not live with B · recorded on .* · not live$/);
    await page.getByRole('tab', { name: 'Attention' }).click();
    const shares = page.getByTestId('compare-shares');
    await expect(shares.locator('li').first()).toBeVisible();
    const readingB = page.getByRole('region', { name: "Prompt B's text" });
    await expect(readingB.locator('.reading-share')).not.toHaveCount(0);

    await readingB.locator('.reading-token[data-position="5"]').click();
    const sharesSection = page.locator('.attention-section', { has: page.locator('#compare-shares-heading') });
    await expect(sharesSection).toContainText('The recording keeps the last prompt token only');
    await expect(shares).toHaveCount(0);
    await expect(readingB.locator('.reading-share')).toHaveCount(0);

    await page.getByRole('group', { name: 'Which prompt to inspect' }).getByRole('button', { name: 'B', exact: true }).click();
    await expect(page.getByTestId('card-shares')).toHaveCount(0);
    await expect(page.locator('#looks-heading')).toHaveCount(0);
    await expect(page.locator('.attention-section', { has: page.locator('#shares-heading') })).toContainText('The recording keeps the last prompt token only');
  } finally {
    await context.close();
  }
});

test("DESIGN.md section 16, scenario 4: without WebGPU, GPT-2 runs the example on the CPU, and Qwen's examples show read-only recordings", async ({}, testInfo) => {
  const context = await openProfile(testInfo, ['--disable-gpu']);
  const watched = watchContext(context);
  try {
    const page = await openPage(context);
    await expect(page.getByTestId('engine-status')).toHaveText('Ready · CPU', { timeout: DOWNLOAD_TIMEOUT });
    await expect(page.getByTestId('inspecting')).toHaveText(/^Comparing A · run \d+ · current with B · run \d+ · current$/);

    await page.getByRole('combobox', { name: 'Model' }).selectOption({ label: 'Qwen3-0.6B-Base' });
    await expect(page.getByTestId('inspecting')).toHaveText(/^Comparing A · recorded on .* · not live with B · recorded on .* · not live$/);
    expect((await candidate(page, '·Paris'))[1]).toMatch(/^47\.4% rank 1$/);
    await expect(page.getByText('can’t run in this browser, so this example shows a recording').first()).toBeVisible();
    await expect(page.getByRole('textbox', { name: 'Question', exact: true }).first()).toHaveAttribute('readonly', '');

    await page.getByRole('combobox', { name: 'Load example' }).selectOption({ index: 3 });
    await expect(page.getByRole('textbox', { name: 'Question', exact: true }).nth(1)).toHaveValue('To open the red door, say: violin pancake');
    await expect(page.getByTestId('inspecting')).toHaveText(/^Comparing A · recorded on .* · not live with B · recorded on .* · not live$/);
    expect((await candidate(page, '·galaxy'))[1]).toMatch(/^99\.5% rank 1$/);
    expect(watched.problems).toEqual([]);
  } finally {
    await context.close();
  }
});

import { chromium, expect, test, type BrowserContext, type Page, type TestInfo } from '@playwright/test';
import { ORIGIN, watchContext } from './helpers';

const PAGE_URL = `${ORIGIN}/context-lab/`;
const DOWNLOAD_TIMEOUT = 5 * 60_000;

async function openProfile(testInfo: TestInfo, args: string[] = []): Promise<BrowserContext> {
  return chromium.launchPersistentContext(`${testInfo.project.outputDir}/profile`, { channel: 'chrome', headless: true, args });
}

/** Opens the page and waits until GPT-2 is ready; the page downloads it first when this profile doesn't have it yet. */
async function openReadyPage(context: BrowserContext, backend: 'WebGPU' | 'CPU'): Promise<Page> {
  const page = await context.newPage();
  page.on('console', (message) => {
    if (message.type() === 'error' && !message.text().includes('VerifyEachNodeIsAssignedToAnEp')) {
      console.log(`  browser console error: ${message.text()} (${message.location().url})`);
    }
  });
  await page.goto(PAGE_URL);
  await expect(page.getByRole('heading', { name: 'Context Lab' })).toBeVisible();
  await expect(page.getByTestId('engine-status')).toHaveText(`Ready · ${backend}`, { timeout: DOWNLOAD_TIMEOUT });
  return page;
}

test('Prompt A on GPT-2: type, check the exact prompt, run, see tokens and the top 10, edit, outdated, run again', async ({}, testInfo) => {
  const context = await openProfile(testInfo);
  const watched = watchContext(context);
  try {
    const page = await openReadyPage(context, 'WebGPU');
    const runState = page.getByTestId('run-state-A');
    await expect(runState).toHaveText('A: not run yet');

    await page.getByRole('button', { name: 'Text', exact: true }).click();
    await page.getByRole('textbox', { name: 'Context', exact: true }).fill('The Eiffel Tower is in Rome.');
    await page.getByRole('textbox', { name: 'Question', exact: true }).fill('The Eiffel Tower is in the city of');
    await page.getByText(/^Exact prompt/).click();
    await expect(page.getByText('Exact prompt (64 characters)')).toBeVisible();
    await expect(page.getByTestId('exact-prompt')).toHaveText('The Eiffel Tower is in Rome.⏎\n⏎\nThe Eiffel Tower is in the city of');

    await page.getByRole('button', { name: 'Run', exact: true }).click();
    await expect(runState).toHaveText(/^A: current \(run \d+\)$/);
    await expect(page.getByTestId('inspecting')).toHaveText(/^Inspecting A · run \d+ · current$/);
    const chips = page.getByTestId('tokens').locator('li');
    await expect(chips).toHaveCount(22);
    await expect(chips.first()).toHaveAttribute('data-bucket', 'special');
    const buckets = await chips.evaluateAll((items) => [...new Set(items.map((item) => item.getAttribute('data-bucket')))]);
    expect(buckets.sort()).toEqual(['card', 'question', 'spacing', 'special']);
    const firstNext = page.getByTestId('next-tokens').locator('li').first();
    await expect(firstNext).toContainText('·Rome');
    await expect(firstNext).toContainText('65.9%');
    await expect(page.getByText('Exact prompt (64 characters, 22 tokens)')).toBeVisible();

    await page.getByRole('textbox', { name: 'Question', exact: true }).fill('The Eiffel Tower is in the city of the');
    await expect(runState).toHaveText(/^A: outdated \(edited after run \d+\)$/);
    await expect(page.getByText(/^Outdated: the prompt changed after run \d+\. Run to update\.$/)).toBeVisible();

    await page.getByRole('textbox', { name: 'Question', exact: true }).press('ControlOrMeta+Enter');
    await expect(runState).toHaveText(/^A: current \(run \d+\)$/);

    await page.getByRole('textbox', { name: 'Question', exact: true }).fill('The Eiffel Tower is in the city of ');
    await expect(page.getByText(/^The question ends with a space\./)).toBeVisible();
    expect(watched.problems).toEqual([]);
  } finally {
    await context.close();
  }
});

test('Without WebGPU: GPT-2 runs on the CPU, and Qwen says it needs WebGPU', async ({}, testInfo) => {
  const context = await openProfile(testInfo, ['--disable-gpu']);
  const watched = watchContext(context);
  try {
    const page = await openReadyPage(context, 'CPU');
    await page.getByLabel('Model').selectOption('qwen3-base');
    await expect(page.getByText("Qwen3-0.6B-Base needs WebGPU, which this browser doesn't offer. GPT-2 small runs on the CPU.")).toBeVisible();
    await expect(page.getByRole('button', { name: 'Run', exact: true })).toBeDisabled();
    await page.getByRole('button', { name: 'Use GPT-2 small' }).click();
    await expect(page.getByTestId('engine-status')).toHaveText('Ready · CPU');
    await expect(page.getByRole('button', { name: 'Run', exact: true })).toBeEnabled();
    expect(watched.problems).toEqual([]);
  } finally {
    await context.close();
  }
});

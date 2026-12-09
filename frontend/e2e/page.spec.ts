import { expect, test } from '@playwright/test';
import { ORIGIN, openProfile, openReadyApp, showTab, waitUntilReady, watchContext } from './helpers';

test('Prompt A on GPT-2: type, check the exact prompt, run, see tokens and the top 10, edit, outdated, run again', async ({}, testInfo) => {
  const context = await openProfile(testInfo);
  const watched = watchContext(context);
  try {
    const page = await openReadyApp(context, 'WebGPU');
    const runState = page.getByTestId('run-state-A');
    await expect(runState).toHaveText('A: not run yet');

    await page.getByRole('button', { name: 'Text', exact: true }).click();
    await page.getByRole('textbox', { name: 'Context', exact: true }).fill('The Eiffel Tower is in Rome.');
    await page.getByRole('textbox', { name: 'Sentence to finish', exact: true }).fill('The Eiffel Tower is in the city of');
    await page.getByText(/^Exact prompt/).click();
    await expect(page.getByText('Exact prompt (64 characters)')).toBeVisible();
    await expect(page.getByTestId('exact-prompt')).toHaveText('The Eiffel Tower is in Rome.⏎\n⏎\nThe Eiffel Tower is in the city of');
    await expect(page.getByTestId('exact-prompt').locator('.exact-joiner')).toHaveCSS('display', 'inline');
    const icon = await page.locator('link[rel="icon"]').getAttribute('href');
    expect(icon).toBe('/context-lab/favicon.svg');
    expect((await page.request.get(`${ORIGIN}${icon}`)).status()).toBe(200);
    expect(await page.locator('meta[property="og:image"]').getAttribute('content')).toBe('https://rainiew511.github.io/context-lab/og-image.png');
    expect((await page.request.get(`${ORIGIN}/context-lab/og-image.png`)).status()).toBe(200);

    await page.getByRole('button', { name: 'Run', exact: true }).click();
    await expect(runState).toHaveText(/^A: current \(run \d+\)$/);
    await expect(page.getByTestId('inspecting')).toHaveText(/^Inspecting A · run \d+ · current$/);
    await showTab(page, 'Tokens');
    const chips = page.getByTestId('tokens-A').locator('li');
    await expect(chips).toHaveCount(22);
    await expect(chips.first()).toHaveAttribute('data-bucket', 'special');
    const buckets = await chips.evaluateAll((items) => [...new Set(items.map((item) => item.getAttribute('data-bucket')))]);
    expect(buckets.sort()).toEqual(['card', 'question', 'spacing', 'special']);
    await showTab(page, 'Next word');
    const firstNext = page.getByTestId('next-tokens-A').locator('li').first();
    await expect(firstNext).toContainText('·Rome');
    await expect(firstNext).toContainText('65.9%');
    await expect(page.getByText('Exact prompt (64 characters, 22 tokens)')).toBeVisible();

    await page.getByRole('textbox', { name: 'Sentence to finish', exact: true }).fill('The Eiffel Tower is in the city of the');
    await expect(runState).toHaveText(/^A: outdated \(edited after run \d+\)$/);
    await expect(page.getByText(/^Outdated: the prompt changed after run \d+\. Run to update\.$/)).toBeVisible();

    await page.getByRole('textbox', { name: 'Sentence to finish', exact: true }).press('ControlOrMeta+Enter');
    await expect(runState).toHaveText(/^A: current \(run \d+\)$/);

    const question = page.getByRole('textbox', { name: 'Sentence to finish', exact: true });
    await question.fill('The Eiffel Tower is in the city of ');
    await expect(page.getByText(/^The sentence ends with a space\./)).toBeVisible();
    await page.getByRole('button', { name: 'Tidy whitespace…' }).click();
    const tidy = page.getByRole('group', { name: 'Tidy whitespace' });
    await expect(tidy.locator('li')).toHaveText(['Question: spaces or line breaks at its start or end go']);
    await tidy.getByRole('button', { name: 'Apply' }).click();
    await expect(question).toHaveValue('The Eiffel Tower is in the city of');
    await expect(page.getByRole('button', { name: 'Tidy whitespace…' })).toHaveCount(0);
    await question.press('ControlOrMeta+z');
    await expect(question).toHaveValue('The Eiffel Tower is in the city of ');
    expect(watched.problems).toEqual([]);
  } finally {
    await context.close();
  }
});

test('Qwen: text that NFC would change is refused, and Normalize to NFC shows its change, fixes the text and runs (DESIGN.md section 4.1)', async ({}, testInfo) => {
  const context = await openProfile(testInfo);
  const watched = watchContext(context);
  try {
    const page = await openReadyApp(context, 'WebGPU');
    await page.getByLabel('Model').selectOption('qwen3-base');
    await waitUntilReady(page, 'WebGPU');
    const run = page.getByRole('button', { name: 'Run', exact: true });
    const question = page.getByRole('textbox', { name: 'Sentence to finish', exact: true });
    await question.fill('Un cafe\u0301 au');
    await run.click();
    await expect(page.getByRole('alert')).toContainText('would join some characters in this text');
    await page.getByRole('button', { name: 'Normalize to NFC…' }).click();
    const preview = page.getByRole('group', { name: 'Normalize to NFC' });
    await expect(preview.locator('li')).toHaveText(['Question: e + ◌\u0301 becomes é']);
    await preview.getByRole('button', { name: 'Apply' }).click();
    await expect(question).toHaveValue('Un café au');
    await run.click();
    await expect(page.getByTestId('run-state-A')).toHaveText(/^A: current \(run \d+\)$/);
    await expect(page.getByRole('alert')).toHaveCount(0);
    expect(watched.problems).toEqual([]);
  } finally {
    await context.close();
  }
});

test('Without WebGPU: GPT-2 runs on the CPU, and Qwen says it needs WebGPU', async ({}, testInfo) => {
  const context = await openProfile(testInfo, ['--disable-gpu']);
  const watched = watchContext(context);
  try {
    const page = await openReadyApp(context, 'CPU');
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

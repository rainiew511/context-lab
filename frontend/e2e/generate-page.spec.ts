import { expect, test, type Page, type TestInfo } from '@playwright/test';
import greedyFixture from '../../tools/fixtures/greedy.json' with { type: 'json' };
import type { FamilyKey } from '../src/engine/models';
import { showToken } from '../src/viz/format';
import { openProfile, openReadyApp, record, showTab, waitUntilReady, watchContext } from './helpers';

/** A step whose PyTorch top two probabilities are closer than this is a near tie (DESIGN.md sections 7 and 16). */
const NEAR_TIE_MARGIN = 1e-5;

/** Fixture prompts to generate from, with how many steps; the steps cover unfinished characters and end of text. */
const CASES: Readonly<Record<FamilyKey, ReadonlyArray<{ readonly prefix: string; readonly steps: number }>>> = {
  gpt2: [
    { prefix: 'The Eiffel Tower', steps: 3 },
    { prefix: '埃菲尔铁塔', steps: 3 },
    { prefix: '(Reporting', steps: 5 },
  ],
  'qwen3-base': [
    { prefix: 'The Eiffel Tower', steps: 3 },
    { prefix: 'Party emojis', steps: 4 },
    { prefix: '</html>', steps: 1 },
  ],
};

const tokenChips = (page: Page) => page.getByTestId('tokens-A').locator('li');
const generatedChips = (page: Page) => page.getByTestId('tokens-A').locator('li[data-bucket="generated"]');

/** The token IDs the chips show, read from their descriptions ("ID 10598 · …"). */
async function chipIds(chips: ReturnType<typeof tokenChips>): Promise<number[]> {
  const labels = await chips.evaluateAll((items) => items.map((item) => item.getAttribute('aria-label') ?? ''));
  return labels.map((label) => Number(/: ID (\d+) · /.exec(label)?.[1] ?? Number.NaN));
}

/** Types a prompt: text before its first paragraph break goes in the context, the rest in the question. */
async function enterPrompt(page: Page, prompt: string): Promise<void> {
  await page.getByRole('button', { name: 'Text', exact: true }).click();
  const paragraphBreak = prompt.indexOf('\n\n');
  await page.getByRole('textbox', { name: 'Context', exact: true }).fill(paragraphBreak < 0 ? '' : prompt.slice(0, paragraphBreak));
  await page.getByRole('textbox', { name: 'Sentence to finish', exact: true }).fill(paragraphBreak < 0 ? prompt : prompt.slice(paragraphBreak + 2));
}

async function runAndWait(page: Page): Promise<void> {
  await page.getByRole('button', { name: 'Run', exact: true }).click();
  await expect(page.getByTestId('run-state-A')).toHaveAttribute('data-state', 'current');
}

/**
 * For each case, runs the prompt and presses Generate 1 step by step, as a visitor would (DESIGN.md section 16, scenario 3).
 * Every step must give PyTorch's greedy token and decoded text, unless PyTorch's top two were a near tie.
 */
async function checkGreedyInPage(page: Page, model: FamilyKey, testInfo: TestInfo): Promise<void> {
  const generate = page.getByRole('button', { name: /^(Generate 1|Generating…)$/ });
  const stepMilliseconds: number[] = [];
  const nearTies: string[] = [];
  let pendingStepsSeen = 0;
  await showTab(page, 'Tokens');
  for (const { prefix, steps } of CASES[model]) {
    const entry = greedyFixture[model].prompts.find((candidate) => candidate.prompt.startsWith(prefix));
    if (entry === undefined) throw new Error(`no fixture prompt starts with ${prefix}`);
    await enterPrompt(page, entry.prompt);
    await runAndWait(page);
    expect(await chipIds(tokenChips(page)), `input IDs of ${prefix}`).toEqual(entry.input_ids);
    for (const [index, step] of entry.steps.slice(0, steps).entries()) {
      const started = Date.now();
      await generate.click();
      await expect(generatedChips(page)).toHaveCount(index + 1);
      await expect(page.getByTestId('run-state-A')).toHaveAttribute('data-state', 'current');
      stepMilliseconds.push(Date.now() - started);
      const ids = await chipIds(generatedChips(page));
      if (ids[index] !== step.id) {
        const gap = step.probability - step.runner_up_probability;
        expect(gap, `${prefix}, step ${index + 1}: the page picked ${ids[index]}, PyTorch ${step.id}`).toBeLessThan(NEAR_TIE_MARGIN);
        nearTies.push(`${prefix}, step ${index + 1}`);
        break;
      }
      await expect(page.getByTestId('generated-A').locator('.generated')).toHaveText(showToken(step.text));
      if (step.pending_bytes === '') {
        await expect(page.getByTestId('pending-A')).toHaveCount(0);
      } else {
        await expect(page.getByTestId('pending-A')).toHaveText(step.pending_bytes);
        pendingStepsSeen++;
      }
    }
    if (entry.steps[steps - 1]?.is_end_of_text === true) {
      await expect(page.getByTestId('generated-A').getByText('End of text')).toBeVisible();
      await expect(generate).toBeDisabled();
    }
    await page.getByRole('button', { name: 'Clear', exact: true }).click();
    await expect(generatedChips(page)).toHaveCount(0);
  }
  await record(
    `${model}, WebGPU, Generate 1 in the page`,
    { steps: stepMilliseconds.length, nearTies, pendingStepsSeen, millisecondsPerStep: { fastest: Math.min(...stepMilliseconds), slowest: Math.max(...stepMilliseconds) } },
    testInfo,
  );
  expect(pendingStepsSeen).toBeGreaterThan(0);
}

test('GPT-2 in the page: Generate 1 gives PyTorch greedy tokens; candidates, Remove last token and Edit as text', async ({}, testInfo) => {
  const context = await openProfile(testInfo);
  const watched = watchContext(context);
  try {
    const page = await openReadyApp(context, 'WebGPU');
    await checkGreedyInPage(page, 'gpt2', testInfo);

    const entry = greedyFixture.gpt2.prompts[0];
    if (entry === undefined) throw new Error('no fixture prompt');
    await enterPrompt(page, entry.prompt);
    await runAndWait(page);
    await showTab(page, 'Next word');
    const second = page.getByTestId('next-tokens-A').getByRole('button').nth(1);
    const piece = await second.locator('.bar-token').innerText();
    await second.click();
    await showTab(page, 'Tokens');
    await expect(generatedChips(page)).toHaveCount(1);
    await expect(page.getByTestId('run-state-A')).toHaveAttribute('data-state', 'current');
    await expect(generatedChips(page).first()).toHaveText(piece);
    await page.getByRole('button', { name: 'Remove last token', exact: true }).click();
    await expect(generatedChips(page)).toHaveCount(0);
    await expect(page.getByTestId('run-state-A')).toHaveAttribute('data-state', 'current');

    await page.getByRole('button', { name: 'Generate 1', exact: true }).click();
    await expect(page.getByTestId('generated-A').locator('.generated')).toHaveText(showToken(entry.steps[0]?.text ?? ''));
    await expect(page.getByTestId('run-state-A')).toHaveAttribute('data-state', 'current');
    await page.getByRole('button', { name: 'Edit as text', exact: true }).click();
    await expect(page.getByRole('textbox', { name: 'Sentence to finish', exact: true })).toHaveValue(`The Eiffel Tower is in the city of${entry.steps[0]?.text ?? ''}`);
    await expect(page.getByTestId('generated-A')).toHaveCount(0);
    await expect(page.getByTestId('run-state-A')).toHaveAttribute('data-state', 'outdated');
    expect(watched.problems).toEqual([]);
  } finally {
    await context.close();
  }
});

test('Qwen in the page: Generate 1 gives PyTorch greedy tokens, unfinished emoji bytes and end of text', async ({}, testInfo) => {
  const context = await openProfile(testInfo);
  const watched = watchContext(context);
  try {
    const page = await openReadyApp(context, 'WebGPU');
    await page.getByRole('combobox', { name: 'Model' }).selectOption({ label: 'Qwen3-0.6B-Base' });
    await waitUntilReady(page, 'WebGPU');
    await checkGreedyInPage(page, 'qwen3-base', testInfo);
    expect(watched.problems).toEqual([]);
  } finally {
    await context.close();
  }
});

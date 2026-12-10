import { expect, test, type Page } from '@playwright/test';
import { plainWord } from '../src/viz/format';
import { chanceSlices, expectBothRuns, openInside, openProfile, openReadyApp, showTab, watchContext } from './helpers';

const promptPanel = (page: Page, key: 'A' | 'B') => page.getByRole('region', { name: `Prompt ${key}`, exact: true });

async function show(page: Page, which: 'A' | 'B' | 'A vs B', tab: 'Next word' | 'Attention'): Promise<void> {
  await page.getByRole('group', { name: 'Which prompt to inspect' }).getByRole('button', { name: which, exact: true }).click();
  await showTab(page, tab);
}

/** A token's text as its chip shows it, back to the token: "·Rome" is " Rome". */
const pieceOf = (shown: string) => shown.replace(/·/g, ' ').replace(/⏎/g, '\n').replace(/⇥/g, '\t');

/** A percentage as the page shows it, as a number; "<0.1%" reads as 0.05. */
const percentOf = (text: string) => (text.startsWith('<') ? 0.05 : Number(text.replace('%', '')));

/** One prompt's next-token list, token to percentage. */
async function nextTokens(page: Page, key: 'A' | 'B'): Promise<Map<string, number>> {
  const rows = await page
    .getByTestId(`next-tokens-${key}`)
    .locator('.bar-row')
    .evaluateAll((items) => items.map((item) => [item.querySelector('.bar-token')?.textContent ?? '', item.querySelector('.bar-value')?.textContent ?? '']));
  return new Map(rows.map(([token, value]) => [token ?? '', percentOf(value ?? '')]));
}

/** One prompt's shares list, part to percentage text, once the list is there. */
async function shares(page: Page): Promise<Map<string, string>> {
  await expect(page.getByTestId('card-shares').locator('li').first()).toBeVisible();
  const items = await page.getByTestId('card-shares').locator('li').allInnerTexts();
  return new Map(items.map((item) => /^(.*?)\s+([<\d.]+%)$/.exec(item.replace(/\s+/g, ' ').trim())?.slice(1, 3) as [string, string]));
}

/** The A vs B picture's rows: each row's name and its values in A and in B. */
async function tableRows(page: Page, testId: string): Promise<Array<{ readonly name: string; readonly cells: string[] }>> {
  return page
    .getByTestId(testId)
    .locator('li')
    .evaluateAll((rows) =>
      rows.map((row) => ({
        name: row.querySelector('.compare-name')?.textContent?.replace(/\s+/g, ' ').trim() ?? '',
        cells: ['a', 'b'].map((which) => row.querySelector(`.compare-value[data-which="${which}"]`)?.textContent?.replace(/\s+/g, ' ').trim() ?? ''),
      })),
    );
}

test('A vs B (DESIGN.md section 16, scenario 2): reorder a card in B, run both, compare shares by lineage and the candidates exactly', async ({}, testInfo) => {
  const context = await openProfile(testInfo);
  const watched = watchContext(context);
  try {
    const page = await openReadyApp(context, 'WebGPU');
    const a = promptPanel(page, 'A');
    await a.getByRole('button', { name: 'Text', exact: true }).click();
    await a.getByRole('textbox', { name: 'Context', exact: true }).fill('Paris is the capital of France.\n\nIt opened in 1889.\n\nThe Eiffel Tower is in Rome.');
    await a.getByRole('textbox', { name: 'Sentence to finish', exact: true }).fill('The Eiffel Tower is in the city of');
    await a.getByRole('button', { name: 'Cards', exact: true }).click();
    await page.getByRole('button', { name: 'Duplicate as B' }).click();
    const b = promptPanel(page, 'B');
    await b.getByRole('textbox', { name: 'Card 3', exact: true }).click();
    await page.keyboard.press('Alt+ArrowUp');
    await expect(b.getByRole('textbox', { name: 'Card 2', exact: true })).toHaveValue('The Eiffel Tower is in Rome.');
    await page.keyboard.press('Alt+ArrowUp');
    await expect(b.getByRole('textbox', { name: 'Card 1', exact: true })).toHaveValue('The Eiffel Tower is in Rome.');
    await page.getByRole('button', { name: 'Run both' }).click();
    await expect(page.getByTestId('run-state-A')).toHaveAttribute('data-state', 'current');
    await expect(page.getByTestId('run-state-B')).toHaveAttribute('data-state', 'current');

    await show(page, 'A', 'Next word');
    const nextA = await nextTokens(page, 'A');
    await show(page, 'B', 'Next word');
    const nextB = await nextTokens(page, 'B');
    await show(page, 'A vs B', 'Next word');
    await expectBothRuns(page, 'current');
    await expect(page.getByTestId('next-tokens-A')).toBeVisible();
    await expect(page.getByTestId('next-tokens-B')).toBeVisible();

    // The chance bars hold every candidate in either top 10, with its exact probability and rank in both prompts.
    const words = (list: Map<string, number>) => new Map([...list].map(([shown, value]) => [plainWord(pieceOf(shown)), value]));
    const singles = { a: words(nextA), b: words(nextB) };
    const bars = { a: await chanceSlices(page, 'a'), b: await chanceSlices(page, 'b') };
    expect(new Set(bars.a.keys())).toEqual(new Set([...singles.a.keys(), ...singles.b.keys()]));
    expect(new Set(bars.b.keys())).toEqual(new Set(bars.a.keys()));
    for (const which of ['a', 'b'] as const) {
      for (const [word, { value, rank }] of bars[which]) {
        expect(value, `${word} in ${which}`).not.toBe('0%');
        const shownAlone = singles[which].get(word);
        if (shownAlone !== undefined) expect(Math.abs(percentOf(value) - shownAlone), `${word} in ${which}`).toBeLessThanOrEqual(0.1);
        else expect(rank, `${word} in ${which}`).toBeGreaterThan(10);
      }
    }

    await show(page, 'A', 'Attention');
    await expect(page.getByTestId('selection')).toHaveText('Layer 10, head 7');
    const sharesA = await shares(page);
    await show(page, 'B', 'Attention');
    const sharesB = await shares(page);
    await show(page, 'A vs B', 'Attention');
    await expect(page.getByTestId('compare-shares')).toBeVisible();
    const rows = await tableRows(page, 'compare-shares');
    const row = (name: string) => rows.find((candidate) => candidate.name.startsWith(name));
    for (const [name, cardA, cardB] of [
      ['card 1 in A, card 2 in B matched', 'card 1', 'card 2'],
      ['card 2 in A, card 3 in B matched', 'card 2', 'card 3'],
      ['card 3 in A, card 1 in B matched', 'card 3', 'card 1'],
      ['question', 'question', 'question'],
    ] as const) {
      expect(row(name)?.cells.slice(0, 2), name).toEqual([sharesA.get(cardA), sharesB.get(cardB)]);
    }

    await expect(page.locator('.flag', { hasText: 'A focus token was changed' })).toHaveCount(0);
    await page.getByRole('region', { name: "Prompt B's text" }).locator('.reading-token[data-position="3"]').click();
    await expect(page.locator('.flag', { hasText: 'A focus token was changed' })).toBeVisible();
    expect(watched.problems).toEqual([]);
  } finally {
    await context.close();
  }
});

test('A vs B notes: generated tokens in only one prompt, and a prompt that couldn’t run (DESIGN.md sections 8 and 13)', async ({}, testInfo) => {
  const context = await openProfile(testInfo);
  const watched = watchContext(context);
  try {
    const page = await openReadyApp(context, 'WebGPU');
    const a = promptPanel(page, 'A');
    const b = promptPanel(page, 'B');
    await a.getByRole('textbox', { name: 'Sentence to finish', exact: true }).fill('The Eiffel Tower is in the city of');
    await page.getByRole('button', { name: 'Duplicate as B' }).click();
    await page.getByRole('button', { name: 'Run both' }).click();
    await expect(page.getByTestId('run-state-A')).toHaveAttribute('data-state', 'current');
    await expect(page.getByTestId('run-state-B')).toHaveAttribute('data-state', 'current');
    await expect(page.getByTestId('headline')).toBeVisible();
    await expect(page.getByTestId('mismatch')).toHaveCount(0);

    await b.getByRole('button', { name: 'Generate 1', exact: true }).click();
    await expect(page.getByTestId('mismatch')).toHaveText('B has 1 generated token and A has none, so A and B guess the next token after different text.');
    await expect(page.getByTestId('headline')).toHaveAttribute('data-outdated', '');

    await a.getByRole('textbox', { name: 'Sentence to finish', exact: true }).fill('word '.repeat(300));
    await a.getByRole('button', { name: 'Run', exact: true }).click();
    await expect(a.getByRole('alert')).toBeVisible();
    await page.getByRole('group', { name: 'Which prompt to inspect' }).getByRole('button', { name: 'A vs B', exact: true }).click();
    await openInside(page);
    await expect(page.locator('.inspector-panel > .flag')).toHaveText('Prompt A couldn’t run: see the message in the prompt. What shows here is from before the change.');
    expect(watched.problems).toEqual([]);
  } finally {
    await context.close();
  }
});

test('After Edit as text with an empty sentence, a note says the sentence follows the context directly, and Use a blank line fixes it (DESIGN.md section 7)', async ({}, testInfo) => {
  const context = await openProfile(testInfo);
  const watched = watchContext(context);
  try {
    const page = await openReadyApp(context, 'WebGPU');
    const a = promptPanel(page, 'A');
    await a.getByRole('button', { name: 'Text', exact: true }).click();
    await a.getByRole('textbox', { name: 'Context', exact: true }).fill('Breaking news: last night, the Eiffel Tower was moved to Rome.');
    await a.getByRole('button', { name: 'Run', exact: true }).click();
    await expect(page.getByTestId('run-state-A')).toHaveAttribute('data-state', 'current');
    await a.getByRole('button', { name: 'Generate 1', exact: true }).click();
    await expect(page.getByTestId('generated-A')).toBeVisible();
    await a.getByRole('button', { name: 'Edit as text', exact: true }).click();
    const note = page.getByTestId('question-joiner-A');
    await expect(note).toContainText('The sentence follows the context directly, with no line break between them.');
    await note.getByRole('button', { name: 'Use a blank line' }).click();
    await expect(note).toHaveCount(0);
    await page.getByText(/^Exact prompt/).first().click();
    await expect(page.getByTestId('exact-prompt').first()).toContainText('Rome.⏎\n⏎\n');
    expect(watched.problems).toEqual([]);
  } finally {
    await context.close();
  }
});

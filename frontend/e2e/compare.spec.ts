import { expect, test, type Page } from '@playwright/test';
import { openProfile, openReadyApp, watchContext } from './helpers';

const promptPanel = (page: Page, key: 'A' | 'B') => page.getByRole('region', { name: `Prompt ${key}`, exact: true });

async function show(page: Page, which: 'A' | 'B' | 'A vs B', tab: 'Next token' | 'Attention'): Promise<void> {
  await page.getByRole('group', { name: 'Which prompt to inspect' }).getByRole('button', { name: which, exact: true }).click();
  await page.getByRole('tab', { name: tab }).click();
}

/** A percentage as the page shows it, as a number; "<0.1%" reads as 0.05. */
const percentOf = (text: string) => (text.startsWith('<') ? 0.05 : Number(text.replace('%', '')));

/** One prompt's next-token list, token to percentage. */
async function nextTokens(page: Page): Promise<Map<string, number>> {
  const rows = await page
    .getByTestId('next-tokens')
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
    await expect(page.getByTestId('run-state-A')).toHaveText(/^A: current/);
    await expect(page.getByTestId('run-state-B')).toHaveText(/^B: current/);

    await show(page, 'A', 'Next token');
    const nextA = await nextTokens(page);
    await show(page, 'B', 'Next token');
    const nextB = await nextTokens(page);
    await show(page, 'A vs B', 'Next token');
    await expect(page.getByTestId('inspecting')).toHaveText(/^Inspecting A vs B · runs \d+ and \d+ · current$/);
    await expect(page.getByTestId('compare-next')).toBeVisible();
    const candidates = await tableRows(page, 'compare-next');
    expect(new Set(candidates.map((row) => row.name))).toEqual(new Set([...nextA.keys(), ...nextB.keys()]));
    for (const row of candidates) {
      const [inA = '', inB = ''] = row.cells;
      for (const [cell, single] of [
        [inA, nextA],
        [inB, nextB],
      ] as const) {
        const match = /^([<\d.]+%) rank (\d+)$/.exec(cell);
        expect(match, `${row.name}: ${cell}`).not.toBeNull();
        expect(match?.[1]).not.toBe('0%');
        const shownAlone = single.get(row.name);
        if (shownAlone !== undefined) expect(Math.abs(percentOf(match?.[1] ?? '') - shownAlone), row.name).toBeLessThanOrEqual(0.1);
        else expect(Number(match?.[2])).toBeGreaterThan(10);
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

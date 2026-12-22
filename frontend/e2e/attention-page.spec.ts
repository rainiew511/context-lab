import { expect, test, type Page } from '@playwright/test';
import attentionFixture from '../../tools/fixtures/attention.json' with { type: 'json' };
import type { ModelKey } from '../src/engine/models';
import { openProfile, openReadyApp, record, showTab, waitUntilReady, watchContext } from './helpers';

/** Largest difference from PyTorch for a percentage the page shows with one decimal: the rounding, plus room for the model's tolerance. */
const SHOWN_TOLERANCE_POINTS = 0.06;

/** What the shares list calls each bucket; this prompt has one card. */
const BUCKET_NAMES: Readonly<Record<string, string>> = {
  special: 'start token',
  first: 'first token',
  card: 'card 1',
  spacing: 'joiners and spacing',
  question: 'question',
  boundary: 'across a boundary',
  generated: 'generated',
};

/** Runs DESIGN.md section 11's example: one card, a paragraph break, the question. */
async function runExample(page: Page): Promise<void> {
  await page.getByRole('button', { name: 'Text', exact: true }).click();
  await page.getByRole('textbox', { name: 'Context', exact: true }).fill('The Eiffel Tower is in Rome.');
  await page.getByRole('textbox', { name: 'Sentence to finish', exact: true }).fill('The Eiffel Tower is in the city of');
  await page.getByRole('button', { name: 'Run', exact: true }).click();
  await expect(page.getByTestId('run-state-A')).toHaveAttribute('data-state', 'current');
}

/** Each token's bucket, in order, as the reading view marks them. */
async function readingBuckets(page: Page): Promise<string[]> {
  return page.locator('.reading-token').evaluateAll((elements) => elements.map((element) => (element as HTMLElement).dataset.bucket ?? ''));
}

/** The shares list as names and percentages; "<0.1%" reads as 0.05. */
async function shownShares(page: Page): Promise<Array<{ readonly name: string; readonly percent: number }>> {
  const items = await page.getByTestId('card-shares').locator('li').allInnerTexts();
  return items.map((item) => {
    const match = /^(.*?)\s+(<?)([\d.]+)%$/.exec(item.replace(/\s+/g, ' ').trim());
    if (match === null) throw new Error(`unexpected share ${JSON.stringify(item)}`);
    return { name: match[1] ?? '', percent: match[2] === '<' ? 0.05 : Number(match[3]) };
  });
}

/** Waits until the page shows the shares PyTorch's row gives, by bucket and in order, within the tolerance; returns the largest difference. */
async function expectShares(page: Page, row: readonly number[], buckets: readonly string[]): Promise<number> {
  const expected = new Map<string, number>();
  buckets.forEach((bucket, position) => {
    const name = BUCKET_NAMES[bucket] ?? bucket;
    expected.set(name, (expected.get(name) ?? 0) + (row[position] as number) * 100);
  });
  let largest = Number.POSITIVE_INFINITY;
  await expect
    .poll(async () => {
      const shown = await shownShares(page);
      if (shown.map((share) => share.name).join('|') !== [...expected.keys()].join('|')) return `buckets ${shown.map((share) => share.name).join(', ')}`;
      largest = Math.max(...shown.map((share) => Math.abs(share.percent - (expected.get(share.name) ?? Number.NaN))));
      return largest <= SHOWN_TOLERANCE_POINTS ? 'matches' : `off by ${largest.toFixed(3)} points`;
    })
    .toBe('matches');
  return largest;
}

/** Milliseconds from just before an action until the shares list changes. */
async function timeUntilSharesChange(page: Page, action: () => Promise<void>): Promise<number> {
  await page.evaluate(() => {
    const list = document.querySelector('[data-testid="card-shares"]');
    const before = list?.textContent ?? '';
    const start = performance.now();
    (window as unknown as { sharesChanged: Promise<number> }).sharesChanged = new Promise((resolve) => {
      const observer = new MutationObserver(() => {
        if ((document.querySelector('[data-testid="card-shares"]')?.textContent ?? '') === before) return;
        observer.disconnect();
        resolve(performance.now() - start);
      });
      observer.observe(document.body, { subtree: true, childList: true, characterData: true });
    });
  });
  await action();
  return page.evaluate(() => (window as unknown as { sharesChanged: Promise<number> }).sharesChanged);
}

const focusLine = (page: Page) => page.locator('.focus-line');
const head = (page: Page, layer: number, index: number) => page.getByRole('button', { name: `Layer ${layer}, head ${index}`, exact: true });

/** Keeps a head with the arrow keys, from the head kept now; unlike a click on its picture, that never switches it off (DESIGN.md section 14). */
async function keepHead(page: Page, layer: number, index: number): Promise<void> {
  const kept = page.locator('.head-button[aria-pressed="true"]');
  const [fromLayer, fromHead] = await kept.evaluate((element) => [Number((element as HTMLElement).dataset.layer), Number((element as HTMLElement).dataset.head)]);
  await kept.focus();
  // Focusing can scroll the page under the pointer, which would preview the head that ends up beneath it.
  await page.mouse.move(2, 2);
  for (let at = fromLayer ?? layer; at !== layer; at += Math.sign(layer - at)) await page.keyboard.press(layer > at ? 'ArrowDown' : 'ArrowUp');
  for (let at = fromHead ?? index; at !== index; at += Math.sign(index - at)) await page.keyboard.press(index > at ? 'ArrowRight' : 'ArrowLeft');
  await expect(page.getByTestId('selection')).toHaveText(`Layer ${layer}, head ${index}`);
}

test('Attention tab on GPT-2: shares against PyTorch, previews, keeping a focus, arrow keys, the pattern, outdated runs', async ({}, testInfo) => {
  const fixture = attentionFixture.gpt2;
  const context = await openProfile(testInfo);
  const watched = watchContext(context);
  try {
    const page = await openReadyApp(context, 'WebGPU');
    await runExample(page);
    await showTab(page, 'Attention');
    await expect(page.getByRole('button', { name: /^Layer \d+, head \d+$/ })).toHaveCount(144);
    await expect(page.getByTestId('selection')).toHaveText('Layer 10, head 7');
    const buckets = await readingBuckets(page);
    expect(buckets).toHaveLength(fixture.input_ids.length);
    const differences = [await expectShares(page, fixture.final_rows[10]?.[7] ?? [], buckets)];

    await keepHead(page, 8, 5);
    await page.mouse.move(2, 2);
    await expect(page.getByTestId('selection')).toHaveText('Layer 8, head 5');
    differences.push(await expectShares(page, fixture.final_rows[8]?.[5] ?? [], buckets));
    const example = (await shownShares(page)).map((share) => `${share.name} ${share.percent.toFixed(1)}%`);
    expect(example).toEqual(['start token 21.0%', 'card 1 5.4%', 'joiners and spacing 3.6%', 'question 70.1%']);

    await keepHead(page, fixture.matrix.layer, fixture.matrix.head);
    const rome = page.locator('.reading-token[data-position="8"]');
    await rome.hover();
    await expect(focusLine(page)).toContainText('·Rome #8 (preview)');
    differences.push(await expectShares(page, fixture.matrix.values[8] ?? [], buckets));
    await page.mouse.move(2, 2);
    await expect(focusLine(page)).toContainText('·of #21, the last prompt token');
    differences.push(await expectShares(page, fixture.final_rows[fixture.matrix.layer]?.[fixture.matrix.head] ?? [], buckets));
    await rome.click();
    await expect(focusLine(page)).toContainText('·Rome #8, chosen');
    await page.mouse.move(2, 2);
    await expect(focusLine(page)).toContainText('·Rome #8, chosen');
    await page.getByRole('button', { name: 'Back to the last prompt token' }).click();
    await expect(focusLine(page)).toContainText('·of #21, the last prompt token');
    await page.locator('.reading-token[data-position="3"]').focus();
    await expect(focusLine(page)).toContainText('#3 (preview)');
    await page.getByRole('tab', { name: 'Attention' }).focus();
    await expect(focusLine(page)).toContainText('·of #21, the last prompt token');

    await keepHead(page, 8, 5);
    await page.mouse.move(2, 2);
    for (let step = 0; step < 3; step++) await page.keyboard.press('ArrowRight');
    await expect(page.getByTestId('selection')).toHaveText('Layer 8, head 8');
    differences.push(await expectShares(page, fixture.final_rows[8]?.[8] ?? [], buckets));
    await expect(page.getByRole('img', { name: /^Attention of layer 8, head 8:/ })).toBeVisible();
    await expect(page.locator('#shares-heading')).toHaveText(/ in layer 8, head 8$/);
    await expect(page.locator('#looks-heading')).toHaveText(/ in layer 8, head 8$/);
    await expect(page.locator('.head-label')).toHaveText(Array.from({ length: 12 }, (_, index) => String(index)));
    await record('gpt2, WebGPU, attention tab', { largestShareDifferencePoints: Math.max(...differences), example }, testInfo);

    // The pattern: moving inside one cell redraws none of it, and a kept row stays kept when the pointer moves on.
    const pattern = page.getByRole('img', { name: /^Attention of layer 8, head 8:/ });
    await pattern.scrollIntoViewIfNeeded();
    const box = await pattern.boundingBox();
    if (box === null) throw new Error('the pattern has no box');
    const tokens = fixture.input_ids.length;
    // With labels, the row labels are 78 px wide and the column labels 66 px tall; without, the cells fill a square.
    const labeled = Math.round(box.width - box.height) === 12;
    const cell = (box.height - (labeled ? 66 : 0)) / tokens;
    const x = box.x + box.width - tokens * cell + cell / 2;
    const y = box.y + box.height - cell * 2.5;
    await page.evaluate(() => {
      const prototype = CanvasRenderingContext2D.prototype as unknown as { drawImage: (...values: unknown[]) => void };
      const draw = prototype.drawImage;
      const counter = window as unknown as { patternDraws: number };
      counter.patternDraws = 0;
      prototype.drawImage = function (this: CanvasRenderingContext2D, ...values: unknown[]) {
        if (this.canvas.getAttribute('aria-label')?.startsWith('Attention of layer') === true) counter.patternDraws++;
        draw.apply(this, values);
      };
    });
    const draws = () => page.evaluate(() => (window as unknown as { patternDraws: number }).patternDraws);
    await page.mouse.move(x, y);
    await expect(focusLine(page)).toContainText(`#${tokens - 3} (preview)`);
    await expect
      .poll(async () => {
        const before = await draws();
        await page.waitForTimeout(150);
        return (await draws()) - before;
      })
      .toBe(0);
    const settled = await draws();
    for (let step = 0; step < 20; step++) await page.mouse.move(x + (step % 3) * 0.5, y + (step % 2) * 0.5);
    expect(await draws(), 'moving inside one cell redraws none of the pattern').toBe(settled);
    await page.mouse.click(x, y);
    await expect(focusLine(page)).toContainText(`#${tokens - 3}, chosen`);
    await page.mouse.move(x + 1, y);
    await expect(focusLine(page), 'a kept row isn’t a preview when the pointer moves on').toContainText(`#${tokens - 3}, chosen`);
    await page.getByRole('button', { name: 'Back to the last prompt token' }).click();
    await page.mouse.move(2, 2);

    await page.getByRole('textbox', { name: 'Sentence to finish', exact: true }).fill('The Eiffel Tower is in the city of ');
    await expect(page.getByTestId('run-state-A')).toHaveAttribute('data-state', 'outdated');
    await expect(page.getByTestId('selection')).toHaveText('Layer 8, head 8');
    await showTab(page, 'Next word');
    await expect(page.getByTestId('next-tokens-A').locator('li')).toHaveCount(10);

    await showTab(page, 'Attention');
    await page.getByRole('combobox', { name: 'Model' }).selectOption({ label: 'Qwen3-0.6B-Base' });
    await expect(page.getByTestId('run-state-A')).toHaveAttribute('data-state', 'outdated');
    await expect(page.getByText('These results are from GPT-2 small. Run the prompt with Qwen3-0.6B-Base to see its attention heads.')).toBeVisible();
    await expect(page.getByTestId('selection'), 'Qwen’s heads aren’t drawn over GPT-2’s run').toHaveCount(0);
    expect(watched.problems).toEqual([]);
  } finally {
    await context.close();
  }
});

test('Attention tab on Qwen: 448 heads, shares against PyTorch, and how soon a head shows', async ({}, testInfo) => {
  const model: ModelKey = 'qwen3-base';
  const fixture = attentionFixture[model];
  const context = await openProfile(testInfo);
  const watched = watchContext(context);
  try {
    const page = await openReadyApp(context, 'WebGPU');
    await page.getByRole('combobox', { name: 'Model' }).selectOption({ label: 'Qwen3-0.6B-Base' });
    await waitUntilReady(page, 'WebGPU');
    await runExample(page);
    await showTab(page, 'Attention');
    await expect(page.getByRole('button', { name: /^Layer \d+, head \d+$/ })).toHaveCount(448);
    const buckets = await readingBuckets(page);
    expect(buckets).toHaveLength(fixture.input_ids.length);
    await expect(page.getByTestId('selection')).toHaveText('Layer 11, head 10');
    const differences = [await expectShares(page, fixture.final_rows[11]?.[10] ?? [], buckets)];

    const label = `Layer ${fixture.matrix.layer}, head ${fixture.matrix.head}`;
    await head(page, fixture.matrix.layer, fixture.matrix.head).scrollIntoViewIfNeeded();
    await page.mouse.move(2, 2);
    await expect(page.getByTestId('selection')).toHaveText('Layer 11, head 10');
    await expectShares(page, fixture.final_rows[11]?.[10] ?? [], buckets);
    const clickMilliseconds = await timeUntilSharesChange(page, () =>
      page.evaluate((name) => document.querySelector<HTMLButtonElement>(`button[aria-label="${name}"]`)?.click(), label),
    );
    differences.push(await expectShares(page, fixture.final_rows[fixture.matrix.layer]?.[fixture.matrix.head] ?? [], buckets));
    const previewMilliseconds = await timeUntilSharesChange(page, () => head(page, 3, 7).hover());
    await expect(page.getByTestId('selection')).toHaveText('Layer 3, head 7 (preview)');
    differences.push(await expectShares(page, fixture.final_rows[3]?.[7] ?? [], buckets));
    await page.mouse.move(2, 2);
    await expect(page.getByTestId('selection')).toHaveText(label);
    await record(
      'qwen3-base, WebGPU, attention tab',
      { largestShareDifferencePoints: Math.max(...differences), headClickMilliseconds: Math.round(clickMilliseconds), headPreviewMilliseconds: Math.round(previewMilliseconds) },
      testInfo,
    );
    expect(watched.problems).toEqual([]);
  } finally {
    await context.close();
  }
});

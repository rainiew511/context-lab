import { chromium, expect, test, type BrowserContext, type Page } from '@playwright/test';
import { DOWNLOAD_TIMEOUT, ORIGIN, chanceSlices, expectBothRuns, openInside, openProfile, showTab, waitUntilReady, watchContext } from './helpers';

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

/** A candidate's probability and rank in A and in B, as the chance bars name them: "19.4% #1". */
async function candidate(page: Page, word: string): Promise<[string, string]> {
  await expect(page.locator(`.chance-bar[data-which="b"] .chance-slice[aria-label^="${word} "]`)).toHaveCount(1);
  const named = async (which: 'a' | 'b') => {
    const slice = (await chanceSlices(page, which)).get(word);
    return slice === undefined ? '' : `${slice.value} #${slice.rank}`;
  };
  return [await named('a'), await named('b')];
}

test('DESIGN.md section 16, scenario 5: with an empty cache, the opening example shows its recording and downloads GPT-2 only after "Run it live"; later visits go live without the click, even when Hugging Face can\'t be reached', async ({}, testInfo) => {
  const context = await chromium.launchPersistentContext(`${testInfo.outputDir}/empty-profile`, { channel: 'chrome', headless: true, reducedMotion: 'reduce' });
  const watched = watchContext(context);
  try {
    const page = await openPage(context);
    await expectBothRuns(page, 'recorded');
    await expect(page.getByText(/not live|recorded on/)).toHaveCount(0);
    const runLive = page.getByRole('button', { name: 'Run it live in your browser (498 MB, once)' });
    await expect(runLive).toBeVisible();
    await expect(page.getByTestId('engine-status')).toHaveText('Not downloaded yet');
    await expect(page.getByRole('group', { name: 'Examples' }).getByRole('button', { name: 'Fake news' })).toHaveAttribute('aria-pressed', 'true');
    await expect(page.getByRole('textbox', { name: 'Sentence to finish', exact: true }).first()).toHaveValue("Next year, Radiant's language model will run on hardware made by");
    expect((await candidate(page, 'Apple'))[1]).toMatch(/^19\.4% #1$/);
    await page.waitForTimeout(2000);
    expect(watched.modelDownloads, 'nothing downloads before the click').toEqual([]);

    await runLive.click();
    await expect(page.getByTestId('engine-status')).toHaveText(/Downloading|Loading/);
    await expect(page.getByTestId('engine-status')).toHaveText('Ready · WebGPU', { timeout: DOWNLOAD_TIMEOUT });
    await expectBothRuns(page, 'current');
    expect((await candidate(page, 'Apple'))[1]).toMatch(/^19\.4% #1$/);

    // The later visit can't reach Hugging Face, so the model and its side files must come from Cache Storage.
    await context.route('https://huggingface.co/**', (route) => route.abort());
    const later = await openPage(context);
    await expect(later.getByTestId('engine-status')).toHaveText('Ready · WebGPU', { timeout: DOWNLOAD_TIMEOUT });
    await expectBothRuns(later, 'current');
    await expect(later.getByRole('button', { name: /^Run it live/ })).toHaveCount(0);
    expect(watched.modelDownloads, 'the later visit reads the model from the cache').toHaveLength(1);
    expect(watched.problems).toEqual([]);
  } finally {
    await context.close();
  }
});

test('DESIGN.md sections 3 and 8: the result sentence, captions and chance bars from the recording, pointing, following, the keyboard and reduced motion', async ({}, testInfo) => {
  const context = await chromium.launchPersistentContext(`${testInfo.outputDir}/offline-profile`, {
    channel: 'chrome',
    headless: true,
    reducedMotion: 'reduce',
    viewport: { width: 1440, height: 900 },
  });
  await context.route('https://huggingface.co/**', (route) => route.abort());
  try {
    const page = await openPage(context);
    const headline = page.getByTestId('headline');
    await expect(headline).toHaveText('The chance of Apple rises from 0.8% in A to 19.4% in B. A’s top guess is Nvidia, 16.5%.');
    await expect(page.getByTestId('caption-A')).toHaveText('· the real plan');
    await expect(page.getByTestId('caption-B')).toHaveText('· with the fake news');
    const calloutA = page.getByTestId('callout-a');
    const calloutB = page.getByTestId('callout-b');
    await expect(calloutA).toHaveText('Apple 0.8% · #13');
    await expect(calloutB).toHaveText('Apple 19.4% · #1');
    const listsBottom = await page.getByTestId('flow-next-B').evaluate((element) => element.getBoundingClientRect().bottom);
    expect(listsBottom, 'both next-word lists end on the first screen at 1440 × 900').toBeLessThanOrEqual(900);
    const answerBottom = await page.locator('.answer').nth(1).evaluate((element) => element.getBoundingClientRect().bottom);
    expect(answerBottom, "prompt B's answer box is on the first screen at 1440 × 900").toBeLessThanOrEqual(900);

    const slicesA = page.locator('.chance-bar[data-which="a"] .chance-slice');
    await slicesA.nth(1).hover();
    await expect(calloutA).toHaveText('Nvidia 16.5% · #1');
    await expect(calloutB).toHaveText('Nvidia 0.2% · #59');
    await page.mouse.move(2, 2);
    await expect(calloutA).toHaveText('Apple 0.8% · #13');

    await slicesA.first().focus();
    await page.keyboard.press('ArrowRight');
    await page.keyboard.press('ArrowRight');
    await expect(calloutA).toHaveText('Intel 11.6% · #2');
    await page.getByRole('group', { name: 'Follow a token' }).getByRole('button', { name: '·NVIDIA', exact: true }).click();
    await page.mouse.move(2, 2);
    await expect(calloutB).toHaveText('NVIDIA 0.1% · #86');
    await expect(page.getByRole('group', { name: 'Follow a token' }).getByRole('button', { name: '·NVIDIA', exact: true })).toHaveAttribute('aria-pressed', 'true');
    const tabStops = page.locator('.follow-chip[tabindex="0"]');
    await expect(tabStops, 'the followed chip is the chips’ one Tab stop').toHaveText(['·NVIDIA']);
    await tabStops.focus();
    await page.keyboard.press('ArrowLeft');
    await expect(tabStops).not.toBeFocused();
    await expect(page.locator('.follow-chip:focus'), 'the arrow keys move between the chips').toHaveCount(1);

    const places = () => page.locator('.prompt-panel').evaluateAll((panels) => panels.map((panel) => [Math.round(panel.getBoundingClientRect().x), Math.round(panel.getBoundingClientRect().width)]));
    const before = await places();
    for (const which of ['A', 'B', 'A vs B']) {
      await page.getByRole('group', { name: 'Which prompt to inspect' }).getByRole('button', { name: which, exact: true }).click();
      expect(await places(), `the prompts keep their place with ${which} chosen`).toEqual(before);
      await expect(calloutB).toHaveText('NVIDIA 0.1% · #86');
    }

    await page.getByRole('group', { name: 'Examples' }).getByRole('button', { name: 'Which rule?' }).click();
    await expect(headline).toHaveText('The chance of stars rises from 0.2% in A to 77.8% in B. A’s top guess is STAR, 35.0%.');
    const topSliceB = await page.locator('.chance-bar[data-which="b"] .chance-slice').first().evaluate((slice) => (slice as HTMLElement).style.width);
    expect(Number.parseFloat(topSliceB), 'with reduced motion, the bars are at their new values at once').toBeCloseTo(77.77, 1);
    expect(await page.evaluate(() => document.getAnimations().length)).toBe(0);

    await page.getByRole('textbox', { name: 'Sentence to finish', exact: true }).first().fill('sun ->');
    await expect(page.getByTestId('caption-A')).toHaveCount(0);
    await expect(page.getByRole('group', { name: 'Examples' }).getByRole('button', { name: 'Which rule?' })).toHaveAttribute('aria-pressed', 'false');
  } finally {
    await context.close();
  }
});

test('DESIGN.md section 3: one hover card for tokens, candidates and heads, opened by a tap, keyboard focus or the pointer', async ({}, testInfo) => {
  const context = await chromium.launchPersistentContext(`${testInfo.outputDir}/offline-profile`, {
    channel: 'chrome',
    headless: true,
    reducedMotion: 'reduce',
    hasTouch: true,
    viewport: { width: 1440, height: 900 },
  });
  await context.route('https://huggingface.co/**', (route) => route.abort());
  try {
    const page = await openPage(context);
    const card = page.getByTestId('hover-card');
    const facts = page.getByTestId('hover-card-facts');
    await expectBothRuns(page, 'recorded');

    await page.getByTestId('headline').locator('.said-word', { hasText: 'Apple' }).hover();
    await expect(facts).toHaveText('A 0.8% · #13 · B 19.4% · #1 · +18.7 points');
    await page.mouse.move(2, 2);
    await expect(card).toHaveCount(0);

    await page.getByRole('group', { name: 'Which prompt to inspect' }).getByRole('button', { name: 'B', exact: true }).click();
    await showTab(page, 'Tokens');
    const macBook = page.getByTestId('tokens-B').locator('li').nth(19);
    await macBook.tap();
    await expect(facts).toHaveText('ID 28084 · position 19 · characters 90 to 98 · card 1');
    await expect(macBook).toHaveAttribute('aria-describedby', 'hover-card');
    await page.getByRole('heading', { name: 'Context Lab' }).tap();
    await expect(card).toHaveCount(0);

    await page.getByTestId('tokens-B').locator('li').first().focus();
    await expect(facts).toHaveText('ID 50256 · position 0 · start token');
    for (let step = 0; step < 19; step++) await page.keyboard.press('ArrowRight');
    await expect(macBook).toBeFocused();
    await expect(facts).toHaveText('ID 28084 · position 19 · characters 90 to 98 · card 1');
    await page.keyboard.press('Escape');
    await expect(card).toHaveCount(0);

    await showTab(page, 'Attention');
    await page.getByRole('button', { name: 'Layer 8, head 5', exact: true }).hover();
    await expect(card.locator('.hover-card-title')).toHaveText('Layer 8, head 5 of GPT-2 small');
    await expect(facts).toHaveText('One of 144 heads: 12 layers of 12');
  } finally {
    await context.close();
  }
});

test('DESIGN.md section 3: the results tabs show A and B side by side in A vs B, else the inspected prompt, and keep the tab when switching', async ({}, testInfo) => {
  const context = await chromium.launchPersistentContext(`${testInfo.outputDir}/offline-profile`, {
    channel: 'chrome',
    headless: true,
    reducedMotion: 'reduce',
    viewport: { width: 1440, height: 900 },
  });
  await context.route('https://huggingface.co/**', (route) => route.abort());
  try {
    const page = await openPage(context);
    const choose = (which: 'A' | 'B' | 'A vs B') => page.getByRole('group', { name: 'Which prompt to inspect' }).getByRole('button', { name: which, exact: true }).click();
    await expectBothRuns(page, 'recorded');
    await expect(page.getByRole('tablist', { name: 'What to inspect' }), 'the results stay hidden until Look inside').toHaveCount(0);
    await openInside(page);
    await expect(page.getByRole('tab', { name: 'Attention', exact: true }), 'the results open on Attention').toHaveAttribute('aria-selected', 'true');
    const lanes = { 'A vs B': ['A', 'B'], A: ['A'], B: ['B'] } as const;
    for (const which of ['A vs B', 'A', 'B'] as const) {
      await choose(which);
      for (const [tab, testId] of [
        ['Tokens', 'tokens'],
        ['Next word', 'next-tokens'],
      ] as const) {
        await showTab(page, tab);
        for (const key of ['A', 'B'] as const) {
          await expect(page.getByTestId(`${testId}-${key}`), `${tab}, ${key}, with ${which} chosen`).toHaveCount((lanes[which] as readonly string[]).includes(key) ? 1 : 0);
        }
      }
      await showTab(page, 'Attention');
      if (which === 'A vs B') {
        for (const key of ['A', 'B'] as const) await expect(page.getByRole('region', { name: `Prompt ${key}'s text` })).toBeVisible();
      } else {
        await expect(page.getByTestId('card-shares')).toBeVisible();
      }
    }

    await showTab(page, 'Next word');
    for (const which of ['A', 'A vs B', 'B'] as const) {
      await choose(which);
      await expect(page.getByRole('tab', { name: 'Next word', exact: true }), `kept with ${which} chosen`).toHaveAttribute('aria-selected', 'true');
    }
    await showTab(page, 'Tokens');
    await expect(page.locator('.lane')).toContainText('37 tokens: 1 start token, 21 in card 1, 2 in blank lines and spacing, 13 in the sentence.');

    // One plain sentence defines each tab's words; entropy reads as a fair pick (DESIGN.md section 3, goal 8).
    await expect(page.locator('.definition')).toContainText('Tokens are the pieces the model reads');
    await choose('A vs B');
    await showTab(page, 'Next word');
    await expect(page.locator('.definition')).toContainText('Entropy says how unsure it is');
    await expect(page.locator('.lane').first()).toContainText('entropy 7.85 bits, as unsure as a fair pick among about 230 tokens');
    await expect(page.locator('.lane').nth(1)).toContainText('entropy 7.28 bits, as unsure as a fair pick among about 156 tokens');
    await showTab(page, 'Attention');
    await expect(page.locator('.definition')).toContainText('GPT-2 small has 12 layers, each with 12 attention heads');
  } finally {
    await context.close();
  }
});

test('DESIGN.md section 6: in A vs B, only the prompt that changed dims its attention reading', async ({}, testInfo) => {
  const context = await chromium.launchPersistentContext(`${testInfo.outputDir}/offline-profile`, { channel: 'chrome', headless: true, reducedMotion: 'reduce' });
  await context.route('https://huggingface.co/**', (route) => route.abort());
  try {
    const page = await openPage(context);
    await expectBothRuns(page, 'recorded');
    await showTab(page, 'Attention');
    const reading = (key: 'A' | 'B') => page.getByRole('region', { name: `Prompt ${key}'s text` });
    await expect(reading('B')).not.toHaveAttribute('data-outdated', '');
    await page.getByRole('region', { name: 'Prompt B', exact: true }).getByRole('textbox', { name: 'Sentence to finish', exact: true }).fill("Next year, Radiant's model will run on");
    await expect(reading('B')).toHaveAttribute('data-outdated', '');
    await expect(reading('A')).not.toHaveAttribute('data-outdated', '');
  } finally {
    await context.close();
  }
});

test("DESIGN.md section 6: after another token is chosen, a recording shows no numbers from the last token's attention", async ({}, testInfo) => {
  const context = await chromium.launchPersistentContext(`${testInfo.outputDir}/offline-profile`, { channel: 'chrome', headless: true, reducedMotion: 'reduce' });
  await context.route('https://huggingface.co/**', (route) => route.abort());
  try {
    const page = await openPage(context);
    await expectBothRuns(page, 'recorded');
    await showTab(page, 'Attention');
    const readingA = page.getByRole('region', { name: "Prompt A's text" });
    const readingB = page.getByRole('region', { name: "Prompt B's text" });
    await expect(readingB.locator('.reading-share')).not.toHaveCount(0);

    await readingB.locator('.reading-token[data-position="5"]').click();
    await expect(readingB).toContainText('The recording keeps the last prompt token only');
    await expect(readingB.locator('.reading-share')).toHaveCount(0);
    await expect(readingA, "A's reading keeps its numbers and shows no note").not.toContainText('The recording keeps');
    await expect(readingA.locator('.reading-share')).not.toHaveCount(0);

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
    await waitUntilReady(page, 'CPU');
    await expectBothRuns(page, 'current');

    await page.getByRole('combobox', { name: 'Model' }).selectOption({ label: 'Qwen3-0.6B-Base' });
    await expectBothRuns(page, 'recorded');
    expect((await candidate(page, 'Apple'))[1]).toMatch(/^28\.4% #1$/);
    await expect(page.getByText('can’t run in this browser, so this example shows a recording').first()).toBeVisible();
    await expect(page.getByRole('textbox', { name: 'Sentence to finish', exact: true }).first()).toHaveAttribute('readonly', '');

    await page.getByRole('group', { name: 'Examples' }).getByRole('button', { name: 'Which rule?' }).click();
    await expect(page.getByRole('textbox', { name: 'Sentence to finish', exact: true }).nth(1)).toHaveValue('star ->');
    await expectBothRuns(page, 'recorded');
    await expect(page.getByTestId('headline')).toHaveText('The chance of stars rises from <0.1% in A to 98.1% in B. A’s top guess is STAR, 96.9%.');
    expect(watched.problems).toEqual([]);
  } finally {
    await context.close();
  }
});

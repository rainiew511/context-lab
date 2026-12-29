import { chromium, expect, test, type Page } from '@playwright/test';
import { CACHE_NAME } from '../src/engine/modelFiles';
import { MODELS, fileUrl } from '../src/engine/models';
import { DOWNLOAD_TIMEOUT, ORIGIN, expectBothRuns, openProfile, showTab, watchContext } from './helpers';

/** The page as a visitor opens it, on the opening example, with the help chat's page description exposed. */
const PAGE_URL = `${ORIGIN}/context-lab/?test-hooks`;

const bitsButton = (page: Page, bits: number) => page.getByTestId('bits-switch').getByRole('button', { name: String(bits), exact: true });
const layerNumber = (page: Page, layer: number) => page.getByRole('button', { name: new RegExp(`^Layer ${layer}: switch the whole layer`) });
const switchedOffLabel = (page: Page) => page.locator('.model-off');
const described = (page: Page) => page.evaluate(() => window.contextLabPage?.describe() ?? '');

/** Clicks a bit width and waits until that version is loaded and both prompts ran with it. */
async function chooseBits(page: Page, bits: number): Promise<void> {
  await bitsButton(page, bits).click();
  await expect(bitsButton(page, bits)).toHaveAttribute('aria-pressed', 'true');
  await expect(page.getByRole('button', { name: 'Run', exact: true, disabled: false }).first()).toBeVisible({ timeout: DOWNLOAD_TIMEOUT });
  await expect(page.getByTestId('engine-status')).toHaveText('Ready · WebGPU');
  await expectBothRuns(page, 'current');
}

test('DESIGN.md section 14: the bits switch loads a version once, runs both prompts again in its bits, and keeps the switches, the head and the followed word', async ({}, testInfo) => {
  const context = await openProfile(testInfo);
  const watched = watchContext(context);
  const fourBitFile = fileUrl(MODELS['gpt2-4bit'], MODELS['gpt2-4bit'].modelFile);
  const fourBitRequests: string[] = [];
  context.on('request', (request) => {
    if (request.url() === fourBitFile) fourBitRequests.push(request.url());
  });
  try {
    const page = await context.newPage();
    await page.goto(PAGE_URL);
    await expect(page.getByTestId('engine-status')).toHaveText('Ready · WebGPU', { timeout: DOWNLOAD_TIMEOUT });
    // This test's first click must download the 4-bit file, even when another test left it in the shared profile.
    await page.evaluate(async ({ cacheName, url }) => (await caches.open(cacheName)).delete(url), { cacheName: CACHE_NAME, url: fourBitFile });
    await expectBothRuns(page, 'current');
    const headline = page.getByTestId('headline');
    await expect(headline).toHaveText(/^The chance of Apple rises from 0\.8% in A to 19\.4% in B\./);
    await expect(bitsButton(page, 32)).toHaveAttribute('aria-pressed', 'true');

    // Follow Apple, switch off layer 11 and step to another head.
    const appleInB = page.getByTestId('flow-next-B').getByRole('button', { name: /^Apple, / });
    await appleInB.click();
    await expect(appleInB).toHaveAttribute('aria-pressed', 'true');
    await showTab(page, 'Attention');
    await layerNumber(page, 11).click();
    await expectBothRuns(page, 'current');
    await expect(headline).toHaveText(/^With layer 11 off: /);
    await page.getByRole('button', { name: 'Next head' }).click();
    await expect(page.getByTestId('selection')).toHaveText('Layer 10, head 8');
    const chart = page.getByTestId('lens-chart');
    await expect(chart).toContainText('Chance of Apple if the model stopped after each layer');

    // 4 bits: downloaded once, run in place of the original, with the switches, the head and the followed word kept.
    await chooseBits(page, 4);
    expect(fourBitRequests, 'the first click downloads the 4-bit file').toHaveLength(1);
    await expect(headline).toHaveText(/^In 4 bits, with layer 11 off: /);
    await expect(switchedOffLabel(page)).toHaveText('Layer 11 off');
    await expect(page.getByTestId('selection')).toHaveText('Layer 10, head 8');
    await expect(chart).toContainText('Chance of Apple if the model stopped after each layer');
    await expect.poll(() => described(page)).toContain('Bits per weight: 4, ');
    const fourBits = await headline.textContent();

    // Back to 32 bits: the original's numbers again, from the cache.
    await chooseBits(page, 32);
    await expect(headline).toHaveText(/^With layer 11 off: /);
    await expect(page.getByTestId('flow-next-B').getByRole('button', { name: /^Apple, / })).toHaveAccessibleName('Apple, 90.2%, 19.4% with everything on, rank 1 in prompt B');

    // 4 bits again: the same numbers, and no second download.
    await chooseBits(page, 4);
    await expect(headline).toHaveText(fourBits ?? '');
    expect(fourBitRequests, 'the 4-bit file stays in the browser').toHaveLength(1);

    // With everything back on, the sentence names only the bits; at phone width nothing scrolls sideways.
    await page.locator('.flow-model').getByRole('button', { name: 'Turn everything back on' }).click();
    await expectBothRuns(page, 'current');
    await expect(headline).toHaveText(/^In 4 bits: /);
    await page.setViewportSize({ width: 390, height: 844 });
    await expect(page.getByTestId('bits-switch')).toBeVisible();
    await expect
      .poll(() =>
        page.evaluate(() => {
          const overflow = document.documentElement.scrollWidth - document.documentElement.clientWidth;
          if (overflow === 0) return 'fits';
          const widest = [...document.querySelectorAll<HTMLElement>('body *')].reduce((found, element) => (element.getBoundingClientRect().right > found.getBoundingClientRect().right ? element : found));
          return `${overflow} px too wide; the widest element is ${widest.tagName.toLowerCase()}.${widest.className}`;
        }),
      )
      .toBe('fits');
    expect(watched.problems).toEqual([]);
  } finally {
    await context.close();
  }
});

test("DESIGN.md section 14: while the page shows a recording that waits for the visitor's click, the bits switch is dimmed", async ({}, testInfo) => {
  const context = await chromium.launchPersistentContext(`${testInfo.outputDir}/offline-profile`, {
    channel: 'chrome',
    headless: true,
    reducedMotion: 'reduce',
    viewport: { width: 1440, height: 900 },
  });
  await context.route('https://huggingface.co/**', (route) => route.abort());
  try {
    const page = await context.newPage();
    await page.goto(`${ORIGIN}/context-lab/`);
    await expectBothRuns(page, 'recorded');
    await expect(page.getByTestId('bits-switch')).toHaveAttribute('data-disabled', '');
    await expect(bitsButton(page, 32)).toHaveAttribute('aria-pressed', 'true');
    await expect(bitsButton(page, 4)).toBeDisabled();
    await expect(page.getByTestId('headline')).toHaveText(/^The chance of Apple rises from 0\.8% in A to 19\.4% in B\./);
  } finally {
    await context.close();
  }
});

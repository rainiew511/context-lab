import { chromium, expect, test, type Page } from '@playwright/test';
import { DOWNLOAD_TIMEOUT, ORIGIN, expectBothRuns, openProfile, showTab, watchContext } from './helpers';

/** The page as a visitor opens it, on the opening example, with the help chat's page description exposed. */
const PAGE_URL = `${ORIGIN}/context-lab/?test-hooks`;

const headPicture = (page: Page, layer: number, head: number) => page.getByRole('button', { name: new RegExp(`^Layer ${layer}, head ${head}(, switched off)?$`) });
const layerNumber = (page: Page, layer: number) => page.getByRole('button', { name: new RegExp(`^Layer ${layer}: switch the whole layer`) });
const switchedOffLabel = (page: Page) => page.locator('.model-off');
const firstSentence = /^The chance of Apple rises from 0\.8% in A to 19\.4% in B\./;
/** Where a head's picture sits on the screen, in CSS pixels from the top of the window. */
const screenTop = (page: Page, layer: number, head: number) => headPicture(page, layer, head).evaluate((element) => element.getBoundingClientRect().top);

test('DESIGN.md section 14: clicks on the head pictures and layer numbers switch parts off and on, and the page shows what changed', async ({}, testInfo) => {
  const context = await openProfile(testInfo);
  const watched = watchContext(context);
  try {
    const page = await context.newPage();
    await page.goto(PAGE_URL);
    await expect(page.getByTestId('engine-status')).toHaveText('Ready · WebGPU', { timeout: DOWNLOAD_TIMEOUT });
    await expectBothRuns(page, 'current');
    await showTab(page, 'Attention');
    const headline = page.getByTestId('headline');
    await expect(headline).toHaveText(firstSentence);
    await expect(page.getByTestId('switch-effects')).toContainText('Everything on.');
    await expect(page.getByText('Point at a head to preview it in both prompts; click it to switch it off or on.')).toBeVisible();
    await headPicture(page, 3, 7).scrollIntoViewIfNeeded();
    const pictureTop = await screenTop(page, 3, 7);

    // A click on a head's picture switches it off, keeps it shown, and runs both prompts again; the pictures stay put.
    await headPicture(page, 0, 0).click();
    await expect(page.getByTestId('selection')).toHaveText('Layer 0, head 0');
    await expect(headPicture(page, 0, 0)).toHaveAccessibleName('Layer 0, head 0, switched off');
    await expectBothRuns(page, 'current');
    await expect(switchedOffLabel(page)).toHaveText('Layer 0, head 0 off');
    await expect(headline).toHaveText(/^With layer 0, head 0 off: /);
    await expect(page.getByTestId('change-line-B')).toContainText('Intel 14.6% → 36.7%');
    await expect(page.getByTestId('change-line-B')).toContainText('Apple 19.4% → 0.4%');
    // Results above the window can change the page's height; scroll anchoring keeps the pictures in place, to within rounding.
    expect(Math.abs((await screenTop(page, 3, 7)) - pictureTop), 'the pictures don’t move under the pointer').toBeLessThan(1);
    const described = await page.evaluate(() => window.contextLabPage?.describe() ?? '');
    expect(described).toContain('Switched off: layer 0, head 0. Both prompts run with these parts off.');
    expect(described).toContain('- With everything on, the top guess was Apple, 19.4%, and 0.4% now.');

    // A second click switches it back on, and the first numbers come back.
    await headPicture(page, 0, 0).click();
    await expectBothRuns(page, 'current');
    await expect(switchedOffLabel(page)).toHaveCount(0);
    await expect(headline).toHaveText(firstSentence);

    // A layer's number switches the whole layer, and each next word shows its chance with everything on.
    await layerNumber(page, 11).click();
    await expectBothRuns(page, 'current');
    await expect(switchedOffLabel(page)).toHaveText('Layer 11 off');
    await expect(page.getByRole('button', { name: /^Layer 11, head \d+, switched off$/ })).toHaveCount(12);
    await expect(page.getByTestId('flow-next-B').getByRole('button', { name: /^Apple, / })).toHaveAccessibleName('Apple, 90.2%, 19.4% with everything on, rank 1 in prompt B');
    // A click on any head of the switched-off layer switches the whole layer back on.
    await headPicture(page, 11, 3).click();
    await expectBothRuns(page, 'current');
    await expect(page.getByRole('button', { name: /, switched off$/ })).toHaveCount(0);

    // "Turn everything back on" under the model.
    await layerNumber(page, 11).click();
    await headPicture(page, 0, 0).click();
    await expect(switchedOffLabel(page)).toHaveText('1 head and 1 layer off');
    await page.locator('.flow-model').getByRole('button', { name: 'Turn everything back on' }).click();
    await expectBothRuns(page, 'current');
    await expect(switchedOffLabel(page)).toHaveCount(0);
    await expect(page.getByTestId('switch-effects')).toContainText('Everything on.');
    await expect(headline).toHaveText(firstSentence);

    // From the keyboard, left of a row's first head is its layer's number.
    await headPicture(page, 5, 0).focus();
    await page.keyboard.press('ArrowLeft');
    await expect(layerNumber(page, 5)).toBeFocused();
    await page.keyboard.press('Enter');
    await expect(switchedOffLabel(page)).toHaveText('Layer 5 off');
    await expectBothRuns(page, 'current');

    // At phone width, nothing scrolls sideways with parts off.
    await page.setViewportSize({ width: 390, height: 844 });
    await expect(page.getByTestId('switch-effects')).toBeVisible();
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

test('DESIGN.md section 14: while the page shows a recording, clicks on the head pictures only keep a head', async ({}, testInfo) => {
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
    await showTab(page, 'Attention');
    await expect(page.getByRole('button', { name: /^Layer \d+: switch the whole layer/ })).toHaveCount(0);
    await expect(page.getByTestId('switch-effects')).toHaveCount(0);
    await expect(page.getByText('Point at a head to preview it in both prompts; click to keep it.')).toBeVisible();
    await headPicture(page, 8, 5).click();
    await expect(page.getByTestId('selection')).toHaveText('Layer 8, head 5');
    await expect(switchedOffLabel(page)).toHaveCount(0);
    await expectBothRuns(page, 'recorded');
  } finally {
    await context.close();
  }
});

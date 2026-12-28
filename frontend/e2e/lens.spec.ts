import { expect, test, type Page } from '@playwright/test';
import { DOWNLOAD_TIMEOUT, ORIGIN, expectBothRuns, openProfile, showTab, watchContext } from './helpers';

/** The page as a visitor opens it, on the opening example, with the help chat's page description exposed. */
const PAGE_URL = `${ORIGIN}/context-lab/?test-hooks`;

/** A prompt's top guess beside a layer's row of head pictures. */
const guess = (page: Page, layer: number, key: 'A' | 'B') => page.getByTestId(`lens-layer-${layer}`).locator(`[data-slot="${key}"]`);
const headPicture = (page: Page, layer: number, head: number) => page.getByRole('button', { name: new RegExp(`^Layer ${layer}, head ${head}(, switched off)?$`) });
const layerNumber = (page: Page, layer: number) => page.getByRole('button', { name: new RegExp(`^Layer ${layer}: switch the whole layer`) });
/** Where a head's picture sits on the screen, in CSS pixels from the top of the window. */
const screenTop = (page: Page, layer: number, head: number) => headPicture(page, layer, head).evaluate((element) => element.getBoundingClientRect().top);
const described = (page: Page) => page.evaluate(() => window.contextLabPage?.describe() ?? '');

test("DESIGN.md section 14: the logit lens shows each layer's top guess beside the head pictures, and follows the switches and the focus token", async ({}, testInfo) => {
  const context = await openProfile(testInfo);
  const watched = watchContext(context);
  try {
    const page = await context.newPage();
    await page.goto(PAGE_URL);
    await expect(page.getByTestId('engine-status')).toHaveText('Ready · WebGPU', { timeout: DOWNLOAD_TIMEOUT });
    await expectBothRuns(page, 'current');
    await showTab(page, 'Attention');

    // The chart above the pictures follows the result sentence's word; the column beside them has each layer's top guess.
    const chart = page.getByTestId('lens-chart');
    await expect(chart).toContainText('Chance of Apple if the model stopped after each layer, at the focus token');
    await expect(chart.locator('circle')).toHaveCount(2 * 13);
    await expect(guess(page, 9, 'B')).toHaveText(/^Microsoft\s*29\.8%$/);
    await expect(guess(page, 10, 'A')).toHaveText(/^Nvidia\s*34\.4%$/);
    await expect(guess(page, 10, 'B')).toHaveText(/^Apple\s*90\.2%$/);
    await expect(guess(page, 11, 'B')).toHaveText(/^Apple\s*19\.4%$/);
    await expect(page.locator('.lens-guess[data-changed]')).toHaveCount(0);

    // With layer 11 off, the rows before it stay, its row repeats layer 10's guess and is outlined, and the chart adds
    // the run with everything on as dashed lines. The pictures don't move under the pointer.
    await headPicture(page, 3, 7).scrollIntoViewIfNeeded();
    const pictureTop = await screenTop(page, 3, 7);
    await layerNumber(page, 11).click();
    await expectBothRuns(page, 'current');
    await expect(guess(page, 11, 'B')).toHaveText(/^Apple\s*90\.2%$/);
    await expect(guess(page, 11, 'B')).toHaveAttribute('data-changed', '');
    await expect(guess(page, 10, 'B')).not.toHaveAttribute('data-changed');
    await expect(chart.locator('.lens-before')).toHaveCount(2);
    expect(Math.abs((await screenTop(page, 3, 7)) - pictureTop), 'the pictures don’t move under the pointer').toBeLessThan(1);
    await expect.poll(() => described(page)).toContain('after layer 11 " Apple" 90.2% (with everything on: " Apple" 19.4%)');

    // Everything back on: the first guesses, without outlines or dashed lines.
    await page.locator('.flow-model').getByRole('button', { name: 'Turn everything back on' }).click();
    await expectBothRuns(page, 'current');
    await expect(guess(page, 11, 'B')).toHaveText(/^Apple\s*19\.4%$/);
    await expect(page.locator('.lens-guess[data-changed]')).toHaveCount(0);
    await expect(chart.locator('.lens-before')).toHaveCount(0);

    // Another focus token in A: the lens is read there, and B's stays at its last prompt token.
    await page.locator('.reading-token[data-position="12"]').first().click();
    await expect.poll(() => described(page)).toContain('Prompt A\'s logit lens at " Nvidia", the top guess if the model stopped there');
    await expect(guess(page, 11, 'A')).not.toHaveText(/^Nvidia\s*16\.5%$/);
    await expect(guess(page, 11, 'B')).toHaveText(/^Apple\s*19\.4%$/);

    // At phone width, the guesses are listed below the pictures, and nothing scrolls sideways.
    await page.setViewportSize({ width: 390, height: 844 });
    await expect(page.getByTestId('lens-list')).toBeVisible();
    await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth)).toBe(0);
    expect(watched.problems).toEqual([]);
  } finally {
    await context.close();
  }
});

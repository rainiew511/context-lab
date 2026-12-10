import { expect, test, type Locator, type Page } from '@playwright/test';
import { expectBothRuns, openProfile, openReadyApp, showTab, watchContext } from './helpers';

const promptPanel = (page: Page, key: 'A' | 'B') => page.getByRole('region', { name: `Prompt ${key}`, exact: true });
const badges = (panel: Locator) => panel.locator('.match-badge');
const cardTexts = (panel: Locator) => panel.getByRole('textbox', { name: /^Card \d+$/ });

test('Try without this card: B becomes A without the card and both run, so the result shows what the card did (DESIGN.md section 8)', async ({}, testInfo) => {
  const context = await openProfile(testInfo);
  const watched = watchContext(context);
  try {
    const page = await openReadyApp(context, 'WebGPU');
    const a = promptPanel(page, 'A');
    await a.getByRole('button', { name: 'Text', exact: true }).click();
    await a
      .getByRole('textbox', { name: 'Context', exact: true })
      .fill("The red door's password is: violin pancake galaxy turtle.\n\nThe blue door's password is: anchor meadow pickle rocket.");
    await a.getByRole('textbox', { name: 'Sentence to finish', exact: true }).fill('To open the blue door, say: anchor meadow');
    await a.getByRole('button', { name: 'Cards', exact: true }).click();
    await a.getByRole('button', { name: 'Try without card 2' }).click();

    const b = promptPanel(page, 'B');
    await expect(cardTexts(b)).toHaveCount(1);
    await expect(cardTexts(b).first()).toHaveValue("The red door's password is: violin pancake galaxy turtle.");
    await expect(b.getByRole('textbox', { name: 'Sentence to finish', exact: true })).toHaveValue('To open the blue door, say: anchor meadow');
    await expect(badges(a)).toHaveText(['matched', 'only in A']);
    await expectBothRuns(page, 'current');
    // With the blue door's card, A goes on with the password; without it, B can't.
    await expect(page.getByTestId('headline')).toContainText('A’s top guess is pick');
    await expect(page.locator('.answer').nth(1)).not.toHaveText(/^pick/);
    expect(watched.problems).toEqual([]);
  } finally {
    await context.close();
  }
});

test('Prompt B: duplicate A, move, edit and copy cards with their match labels, run both, inspect B, remove B', async ({}, testInfo) => {
  const context = await openProfile(testInfo);
  const watched = watchContext(context);
  try {
    const page = await openReadyApp(context, 'WebGPU');
    const a = promptPanel(page, 'A');
    await a.getByRole('button', { name: 'Text', exact: true }).click();
    await a.getByRole('textbox', { name: 'Context', exact: true }).fill('Paris is the capital of France.\n\nThe Eiffel Tower is in Rome.\n\nIt opened in 1889.');
    await a.getByRole('textbox', { name: 'Sentence to finish', exact: true }).fill('The Eiffel Tower is in the city of');
    await a.getByRole('button', { name: 'Cards', exact: true }).click();
    await expect(badges(a)).toHaveCount(0);

    await page.getByRole('button', { name: 'Duplicate as B' }).press('Enter');
    const b = promptPanel(page, 'B');
    await expect(page.locator('#prompt-B'), 'focus moves to the new prompt B').toBeFocused();
    await expect(cardTexts(b)).toHaveCount(3);
    await expect(b.getByRole('textbox', { name: 'Sentence to finish', exact: true })).toHaveValue('The Eiffel Tower is in the city of');
    await expect(badges(a)).toHaveText(['matched', 'matched', 'matched']);
    await expect(badges(b)).toHaveText(['matched', 'matched', 'matched']);

    await b.getByRole('textbox', { name: 'Card 3', exact: true }).click();
    await page.keyboard.press('Alt+ArrowUp');
    await expect(cardTexts(b).nth(1)).toHaveValue('It opened in 1889.');
    await page.keyboard.press('Alt+ArrowUp');
    await expect(cardTexts(b).first()).toHaveValue('It opened in 1889.');
    await expect(badges(b)).toHaveText(['matched', 'matched', 'matched']);

    await cardTexts(b).first().fill('It opened in 1890.');
    await expect(badges(a)).toHaveText(['matched', 'matched', 'edited']);
    await expect(badges(b)).toHaveText(['edited', 'matched', 'matched']);

    await a.getByRole('button', { name: 'Copy card 2 to B' }).click();
    await expect(badges(a)).toHaveText(['matched', 'ambiguous', 'edited']);
    await expect(badges(b)).toHaveText(['edited', 'matched', 'ambiguous', 'ambiguous']);
    await b.getByRole('button', { name: 'Delete card 4' }).click();
    await expect(badges(a)).toHaveText(['matched', 'matched', 'edited']);

    await page.getByRole('button', { name: 'Run both' }).click();
    await expect(page.getByTestId('run-state-A')).toHaveAttribute('data-state', 'current');
    await expect(page.getByTestId('run-state-B')).toHaveAttribute('data-state', 'current');
    await expect(page.getByRole('group', { name: 'Which prompt to inspect' }).getByRole('button', { name: 'A', exact: true })).toHaveAttribute('aria-pressed', 'true');
    await page.getByRole('group', { name: 'Which prompt to inspect' }).getByRole('button', { name: 'B', exact: true }).click();
    await expect(page.getByRole('group', { name: 'Which prompt to inspect' }).getByRole('button', { name: 'B', exact: true })).toHaveAttribute('aria-pressed', 'true');
    await showTab(page, 'Tokens');
    await expect(page.getByTestId('tokens-B')).toContainText('It·opened·in·1890.');
    await showTab(page, 'Next word');
    await expect(page.getByTestId('next-tokens-B').locator('.bar-fill').first()).toHaveCSS('background-color', 'rgb(192, 138, 30)');

    await b.getByRole('button', { name: 'Remove B' }).press('Enter');
    await expect(b).toHaveCount(0);
    await expect(page.getByRole('button', { name: 'Duplicate as B' }), 'focus moves to the button that takes Remove B’s place').toBeFocused();
    await expect(badges(a)).toHaveCount(0);
    await expect(page.getByRole('group', { name: 'Which prompt to inspect' })).toHaveCount(0);
    expect(watched.problems).toEqual([]);
  } finally {
    await context.close();
  }
});

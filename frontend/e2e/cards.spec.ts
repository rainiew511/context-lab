import { chromium, expect, test, type Locator, type Page } from '@playwright/test';
import { ORIGIN, watchContext } from './helpers';

const PAGE_URL = `${ORIGIN}/context-lab/?blank&manual`;
const DOWNLOAD_TIMEOUT = 5 * 60_000;
const PARAGRAPHS = ['Paris is the capital of France.', 'The Eiffel Tower is in Rome.', 'It opened in 1889.'];
const QUESTION = 'The Eiffel Tower is in the city of';

/** Pastes text into an element as a browser does: a paste event carrying the text as clipboard data. */
async function paste(target: Locator, text: string): Promise<void> {
  await target.evaluate((element, pasted) => {
    const data = new DataTransfer();
    data.setData('text/plain', pasted);
    element.dispatchEvent(new ClipboardEvent('paste', { clipboardData: data, bubbles: true, cancelable: true }));
  }, text);
}

/**
 * Lets the page run its pending timers. dnd-kit starts listening for arrow keys in a zero-delay timer after a card
 * is picked up, and Chrome can handle the next key before that timer runs when keys come as fast as a test sends them.
 */
async function afterPendingTimers(page: Page): Promise<void> {
  await page.evaluate(() => new Promise((resolve) => setTimeout(resolve, 0)));
}

/** The exact prompt as the preview shows it: each blank-line joiner drawn as ⏎ line breaks. */
function shownPrompt(parts: readonly string[], joiner = '⏎\n⏎\n'): string {
  return parts.join(joiner);
}

async function openReadyPage(page: Page): Promise<void> {
  page.on('console', (message) => {
    if (message.type() === 'error' && !message.text().includes('VerifyEachNodeIsAssignedToAnEp')) {
      console.log(`  browser console error: ${message.text()} (${message.location().url})`);
    }
  });
  await page.goto(PAGE_URL);
  await expect(page.getByTestId('engine-status')).toHaveText('Ready · WebGPU', { timeout: DOWNLOAD_TIMEOUT });
}

test('Cards (DESIGN.md section 16, scenario 1): paste three paragraphs, move the third to the top, run, edit, outdated, run', async ({}, testInfo) => {
  const context = await chromium.launchPersistentContext(`${testInfo.project.outputDir}/profile`, { channel: 'chrome', headless: true, reducedMotion: 'reduce' });
  const watched = watchContext(context);
  try {
    const page = await context.newPage();
    await openReadyPage(page);

    await paste(page.getByRole('textbox', { name: 'New card' }), PARAGRAPHS.join('\n\n'));
    const cards = page.getByRole('textbox', { name: /^Card \d+$/ });
    await expect(cards).toHaveCount(3);
    for (const [index, paragraph] of PARAGRAPHS.entries()) await expect(cards.nth(index)).toHaveValue(paragraph);
    await expect(page.getByRole('combobox', { name: /^Joiner between/ })).toHaveCount(2);

    await page.getByRole('textbox', { name: 'Question', exact: true }).fill(QUESTION);
    await page.getByText(/^Exact prompt/).click();
    const exactPrompt = page.getByTestId('exact-prompt');
    await expect(exactPrompt).toHaveText(shownPrompt([...PARAGRAPHS, QUESTION]));

    // Keyboard dragging: each key waits for the announcement a screen reader would hear before the next.
    const announcement = page.locator('[id^="DndLiveRegion"]');
    await page.getByRole('button', { name: 'Move card 3' }).focus();
    for (const [key, heard] of [
      ['Space', 'Card 3 is over position 3.'],
      ['ArrowUp', 'Card 3 is over position 2.'],
      ['ArrowUp', 'Card 3 is over position 1.'],
      ['Space', 'Card 3 moved to position 1.'],
    ] as const) {
      await page.keyboard.press(key);
      await expect(announcement).toHaveText(heard);
      await afterPendingTimers(page);
    }
    await expect(cards.nth(0)).toHaveValue(PARAGRAPHS[2] ?? '');
    const reordered = [PARAGRAPHS[2] ?? '', PARAGRAPHS[0] ?? '', PARAGRAPHS[1] ?? ''];
    await expect(exactPrompt).toHaveText(shownPrompt([...reordered, QUESTION]));

    await page.getByRole('button', { name: 'Run', exact: true }).click();
    const runState = page.getByTestId('run-state-A');
    await expect(runState).toHaveText(/^A: current \(run \d+\)$/);
    const chips = await page
      .getByTestId('tokens')
      .locator('li')
      .evaluateAll((items) => items.map((item) => ({ card: item.getAttribute('data-card'), text: item.textContent, color: item.style.getPropertyValue('--chip-color') })));
    const firstChipOf = (card: string) => chips.find((chip) => chip.card === card);
    expect([firstChipOf('card 1')?.text, firstChipOf('card 2')?.text, firstChipOf('card 3')?.text]).toEqual(['It', 'Paris', 'The']);
    const cardColors = await page.locator('.card').evaluateAll((items) => items.map((item) => (item as HTMLElement).style.getPropertyValue('--card-color')));
    expect([firstChipOf('card 1')?.color, firstChipOf('card 2')?.color, firstChipOf('card 3')?.color]).toEqual(cardColors);

    await page.getByRole('textbox', { name: 'Question', exact: true }).fill(`${QUESTION} the`);
    await expect(runState).toHaveText(/^A: outdated \(edited after run \d+\)$/);
    await page.getByRole('button', { name: 'Run', exact: true }).click();
    await expect(runState).toHaveText(/^A: current \(run \d+\)$/);
    expect(watched.problems).toEqual([]);
  } finally {
    await context.close();
  }
});

test('Card edits: typing creates a card, a typed blank line splits it, Alt+↓ moves it, joiners change, delete and undo', async ({}, testInfo) => {
  const context = await chromium.launchPersistentContext(`${testInfo.project.outputDir}/profile`, { channel: 'chrome', headless: true, reducedMotion: 'reduce' });
  const watched = watchContext(context);
  try {
    const page = await context.newPage();
    await openReadyPage(page);
    await page.getByText(/^Exact prompt/).click();
    const exactPrompt = page.getByTestId('exact-prompt');
    const cards = page.getByRole('textbox', { name: /^Card \d+$/ });

    await page.getByRole('textbox', { name: 'New card' }).pressSequentially('One.\n\nTwo.', { delay: 40 });
    await expect(cards).toHaveCount(1);
    await expect(cards.nth(0)).toHaveValue('One.\n\nTwo.');
    await page.getByRole('textbox', { name: 'Question', exact: true }).click();
    await expect(cards).toHaveCount(2);
    await expect(exactPrompt).toHaveText(shownPrompt(['One.', 'Two.']));

    await cards.nth(0).click();
    await page.keyboard.press('Alt+ArrowDown');
    await expect(cards.nth(1)).toHaveValue('One.');
    await expect(cards.nth(1)).toBeFocused();
    await expect(exactPrompt).toHaveText(shownPrompt(['Two.', 'One.']));

    const joiner = page.getByRole('combobox', { name: 'Joiner between card 1 and card 2' });
    await joiner.selectOption({ label: 'Line break' });
    await expect(exactPrompt).toHaveText(shownPrompt(['Two.', 'One.'], '⏎\n'));

    await joiner.selectOption({ label: 'Custom…' });
    const custom = page.getByRole('textbox', { name: /^Custom joiner/ });
    await expect(custom).toHaveValue('\\n');
    await custom.fill('\\n\\n\\n');
    await custom.press('Enter');
    await expect(exactPrompt).toHaveText(shownPrompt(['Two.', 'One.'], '⏎\n⏎\n⏎\n'));
    await page.getByRole('button', { name: 'Edit', exact: true }).click();
    await expect(custom).toHaveValue('\\n\\n\\n');
    await custom.fill('\\n');
    await custom.press('Enter');
    await expect(exactPrompt).toHaveText(shownPrompt(['Two.', 'One.'], '⏎\n'));

    await page.getByRole('button', { name: 'Delete card 1' }).click();
    await expect(cards).toHaveCount(1);
    await expect(exactPrompt).toHaveText('One.');
    await cards.nth(0).press('ControlOrMeta+z');
    await expect(cards).toHaveCount(2);
    await expect(exactPrompt).toHaveText(shownPrompt(['Two.', 'One.'], '⏎\n'));
    expect(watched.problems).toEqual([]);
  } finally {
    await context.close();
  }
});

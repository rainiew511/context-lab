import { expect, test, type Page, type Route } from '@playwright/test';
import { ORIGIN, expectBothRuns } from './helpers';

// The installed Chrome, like the other browser tests.
test.use({ channel: 'chrome', reducedMotion: 'reduce' });

/** The help chat's Worker; the tests answer in its place, so nothing reaches OpenAI (DESIGN.md section 16). */
const WORKER = 'https://context-lab-help-chat.contextlab.workers.dev/ask';
const CORS = { 'Access-Control-Allow-Origin': '*', 'Access-Control-Allow-Headers': 'Content-Type', 'Access-Control-Allow-Methods': 'POST' };

interface SentQuestion {
  readonly question: string;
  readonly earlier: readonly { readonly question: string; readonly answer: string }[];
  readonly page: string;
}

/** Answers the page's questions with the given replies, in order, and keeps what the page sent. */
async function standInWorker(page: Page, replies: ReadonlyArray<{ readonly status: number; readonly body: object }>): Promise<SentQuestion[]> {
  const sent: SentQuestion[] = [];
  await page.route(WORKER, async (route: Route) => {
    if (route.request().method() === 'OPTIONS') return route.fulfill({ status: 204, headers: CORS });
    sent.push(route.request().postDataJSON() as SentQuestion);
    const reply = replies[sent.length - 1] ?? { status: 502, body: { error: 'unavailable' } };
    return route.fulfill({ status: reply.status, headers: { ...CORS, 'Content-Type': 'application/json' }, body: JSON.stringify(reply.body) });
  });
  return sent;
}

/** The page as a first-time visitor opens it, with the opening example's recording. */
async function openFirstVisit(page: Page): Promise<void> {
  await page.context().route('https://huggingface.co/**', (route) => route.abort());
  await page.goto(`${ORIGIN}/context-lab/`);
  await expectBothRuns(page, 'recorded');
}

const answer = (text: string) => ({ status: 200, body: { answer: text, cutShort: false, model: 'gpt-6-luna', usage: null } });

test('Help chat: nothing is sent before the visitor asks; a question goes with the page description, and a follow-up with the earlier turn', async ({ page }) => {
  const sent = await standInWorker(page, [answer('It shows how context changes predictions.'), answer('Apple rose because B mentions MacBooks.')]);
  await openFirstVisit(page);
  const toggle = page.getByRole('button', { name: 'Ask about this page' });
  const label = page.locator('.help-chat-launcher-label');
  await expect(label, 'the button shows only the shiba until pointed at').toBeHidden();
  await toggle.hover();
  await expect(label).toBeVisible();
  await toggle.click();
  const chat = page.getByRole('region', { name: 'Help chat' });
  await expect(chat.getByRole('textbox', { name: 'Your question' })).toBeFocused();
  await expect(chat.getByRole('heading', { name: 'Context Lab assistant' })).toBeVisible();
  await expect(chat).toContainText('Answers by OpenAI');
  const tip = chat.getByRole('tooltip');
  await expect(tip).toBeHidden();
  await chat.getByRole('button', { name: 'What a question sends' }).hover();
  await expect(tip).toBeVisible();
  await expect(tip).toHaveText('When you ask, your question, your prompts and what the page shows go to OpenAI. Nothing else leaves your browser.');
  await page.waitForTimeout(500);
  expect(sent, 'opening the chat sends nothing').toEqual([]);

  await chat.getByRole('button', { name: 'What is this page for?' }).click();
  await expect(chat.locator('.help-chat-answer')).toHaveText('It shows how context changes predictions.');
  expect(sent).toHaveLength(1);
  expect(sent[0]?.question).toBe('What is this page for?');
  expect(sent[0]?.earlier).toEqual([]);
  expect(sent[0]?.page).toContain(
    'Model: GPT-2 small, 12 layers with 12 attention heads each.\nBits per weight: 32, the original weights. The bits switch in the model, dimmed until the model runs live, loads 8 or 4 bits per weight.\nRunning: not yet.',
  );
  expect(sent[0]?.page).toContain('Result sentence: The chance of Apple rises from 0.8% in A to 19.4% in B.');

  const box = chat.getByRole('textbox', { name: 'Your question' });
  await box.fill('Why did Apple go up?');
  await box.press('Enter');
  await expect(chat.locator('.help-chat-answer').nth(1)).toHaveText('Apple rose because B mentions MacBooks.');
  expect(sent[1]?.earlier).toEqual([{ question: 'What is this page for?', answer: 'It shows how context changes predictions.' }]);
  await expect(box).toHaveValue('');

  await box.press('Escape');
  await expect(chat).toHaveCount(0);
  await expect(toggle).toBeFocused();
});

test('Help chat: a refusal reads as a plain sentence and keeps the question; a question over 500 characters can’t be sent', async ({ page }) => {
  const retryAt = Date.now() + 40 * 60_000;
  await standInWorker(page, [{ status: 429, body: { error: 'visitor-hour', retryAt } }]);
  await openFirstVisit(page);
  await page.getByRole('button', { name: 'Ask about this page' }).click();
  const chat = page.getByRole('region', { name: 'Help chat' });
  const box = chat.getByRole('textbox', { name: 'Your question' });
  await box.fill('What does the attention view show?');
  await chat.getByRole('button', { name: 'Ask', exact: true }).click();
  const time = await page.evaluate((at) => new Date(at).toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' }), retryAt);
  await expect(chat.getByRole('alert')).toHaveText(`You’ve asked this hour’s questions. You can ask again at ${time}.`);
  await expect(box).toHaveValue('What does the attention view show?');

  await box.fill('a'.repeat(501));
  await expect(chat.locator('.help-chat-count')).toHaveText('501 / 500');
  await expect(chat.getByRole('button', { name: 'Ask', exact: true })).toBeDisabled();
  await box.fill('🙂'.repeat(500));
  await expect(chat.locator('.help-chat-count')).toHaveText('500 / 500');
  await expect(chat.getByRole('button', { name: 'Ask', exact: true })).toBeEnabled();
});

test('Help chat: the question box has no scrollbar while the question fits, and scrolls once it is taller than the box can grow', async ({ page }) => {
  await standInWorker(page, []);
  await openFirstVisit(page);
  await page.getByRole('button', { name: 'Ask about this page' }).click();
  const box = page.getByRole('region', { name: 'Help chat' }).getByRole('textbox', { name: 'Your question' });
  const shape = () => box.evaluate((element) => ({ overflowY: getComputedStyle(element).overflowY, height: element.clientHeight, scrollHeight: element.scrollHeight }));
  expect((await shape()).overflowY).toBe('hidden');
  await box.fill(Array.from({ length: 8 }, (_, line) => `Line ${line + 1} of a long question`).join('\n'));
  const long = await shape();
  expect(long).toMatchObject({ overflowY: 'auto', height: 120 });
  expect(long.scrollHeight).toBeGreaterThan(long.height);
  await box.fill('A short question');
  expect((await shape()).overflowY).toBe('hidden');
});

test('Help chat on a phone: the panel fits the screen and nothing scrolls sideways', async ({ browser }) => {
  const context = await browser.newContext({ viewport: { width: 390, height: 844 }, isMobile: true, hasTouch: true, reducedMotion: 'reduce' });
  const page = await context.newPage();
  await standInWorker(page, [answer('Dotted boxes mark a recording.')]);
  await openFirstVisit(page);
  await page.getByRole('button', { name: 'Ask about this page' }).tap();
  const chat = page.getByRole('region', { name: 'Help chat' });
  await chat.getByRole('button', { name: 'What is this page for?' }).tap();
  await expect(chat.locator('.help-chat-answer')).toHaveText('Dotted boxes mark a recording.');
  const box = await chat.boundingBox();
  expect(box?.x).toBeGreaterThanOrEqual(0);
  expect((box?.x ?? 0) + (box?.width ?? 0)).toBeLessThanOrEqual(390);
  expect(await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth)).toBe(0);
  await context.close();
});

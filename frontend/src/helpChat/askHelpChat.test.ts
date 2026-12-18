import { afterEach, describe, expect, it, vi } from 'vitest';
import { askHelpChat, characterCount, HELP_CHAT_URL, problemMessage, requestBody } from './askHelpChat';

const clock = (time: number) => new Date(time).toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' });
const AT = Date.UTC(2026, 11, 18, 21, 40);

afterEach(() => vi.unstubAllGlobals());

describe('asking the help chat', () => {
  it('counts characters, not UTF-16 units', () => {
    expect(characterCount('🙂'.repeat(500))).toBe(500);
  });

  it('sends the last 3 questions and answers, each answer at most 4,000 characters', () => {
    const turns = Array.from({ length: 5 }, (_, index) => ({ question: `q${index}`, answer: index === 4 ? '🙂'.repeat(4_100) : `a${index}` }));
    const body = requestBody('Why?', turns, 'Model: GPT-2 small.');
    expect(body.question).toBe('Why?');
    expect(body.page).toBe('Model: GPT-2 small.');
    expect(body.earlier.map((turn) => turn.question)).toEqual(['q2', 'q3', 'q4']);
    expect(characterCount(body.earlier[2]?.answer ?? '')).toBe(4_000);
  });

  it('explains each refusal in a plain sentence, with the time to ask again', () => {
    expect(problemMessage('visitor-hour', AT)).toBe(`You’ve asked this hour’s questions. You can ask again at ${clock(AT)}.`);
    expect(problemMessage('day', AT)).toBe(`The help chat has answered all it can for today. You can ask again at ${clock(AT)}.`);
    expect(problemMessage('resting', undefined)).toBe('The help chat is resting until next month.');
    expect(problemMessage('busy', undefined)).toBe('The help chat is busy. Please try again in a minute.');
    expect(problemMessage('bad-request', undefined)).toBe('That question couldn’t be sent. Please try a shorter one.');
    for (const error of ['not-set-up', 'unavailable', 'origin', undefined]) {
      expect(problemMessage(error, undefined)).toBe('The help chat can’t be reached right now. Please try again later.');
    }
  });

  it('posts the question to the Worker as JSON and reads the answer', async () => {
    const fetcher = vi.fn(async () => Response.json({ answer: 'Tokens are pieces of text.', cutShort: true, model: 'gpt-6-luna', usage: null }));
    vi.stubGlobal('fetch', fetcher);
    const reply = await askHelpChat('What is a token?', [], 'Model: GPT-2 small.');
    expect(reply).toEqual({ kind: 'answer', text: 'Tokens are pieces of text.', cutShort: true });
    const [url, init] = fetcher.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe(HELP_CHAT_URL);
    expect(init.method).toBe('POST');
    expect(new Headers(init.headers).get('Content-Type')).toBe('application/json');
    expect(JSON.parse(String(init.body))).toEqual({ question: 'What is a token?', earlier: [], page: 'Model: GPT-2 small.' });
  });

  it('turns refusals, network failures and broken replies into plain sentences, never errors', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => Response.json({ error: 'visitor-hour', retryAt: AT }, { status: 429 })));
    expect(await askHelpChat('Hi', [], '')).toEqual({ kind: 'problem', message: `You’ve asked this hour’s questions. You can ask again at ${clock(AT)}.` });
    vi.stubGlobal('fetch', vi.fn(async () => Promise.reject(new TypeError('Failed to fetch'))));
    expect(await askHelpChat('Hi', [], '')).toEqual({ kind: 'problem', message: 'The help chat can’t be reached right now. Please try again later.' });
    vi.stubGlobal('fetch', vi.fn(async () => new Response('<html>error code: 1027</html>', { status: 429 })));
    expect(await askHelpChat('Hi', [], '')).toEqual({ kind: 'problem', message: 'The help chat can’t be reached right now. Please try again later.' });
  });
});

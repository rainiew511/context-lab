import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { INSTRUCTIONS } from '../src/instructions';
import { HOUR_MILLISECONDS } from '../src/questionLimits';
import worker, { type HelpChatEnv } from '../src/worker';
import { memoryLimits, type MemoryStorage } from './memoryStorage';

const SITE = 'https://rainiew511.github.io';
const ASK = 'https://context-lab-help-chat.example.workers.dev/ask';
const START = Date.UTC(2026, 11, 18, 10, 0, 0);
const FAKE_KEY = 'fake-key-for-tests';

/** A Responses API reply with one answer, in the shape OpenAI documents. */
function openAIAnswer(text: string, status = 'completed') {
  return {
    status,
    output: [
      { type: 'reasoning', summary: [] },
      { type: 'message', role: 'assistant', content: [{ type: 'output_text', text, annotations: [] }] },
    ],
    usage: { input_tokens: 2100, input_tokens_details: { cached_tokens: 1800 }, output_tokens: 90, output_tokens_details: { reasoning_tokens: 0 } },
  };
}

let storage: MemoryStorage;
let env: HelpChatEnv;
let openAI: ReturnType<typeof vi.fn>;

function settings(changes: Partial<HelpChatEnv> = {}): HelpChatEnv {
  return { ...env, ...changes };
}

function ask(body: unknown, options: { readonly origin?: string | null; readonly ip?: string; readonly method?: string; readonly url?: string } = {}): Request {
  const headers: Record<string, string> = { 'Content-Type': 'application/json', 'CF-Connecting-IP': options.ip ?? '203.0.113.7' };
  const origin = options.origin === undefined ? SITE : options.origin;
  if (origin !== null) headers.Origin = origin;
  const method = options.method ?? 'POST';
  return new Request(options.url ?? ASK, { method, headers, body: method === 'POST' ? (typeof body === 'string' ? body : JSON.stringify(body)) : undefined });
}

const question = (text = 'What does the attention view show?') => ({ question: text, earlier: [], page: 'Model: GPT-2 small.' });

async function send(request: Request, environment: HelpChatEnv = env): Promise<{ readonly status: number; readonly body: Record<string, unknown>; readonly headers: Headers }> {
  const response = await worker.fetch(request, environment);
  const text = await response.text();
  return { status: response.status, body: text === '' ? {} : (JSON.parse(text) as Record<string, unknown>), headers: response.headers };
}

beforeEach(() => {
  vi.useFakeTimers({ toFake: ['Date'], now: START });
  const limits = memoryLimits();
  storage = limits.storage;
  env = {
    ALLOWED_ORIGIN: SITE,
    OPENAI_URL: 'https://api.openai.com/v1/responses',
    MODEL: 'gpt-6-luna',
    QUESTIONS_PER_VISITOR_PER_HOUR: 20,
    QUESTIONS_PER_DAY: 100,
    MAX_ANSWER_TOKENS: 600,
    OPENAI_API_KEY: FAKE_KEY,
    QUESTION_LIMITS: limits.namespace,
  };
  openAI = vi.fn(async () => Response.json(openAIAnswer('Attention shows where each head reads from.')));
  vi.stubGlobal('fetch', openAI);
});

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

describe('the help chat Worker', () => {
  it('answers a question from the allowed site, without caching, for that site only', async () => {
    const { status, body, headers } = await send(ask(question()));
    expect(status).toBe(200);
    expect(body).toEqual({
      answer: 'Attention shows where each head reads from.',
      cutShort: false,
      model: 'gpt-6-luna',
      usage: { inputTokens: 2100, cachedInputTokens: 1800, outputTokens: 90, reasoningTokens: 0 },
    });
    expect(headers.get('Access-Control-Allow-Origin')).toBe(SITE);
    expect(headers.get('Cache-Control')).toBe('no-store');
  });

  it('sends OpenAI the instructions, the earlier turns, then the page description with the question, and keeps nothing there', async () => {
    const earlier = [{ question: 'What is a token?', answer: 'A piece of text the model reads.' }];
    await send(ask({ question: 'And a head?', earlier, page: 'Showing: A vs B.' }));
    expect(openAI).toHaveBeenCalledTimes(1);
    const [url, init] = openAI.mock.calls[0] as [string, RequestInit];
    expect(url).toBe('https://api.openai.com/v1/responses');
    expect(init.method).toBe('POST');
    expect(new Headers(init.headers).get('Authorization')).toBe(`Bearer ${FAKE_KEY}`);
    const sent = JSON.parse(String(init.body)) as Record<string, unknown>;
    expect(sent).toMatchObject({ model: 'gpt-6-luna', instructions: INSTRUCTIONS, max_output_tokens: 600, reasoning: { effort: 'none' }, store: false });
    const input = sent.input as { role: string; content: string }[];
    expect(input.map((message) => message.role)).toEqual(['user', 'assistant', 'user']);
    expect(input[0]?.content).toBe('What is a token?');
    expect(input[1]?.content).toBe('A piece of text the model reads.');
    expect(input[2]?.content).toContain('<page>\nShowing: A vs B.\n</page>');
    expect(input[2]?.content.endsWith("The visitor's question:\nAnd a head?")).toBe(true);
  });

  it('lets only the allowed site ask, and asks OpenAI nothing for any other', async () => {
    for (const origin of [null, 'https://example.com', 'https://rainiew511.github.io.example.com', 'http://rainiew511.github.io']) {
      const { status, body, headers } = await send(ask(question(), { origin }));
      expect(status).toBe(403);
      expect(body).toEqual({ error: 'origin' });
      expect(headers.get('Access-Control-Allow-Origin')).toBeNull();
    }
    expect(openAI).not.toHaveBeenCalled();
  });

  it('answers the browser’s preflight for the allowed site only', async () => {
    const allowed = await worker.fetch(ask(null, { method: 'OPTIONS' }), env);
    expect(allowed.status).toBe(204);
    expect(allowed.headers.get('Access-Control-Allow-Origin')).toBe(SITE);
    expect(allowed.headers.get('Access-Control-Allow-Methods')).toBe('POST');
    expect(allowed.headers.get('Access-Control-Allow-Headers')).toBe('Content-Type');
    const other = await worker.fetch(ask(null, { method: 'OPTIONS', origin: 'https://example.com' }), env);
    expect(other.status).toBe(403);
    expect(other.headers.get('Access-Control-Allow-Origin')).toBeNull();
  });

  it('serves only POST /ask', async () => {
    expect((await send(ask(question(), { url: 'https://context-lab-help-chat.example.workers.dev/' }))).status).toBe(404);
    expect((await send(ask(null, { method: 'GET' }))).status).toBe(405);
    expect(openAI).not.toHaveBeenCalled();
  });

  it('refuses requests that are too large, not JSON, or over a size limit, before counting them', async () => {
    const tooLarge = await send(ask({ ...question(), page: 'x'.repeat(70_000) }));
    expect(tooLarge.status).toBe(413);
    expect((await send(ask('{not json'))).body).toEqual({ error: 'bad-request', problem: 'The request is not JSON.' });
    const longQuestion = await send(ask(question('a'.repeat(501))));
    expect(longQuestion.status).toBe(400);
    expect(longQuestion.body.problem).toBe('The question is longer than 500 characters.');
    const tooManyTurns = await send(ask({ ...question(), earlier: Array.from({ length: 4 }, () => ({ question: 'q', answer: 'a' })) }));
    expect(tooManyTurns.body.problem).toBe('At most 3 earlier questions and answers may come along.');
    const longPage = await send(ask({ ...question(), page: 'x'.repeat(12_001) }));
    expect(longPage.body.problem).toBe('The page description is longer than 12000 characters.');
    expect(openAI).not.toHaveBeenCalled();
    expect(storage.entries.size).toBe(0);
  });

  it('counts a question’s length in characters, so 500 emoji are allowed', async () => {
    expect((await send(ask(question('a'.repeat(500))))).status).toBe(200);
    expect((await send(ask(question('🙂'.repeat(500))))).status).toBe(200);
  });

  it('says the chat is not set up while the key or the model is missing, without counting the question', async () => {
    expect((await send(ask(question()), settings({ OPENAI_API_KEY: undefined }))).body).toEqual({ error: 'not-set-up' });
    expect((await send(ask(question()), settings({ MODEL: '' }))).body).toEqual({ error: 'not-set-up' });
    expect(openAI).not.toHaveBeenCalled();
    expect(storage.entries.size).toBe(0);
  });

  it('answers 20 questions an hour for each visitor, then says when they can ask again', async () => {
    for (let index = 0; index < 20; index += 1) expect((await send(ask(question()))).status).toBe(200);
    const twentyFirst = await send(ask(question()));
    expect(twentyFirst.status).toBe(429);
    expect(twentyFirst.body).toEqual({ error: 'visitor-hour', retryAt: START + HOUR_MILLISECONDS });
    expect(openAI).toHaveBeenCalledTimes(20);
    expect((await send(ask(question(), { ip: '198.51.100.4' }))).status).toBe(200);
    vi.setSystemTime(START + HOUR_MILLISECONDS);
    expect((await send(ask(question()))).status).toBe(200);
  });

  it('counts IPv6 visitors by their first 64 bits', async () => {
    const limited = settings({ QUESTIONS_PER_VISITOR_PER_HOUR: '1' });
    expect((await send(ask(question(), { ip: '2001:db8:1:2::a' }), limited)).status).toBe(200);
    expect((await send(ask(question(), { ip: '2001:0db8:0001:0002:ffff::1' }), limited)).status).toBe(429);
    expect((await send(ask(question(), { ip: '2001:db8:1:3::a' }), limited)).status).toBe(200);
  });

  it('stops all visitors at the day’s total until the next UTC day', async () => {
    const limited = settings({ QUESTIONS_PER_DAY: '3' });
    for (const ip of ['192.0.2.1', '192.0.2.2', '192.0.2.3']) expect((await send(ask(question(), { ip }), limited)).status).toBe(200);
    const fourth = await send(ask(question(), { ip: '192.0.2.4' }), limited);
    expect(fourth.body).toEqual({ error: 'day', retryAt: Date.UTC(2026, 11, 19) });
    vi.setSystemTime(Date.UTC(2026, 11, 19, 0, 0, 1));
    expect((await send(ask(question(), { ip: '192.0.2.4' }), limited)).status).toBe(200);
  });

  it('keeps no IP address in the counts', async () => {
    await send(ask(question(), { ip: '203.0.113.7' }));
    expect([...storage.entries.keys()].join(' ')).not.toContain('203.0.113.7');
    expect(JSON.stringify([...storage.entries.values()])).not.toContain('203.0.113.7');
  });

  it('explains OpenAI’s refusals in the page’s terms', async () => {
    const cases: [number, unknown, number, string][] = [
      [429, { error: { type: 'insufficient_quota', code: 'project_spend_limit_exceeded', message: 'Project spend limit reached' } }, 503, 'resting'],
      [429, { error: { code: 'api_key_spend_limit_exceeded' } }, 503, 'resting'],
      [429, { error: { type: 'insufficient_quota', code: 'credit_balance_exhausted' } }, 503, 'resting'],
      [429, { error: { type: 'rate_limit_error', code: 'rate_limit_exceeded' } }, 503, 'busy'],
      [503, { error: { type: 'service_unavailable_error', code: 'server_is_overloaded' } }, 503, 'busy'],
      [401, { error: { message: 'Incorrect API key provided' } }, 502, 'unavailable'],
      [500, 'not json', 502, 'unavailable'],
    ];
    for (const [openAIStatus, openAIBody, status, error] of cases) {
      openAI.mockResolvedValueOnce(new Response(typeof openAIBody === 'string' ? openAIBody : JSON.stringify(openAIBody), { status: openAIStatus }));
      const result = await send(ask(question()));
      expect([result.status, result.body]).toEqual([status, { error }]);
    }
  });

  it('says the chat is unavailable when OpenAI can’t be reached or sends no text', async () => {
    openAI.mockRejectedValueOnce(new TypeError('network down'));
    expect((await send(ask(question()))).body).toEqual({ error: 'unavailable' });
    openAI.mockResolvedValueOnce(Response.json({ status: 'completed', output: [{ type: 'reasoning', summary: [] }] }));
    expect((await send(ask(question()))).body).toEqual({ error: 'unavailable' });
  });

  it('marks an answer that reached the length limit as cut short', async () => {
    openAI.mockResolvedValueOnce(Response.json(openAIAnswer('Attention is', 'incomplete')));
    const { body } = await send(ask(question()));
    expect(body.answer).toBe('Attention is');
    expect(body.cutShort).toBe(true);
  });
});

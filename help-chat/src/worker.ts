/**
 * The help chat's Worker (DESIGN.md section 14): it takes a question from Context Lab's page, checks where it comes
 * from, its size and the question limits, then asks OpenAI and returns the answer. It keeps no questions or answers.
 * The module exports only the handler and the Durable Object class, the only exports Cloudflare's runtime accepts.
 */

import { INSTRUCTIONS } from './instructions';
import { askOpenAI, type AnswerUsage, type OpenAIProblem } from './openai';
import type { LimitDecision, QuestionLimits, QuestionLimitSettings } from './questionLimits';
import { MAX_BODY_BYTES, readLimitedText, readQuestion } from './request';
import { visitorKey } from './visitor';

export { QuestionLimits } from './questionLimits';

/** The Worker's settings: the vars in wrangler.jsonc, the OPENAI_API_KEY secret and the limits' storage. */
export interface HelpChatEnv {
  readonly ALLOWED_ORIGIN: string;
  readonly OPENAI_URL: string;
  readonly MODEL: string;
  readonly QUESTIONS_PER_VISITOR_PER_HOUR: string | number;
  readonly QUESTIONS_PER_DAY: string | number;
  readonly MAX_ANSWER_TOKENS: string | number;
  readonly OPENAI_API_KEY?: string;
  readonly QUESTION_LIMITS: DurableObjectNamespace<QuestionLimits>;
}

/** What the page gets back: an answer, or an error code the page explains in plain words. */
export type HelpChatReply =
  | { readonly answer: string; readonly cutShort: boolean; readonly model: string; readonly usage: AnswerUsage | null }
  | { readonly error: 'not-found' | 'method' | 'origin' | 'too-large' | 'not-set-up'; readonly problem?: undefined }
  | { readonly error: 'bad-request'; readonly problem: string }
  | { readonly error: Exclude<LimitDecision, { allowed: true }>['reason']; readonly retryAt: number }
  | { readonly error: OpenAIProblem };

/** The path the page sends questions to. */
const ASK_PATH = '/ask';
/** The name of the one storage object that keeps every count. */
const LIMITS_NAME = 'all';

const STATUS_FOR_PROBLEM: Readonly<Record<OpenAIProblem, number>> = { resting: 503, busy: 503, unavailable: 502 };

function corsHeaders(origin: string | null): Record<string, string> {
  return origin === null ? { Vary: 'Origin' } : { 'Access-Control-Allow-Origin': origin, Vary: 'Origin' };
}

function reply(status: number, body: HelpChatReply, origin: string | null): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json; charset=utf-8', 'Cache-Control': 'no-store', ...corsHeaders(origin) },
  });
}

/** A whole number from a var, which wrangler.jsonc gives as a number and `--var` as a string. */
function setting(value: string | number, name: string): number {
  const number = Number(value);
  if (!Number.isInteger(number) || number < 0) throw new Error(`${name} must be a whole number, not ${String(value)}`);
  return number;
}

function limitSettings(env: HelpChatEnv): QuestionLimitSettings {
  return {
    questionsPerVisitorPerHour: setting(env.QUESTIONS_PER_VISITOR_PER_HOUR, 'QUESTIONS_PER_VISITOR_PER_HOUR'),
    questionsPerDay: setting(env.QUESTIONS_PER_DAY, 'QUESTIONS_PER_DAY'),
  };
}

export default {
  async fetch(request: Request, env: HelpChatEnv): Promise<Response> {
    const origin = request.headers.get('Origin');
    const allowedOrigin = origin !== null && origin === env.ALLOWED_ORIGIN ? origin : null;
    if (new URL(request.url).pathname !== ASK_PATH) return reply(404, { error: 'not-found' }, allowedOrigin);
    if (request.method === 'OPTIONS') {
      if (allowedOrigin === null) return reply(403, { error: 'origin' }, null);
      return new Response(null, {
        status: 204,
        headers: {
          ...corsHeaders(allowedOrigin),
          'Access-Control-Allow-Methods': 'POST',
          'Access-Control-Allow-Headers': 'Content-Type',
          'Access-Control-Max-Age': '86400',
        },
      });
    }
    if (request.method !== 'POST') return reply(405, { error: 'method' }, allowedOrigin);
    if (allowedOrigin === null) return reply(403, { error: 'origin' }, null);

    const text = await readLimitedText(request, MAX_BODY_BYTES);
    if (text === null) return reply(413, { error: 'too-large' }, allowedOrigin);
    let body: unknown;
    try {
      body = JSON.parse(text);
    } catch {
      return reply(400, { error: 'bad-request', problem: 'The request is not JSON.' }, allowedOrigin);
    }
    const read = readQuestion(body);
    if (!read.ok) return reply(400, { error: 'bad-request', problem: read.problem }, allowedOrigin);

    const key = env.OPENAI_API_KEY ?? '';
    if (key === '' || env.MODEL === '') return reply(503, { error: 'not-set-up' }, allowedOrigin);

    const visitor = await visitorKey(request.headers.get('CF-Connecting-IP') ?? 'unknown');
    const decision = await env.QUESTION_LIMITS.getByName(LIMITS_NAME).recordQuestion(visitor, Date.now(), limitSettings(env));
    if (!decision.allowed) return reply(429, { error: decision.reason, retryAt: decision.retryAt }, allowedOrigin);

    const result = await askOpenAI(read.value, {
      url: env.OPENAI_URL,
      key,
      model: env.MODEL,
      maxAnswerTokens: setting(env.MAX_ANSWER_TOKENS, 'MAX_ANSWER_TOKENS'),
      instructions: INSTRUCTIONS,
    });
    if (result.kind === 'problem') {
      console.error(`OpenAI gave no answer: HTTP ${result.status}, ${result.code ?? 'no code'}`);
      return reply(STATUS_FOR_PROBLEM[result.problem], { error: result.problem }, allowedOrigin);
    }
    return reply(200, { answer: result.text, cutShort: result.cutShort, model: env.MODEL, usage: result.usage }, allowedOrigin);
  },
} satisfies ExportedHandler<HelpChatEnv>;

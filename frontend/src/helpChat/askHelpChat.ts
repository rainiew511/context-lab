/** Sending a question to the help chat's Worker and reading its reply (DESIGN.md section 14). */

/** The help chat's Worker on Cloudflare. */
export const HELP_CHAT_URL = 'https://context-lab-help-chat.contextlab.workers.dev/ask';
/** The longest question, in characters (Unicode code points); the Worker refuses longer ones. */
export const MAX_QUESTION_CHARACTERS = 500;
/** How many earlier questions and answers go along with a question, for follow-ups. */
export const EARLIER_TURNS_SENT = 3;
/** The longest earlier answer the Worker takes, in characters. */
const MAX_EARLIER_ANSWER_CHARACTERS = 4_000;
/** How long the page waits for an answer, in milliseconds. */
const ANSWER_TIMEOUT_MILLISECONDS = 45_000;

/** A question the chat answered. */
export interface ChatTurn {
  readonly question: string;
  readonly answer: string;
}

export type ChatReply =
  | { readonly kind: 'answer'; readonly text: string; readonly cutShort: boolean }
  | { readonly kind: 'problem'; readonly message: string };

/** The number of characters (Unicode code points) in the text. */
export function characterCount(text: string): number {
  return [...text].length;
}

const UNREACHABLE = 'The help chat can’t be reached right now. Please try again later.';

/** A time of day in the visitor's own clock: "3:40 PM". */
function clockTime(time: number): string {
  return new Date(time).toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' });
}

/** The plain sentence the chat shows for a reply that isn't an answer. */
export function problemMessage(error: unknown, retryAt: unknown): string {
  const when = typeof retryAt === 'number' ? clockTime(retryAt) : null;
  switch (error) {
    case 'visitor-hour':
      return when === null ? 'You’ve asked this hour’s questions. Please try again later.' : `You’ve asked this hour’s questions. You can ask again at ${when}.`;
    case 'day':
      return when === null ? 'The help chat has answered all it can for today.' : `The help chat has answered all it can for today. You can ask again at ${when}.`;
    case 'resting':
      return 'The help chat is resting until next month.';
    case 'busy':
      return 'The help chat is busy. Please try again in a minute.';
    case 'bad-request':
    case 'too-large':
      return 'That question couldn’t be sent. Please try a shorter one.';
    default:
      return UNREACHABLE;
  }
}

/** What the Worker gets: the question, the last few questions and answers, and the description of the page. */
export function requestBody(question: string, earlier: readonly ChatTurn[], page: string) {
  return {
    question,
    earlier: earlier.slice(-EARLIER_TURNS_SENT).map((turn) => ({ question: turn.question, answer: [...turn.answer].slice(0, MAX_EARLIER_ANSWER_CHARACTERS).join('') })),
    page,
  };
}

const isRecord = (value: unknown): value is Record<string, unknown> => typeof value === 'object' && value !== null && !Array.isArray(value);

/** Asks the help chat; never throws, so every outcome reads as an answer or a plain sentence. */
export async function askHelpChat(question: string, earlier: readonly ChatTurn[], page: string, signal?: AbortSignal): Promise<ChatReply> {
  const timeout = AbortSignal.timeout(ANSWER_TIMEOUT_MILLISECONDS);
  let response: Response;
  try {
    response = await fetch(HELP_CHAT_URL, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(requestBody(question, earlier, page)),
      signal: signal === undefined ? timeout : AbortSignal.any([signal, timeout]),
    });
  } catch {
    return { kind: 'problem', message: UNREACHABLE };
  }
  let body: unknown = null;
  try {
    body = await response.json();
  } catch {
    body = null;
  }
  if (!isRecord(body)) return { kind: 'problem', message: UNREACHABLE };
  if (response.ok && typeof body.answer === 'string') return { kind: 'answer', text: body.answer, cutShort: body.cutShort === true };
  return { kind: 'problem', message: problemMessage(body.error, body.retryAt) };
}

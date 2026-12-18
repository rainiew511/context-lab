/** Reading and checking what the page sends with a question (DESIGN.md section 14). */

/** The longest question, in characters (Unicode code points). */
export const MAX_QUESTION_CHARACTERS = 500;
/** How many earlier questions and answers may come along, for follow-up questions. */
export const MAX_EARLIER_TURNS = 3;
/** The longest earlier answer, in characters. */
export const MAX_EARLIER_ANSWER_CHARACTERS = 4_000;
/** The longest page description, in characters: more than the page ever writes. */
export const MAX_PAGE_DESCRIPTION_CHARACTERS = 12_000;
/** The largest request body, in bytes. */
export const MAX_BODY_BYTES = 64 * 1024;

export interface EarlierTurn {
  readonly question: string;
  readonly answer: string;
}

export interface HelpChatQuestion {
  readonly question: string;
  /** Earlier questions and answers, the oldest first. */
  readonly earlier: readonly EarlierTurn[];
  /** What the visitor's page shows, written by the page. */
  readonly page: string;
}

export type ReadQuestionResult = { readonly ok: true; readonly value: HelpChatQuestion } | { readonly ok: false; readonly problem: string };

/** The number of characters (Unicode code points) in the text. */
export function characterCount(text: string): number {
  let count = 0;
  for (const _character of text) count += 1;
  return count;
}

const isRecord = (value: unknown): value is Record<string, unknown> => typeof value === 'object' && value !== null && !Array.isArray(value);

/** Checks the parsed request body: its fields, their types and their sizes. */
export function readQuestion(body: unknown): ReadQuestionResult {
  if (!isRecord(body)) return { ok: false, problem: 'The request must be a JSON object.' };
  const { question, earlier, page } = body;
  if (typeof question !== 'string' || question.trim() === '') return { ok: false, problem: 'The question is missing.' };
  if (characterCount(question) > MAX_QUESTION_CHARACTERS) return { ok: false, problem: `The question is longer than ${MAX_QUESTION_CHARACTERS} characters.` };
  if (typeof page !== 'string') return { ok: false, problem: 'The page description is missing.' };
  if (characterCount(page) > MAX_PAGE_DESCRIPTION_CHARACTERS) return { ok: false, problem: `The page description is longer than ${MAX_PAGE_DESCRIPTION_CHARACTERS} characters.` };
  if (!Array.isArray(earlier)) return { ok: false, problem: 'The earlier questions and answers are missing.' };
  if (earlier.length > MAX_EARLIER_TURNS) return { ok: false, problem: `At most ${MAX_EARLIER_TURNS} earlier questions and answers may come along.` };
  const turns: EarlierTurn[] = [];
  for (const turn of earlier) {
    if (!isRecord(turn) || typeof turn.question !== 'string' || typeof turn.answer !== 'string') {
      return { ok: false, problem: 'Each earlier turn needs a question and an answer.' };
    }
    if (characterCount(turn.question) > MAX_QUESTION_CHARACTERS || characterCount(turn.answer) > MAX_EARLIER_ANSWER_CHARACTERS) {
      return { ok: false, problem: 'An earlier question or answer is too long.' };
    }
    turns.push({ question: turn.question, answer: turn.answer });
  }
  return { ok: true, value: { question, earlier: turns, page } };
}

/** The request body as text, or null when it is larger than maxBytes; reading stops as soon as it is. */
export async function readLimitedText(request: Request, maxBytes: number): Promise<string | null> {
  const declared = Number(request.headers.get('Content-Length') ?? Number.NaN);
  if (declared > maxBytes) return null;
  if (request.body === null) return '';
  const reader = request.body.getReader();
  const chunks: Uint8Array[] = [];
  let received = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    received += value.byteLength;
    if (received > maxBytes) {
      await reader.cancel();
      return null;
    }
    chunks.push(value);
  }
  const bytes = new Uint8Array(received);
  let offset = 0;
  for (const chunk of chunks) {
    bytes.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return new TextDecoder().decode(bytes);
}

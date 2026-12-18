import { describe, expect, it } from 'vitest';
import { characterCount, readLimitedText, readQuestion } from '../src/request';

/** A request whose body arrives in chunks, without a Content-Length header. */
function streamed(chunks: readonly string[]): { readonly request: Request; readonly pulled: () => number } {
  let pulled = 0;
  const encoder = new TextEncoder();
  const body = new ReadableStream<Uint8Array>({
    pull(controller) {
      const chunk = chunks[pulled];
      pulled += 1;
      if (chunk === undefined) controller.close();
      else controller.enqueue(encoder.encode(chunk));
    },
  });
  return { request: new Request('https://example.com/ask', { method: 'POST', body, duplex: 'half' } as RequestInit), pulled: () => pulled };
}

describe('reading the page’s request', () => {
  it('counts characters, not UTF-16 units', () => {
    expect(characterCount('a🙂é')).toBe(3);
  });

  it('reads a body up to the limit and stops reading as soon as it is over', async () => {
    expect(await readLimitedText(streamed(['ab', 'cd']).request, 4)).toBe('abcd');
    const over = streamed(['ab', 'cde', 'f', 'g']);
    expect(await readLimitedText(over.request, 4)).toBeNull();
    expect(over.pulled()).toBe(2);
    const declared = new Request('https://example.com/ask', { method: 'POST', headers: { 'Content-Length': '10' }, body: 'x'.repeat(10) });
    expect(await readLimitedText(declared, 4)).toBeNull();
  });

  it('needs a question, a page description and earlier turns as question and answer pairs', () => {
    expect(readQuestion({ question: 'Hi', earlier: [], page: '' })).toEqual({ ok: true, value: { question: 'Hi', earlier: [], page: '' } });
    expect(readQuestion([])).toEqual({ ok: false, problem: 'The request must be a JSON object.' });
    expect(readQuestion({ question: '  ', earlier: [], page: '' })).toEqual({ ok: false, problem: 'The question is missing.' });
    expect(readQuestion({ question: 'Hi', earlier: [] })).toEqual({ ok: false, problem: 'The page description is missing.' });
    expect(readQuestion({ question: 'Hi', page: '' })).toEqual({ ok: false, problem: 'The earlier questions and answers are missing.' });
    expect(readQuestion({ question: 'Hi', earlier: [{ question: 'q' }], page: '' })).toEqual({ ok: false, problem: 'Each earlier turn needs a question and an answer.' });
    expect(readQuestion({ question: 'Hi', earlier: [{ question: 'q', answer: 'a'.repeat(4_001) }], page: '' })).toEqual({
      ok: false,
      problem: 'An earlier question or answer is too long.',
    });
  });

  it('passes on only the fields it knows', () => {
    const read = readQuestion({ question: 'Hi', earlier: [{ question: 'q', answer: 'a', extra: 1 }], page: 'p', model: 'gpt-anything' });
    expect(read).toEqual({ ok: true, value: { question: 'Hi', earlier: [{ question: 'q', answer: 'a' }], page: 'p' } });
  });
});

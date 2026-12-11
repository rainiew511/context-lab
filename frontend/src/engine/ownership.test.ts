import { describe, expect, it } from 'vitest';
import { segmentProblem, tokenBucket, type Segment } from './ownership';

// "First card.\n\nSecond card.\n\nQuestion?" as two cards, a joiner, the question joiner and the question.
const SEGMENTS: readonly Segment[] = [
  { kind: 'lead', start: 0, end: 0 },
  { kind: 'card', cardId: 'c1', lineageId: 'l1', start: 0, end: 11 },
  { kind: 'joiner', start: 11, end: 13 },
  { kind: 'card', cardId: 'c2', lineageId: 'l2', start: 13, end: 25 },
  { kind: 'tail', start: 25, end: 25 },
  { kind: 'question-joiner', start: 25, end: 27 },
  { kind: 'question', start: 27, end: 36 },
];

function textToken(start: number, end: number, index = 1) {
  return { index, start, end, generated: false };
}

describe('segmentProblem', () => {
  it('accepts segments that cover the prompt in order, including empty ones', () => {
    expect(segmentProblem(SEGMENTS, 36)).toBeNull();
    expect(segmentProblem([], 0)).toBeNull();
  });

  it('names the problem with gaps, overlaps, a wrong length and card segments without IDs', () => {
    expect(segmentProblem([{ kind: 'question', start: 1, end: 5 }], 5)).toBe('segment 0 starts at 1, expected 0');
    expect(segmentProblem([{ kind: 'question', start: 0, end: 4 }, { kind: 'tail', start: 3, end: 5 }], 5)).toBe(
      'segment 1 starts at 3, expected 4',
    );
    expect(segmentProblem([{ kind: 'question', start: 0, end: 4 }], 5)).toBe('the segments cover 4 code points; the prompt has 5');
    expect(segmentProblem([{ kind: 'card', start: 0, end: 5 }], 5)).toBe('card segment 0 has no card ID or lineage ID');
    expect(segmentProblem([{ kind: 'question', start: 0, end: -1 }], 0)).toBe('segment 0 ends before it starts');
  });
});

describe('tokenBucket (DESIGN.md section 5)', () => {
  it('puts start tokens in special and generated tokens in generated', () => {
    expect(tokenBucket({ index: 0, start: null, end: null, generated: false }, SEGMENTS)).toBe('special');
    expect(tokenBucket({ index: 5, start: null, end: null, generated: true }, SEGMENTS)).toBe('generated');
  });

  it('puts a token with text at position 0 in first, apart from its card', () => {
    expect(tokenBucket(textToken(0, 5, 0), SEGMENTS)).toBe('first');
    expect(tokenBucket(textToken(0, 5, 1), SEGMENTS)).toBe('card:c1');
  });

  it('puts a token inside one segment in that card, the question, or spacing', () => {
    expect(tokenBucket(textToken(0, 5), SEGMENTS)).toBe('card:c1');
    expect(tokenBucket(textToken(13, 19), SEGMENTS)).toBe('card:c2');
    expect(tokenBucket(textToken(11, 13), SEGMENTS)).toBe('spacing');
    expect(tokenBucket(textToken(25, 27), SEGMENTS)).toBe('spacing');
    expect(tokenBucket(textToken(27, 36), SEGMENTS)).toBe('question');
  });

  it('puts a token that reaches into more than one segment in boundary, even two spacing segments', () => {
    expect(tokenBucket(textToken(10, 12), SEGMENTS)).toBe('boundary');
    expect(tokenBucket(textToken(24, 26), SEGMENTS)).toBe('boundary');
    const spacing: Segment[] = [
      { kind: 'question', start: 0, end: 2 },
      { kind: 'tail', start: 2, end: 3 },
      { kind: 'question-joiner', start: 3, end: 5 },
    ];
    expect(tokenBucket(textToken(2, 5), spacing)).toBe('boundary');
  });

  it("gives both tokens of a split character that character's bucket", () => {
    // A byte-level tokenizer can split one character over two tokens, and both report its range (DESIGN.md section 5).
    const halves = [textToken(30, 31), textToken(30, 31)];
    expect(halves.map((token) => tokenBucket(token, SEGMENTS))).toEqual(['question', 'question']);
  });
});

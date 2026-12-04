import { describe, expect, it } from 'vitest';
import type { BucketShare } from '../engine/attention';
import type { ProbabilitiesResult } from '../engine/messages';
import type { Segment } from '../engine/ownership';
import { candidateRows, candidateUnion, shareRows, takeaway, type CandidateRow } from './compare';
import type { PageRun } from './store';

/** A run whose prompt is the cards' texts joined by blank lines, as segments with these card and lineage IDs. */
function runOf(cards: ReadonlyArray<readonly [cardId: string, lineageId: string, text: string]>): PageRun {
  const segments: Segment[] = [];
  let prompt = '';
  cards.forEach(([cardId, lineageId, text], index) => {
    if (index > 0) {
      segments.push({ kind: 'joiner', start: [...prompt].length, end: [...prompt].length + 2 });
      prompt += '\n\n';
    }
    segments.push({ kind: 'card', cardId, lineageId, start: [...prompt].length, end: [...prompt].length + [...text].length });
    prompt += text;
  });
  return { runId: 'r', segments, identity: { prompt } } as unknown as PageRun;
}

const share = (bucket: string, value: number) => ({ bucket, share: value }) as BucketShare;

describe('candidateUnion', () => {
  it("keeps A's order and adds B's candidates that A's list lacks", () => {
    expect(candidateUnion([{ id: 5 }, { id: 2 }, { id: 9 }], [{ id: 2 }, { id: 7 }, { id: 5 }, { id: 1 }])).toEqual([5, 2, 9, 7, 1]);
  });
});

describe('candidateRows', () => {
  it('sorts candidates by the larger of their two probabilities, keeping exact values and ranks from both runs', () => {
    const result = (items: Array<[id: number, p: number, rank: number]>): ProbabilitiesResult => ({
      run: 'r',
      position: 3,
      items: items.map(([id, p, rank]) => ({ id, piece: `t${id}`, p, logp: Math.log(p), rank })),
    });
    const rows = candidateRows([5, 2, 7], result([[5, 0.4, 1], [2, 0.1, 2], [7, 0.0003, 57]]), result([[5, 0.05, 3], [2, 0.02, 9], [7, 0.6, 1]]));
    expect(rows.map((row) => [row.id, row.a?.p, row.a?.rank, row.b?.p, row.b?.rank])).toEqual([
      [7, 0.0003, 57, 0.6, 1],
      [5, 0.4, 1, 0.05, 3],
      [2, 0.1, 2, 0.02, 9],
    ]);
  });

  it('leaves a run empty until its probabilities arrive', () => {
    expect(candidateRows([5], null, null)).toEqual([{ id: 5, piece: '5', a: null, b: null }]);
  });
});

describe('shareRows', () => {
  it('pairs cards by lineage after a reorder, marks edited text, and adds the question and other buckets', () => {
    const a = runOf([
      ['a1', 'l1', 'Paris.'],
      ['a2', 'l2', 'Rome.'],
      ['a3', 'l3', '1889.'],
    ]);
    const b = runOf([
      ['b3', 'l3', '1890.'],
      ['b1', 'l1', 'Paris.'],
      ['b2', 'l2', 'Rome.'],
    ]);
    const rows = shareRows(
      { run: a, shares: [share('special', 0.2), share('card:a1', 0.1), share('card:a2', 0.3), share('card:a3', 0.05), share('question', 0.35)] },
      { run: b, shares: [share('special', 0.25), share('card:b3', 0.15), share('card:b1', 0.1), share('card:b2', 0.2), share('question', 0.3)] },
    );
    expect(rows.map((row) => [row.key, row.cardA, row.cardB, row.match, row.a, row.b])).toEqual([
      ['lineage:l1', 1, 2, 'matched', 0.1, 0.1],
      ['lineage:l2', 2, 3, 'matched', 0.3, 0.2],
      ['lineage:l3', 3, 1, 'edited', 0.05, 0.15],
      ['question', null, null, null, 0.35, 0.3],
      ['special', null, null, null, 0.2, 0.25],
    ]);
  });

  it("gives a card in one run its own row, never pairs an ambiguous lineage, and counts a card's share as 0 when no token is its own", () => {
    const a = runOf([
      ['a1', 'l1', 'One.'],
      ['a2', 'l2', 'Two.'],
    ]);
    const b = runOf([
      ['b2', 'l2', 'Two.'],
      ['b4', 'l2', 'Two.'],
      ['b5', 'l5', 'Five.'],
    ]);
    const rows = shareRows(
      { run: a, shares: [share('card:a1', 0.6), share('card:a2', 0.4)] },
      { run: b, shares: [share('card:b2', 0.5), share('card:b5', 0.3), share('boundary', 0.2)] },
    );
    expect(rows.map((row) => [row.key, row.cardA, row.cardB, row.match, row.a, row.b])).toEqual([
      ['card:a1', 1, null, 'only-in-a', 0.6, null],
      ['card:a2', 2, null, 'ambiguous', 0.4, null],
      ['card:b2', null, 1, 'ambiguous', null, 0.5],
      ['card:b4', null, 2, 'ambiguous', null, 0],
      ['card:b5', null, 3, 'only-in-b', null, 0.3],
      ['boundary', null, null, null, 0, 0.2],
    ]);
  });
});

describe('takeaway (DESIGN.md section 8)', () => {
  /** A candidate with its probability and rank in A and in B. */
  const row = (id: number, piece: string, a: readonly [number, number], b: readonly [number, number]): CandidateRow => ({
    id,
    piece,
    a: { id, piece, p: a[0], logp: Math.log(a[0]), rank: a[1] },
    b: { id, piece, p: b[0], logp: Math.log(b[0]), rank: b[1] },
  });

  it("names A's and B's top guesses when they differ", () => {
    const london = row(1, ' London', [0.081, 1], [0.01, 4]);
    const rome = row(2, ' Rome', [0.004, 30], [0.584, 1]);
    expect(takeaway([rome, london])).toEqual({ kind: 'changed', from: london, to: rome });
  });

  it('names the candidate that rose the most when the top guess stays, and none when no candidate rose by half a point', () => {
    const paris = row(1, ' Paris', [0.633, 1], [0.474, 1]);
    const rome = row(2, ' Rome', [0.009, 5], [0.035, 2]);
    const lyon = row(3, ' Lyon', [0.02, 3], [0.024, 3]);
    expect(takeaway([paris, rome, lyon])).toEqual({ kind: 'same', top: paris, riser: rome });
    expect(takeaway([paris, lyon])).toEqual({ kind: 'same', top: paris, riser: null });
  });

  it('says nothing until both probabilities are fetched', () => {
    expect(takeaway([{ id: 1, piece: ' Paris', a: null, b: null }])).toBeNull();
  });
});

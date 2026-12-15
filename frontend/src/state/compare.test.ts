import { describe, expect, it } from 'vitest';
import type { ProbabilitiesResult } from '../engine/messages';
import fakeNews from '../../public/examples/gpt2/fake-news.json' with { type: 'json' };
import type { Recording } from '../examples/recording';
import { candidateRows, candidateUnion, chanceBars, featuredCandidate, resultSentence, sentenceText, takeaway, type CandidateRow } from './compare';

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

describe('featuredCandidate (DESIGN.md section 3)', () => {
  it('joins the result sentence’s token across the lists, or the token the reader follows (Fake news)', () => {
    const recording = fakeNews as unknown as Recording;
    const rows = candidateRows(recording.union.ids, recording.union.A, recording.union.B);
    const featured = featuredCandidate(rows, null);
    expect([featured?.piece, featured?.a?.rank, featured?.b?.rank]).toEqual([' Apple', 13, 1]);
    const nvidia = rows.find((row) => row.piece === ' Nvidia');
    expect(featuredCandidate(rows, nvidia?.id ?? null)?.piece).toBe(' Nvidia');
    expect(featuredCandidate(rows, -1)?.piece).toBe(' Apple');
  });

  it('says nothing until both probabilities are fetched', () => {
    expect(featuredCandidate([{ id: 1, piece: ' Paris', a: null, b: null }], null)).toBeNull();
  });
});

describe('chanceBars (DESIGN.md section 3)', () => {
  it("fills each bar to 100%: the candidates' slices in one order, then every other token, 1 minus their sum (Fake news)", () => {
    const recording = fakeNews as unknown as Recording;
    const bars = chanceBars(candidateRows(recording.union.ids, recording.union.A, recording.union.B));
    for (const which of ['a', 'b'] as const) {
      const widths = [...bars.slices.map((slice) => slice[which][1] - slice[which][0]), bars.other[which][1] - bars.other[which][0]];
      expect(widths.reduce((total, width) => total + width, 0)).toBeCloseTo(1, 12);
      bars.slices.forEach((slice, index) => expect(slice[which][0]).toBe(index === 0 ? 0 : bars.slices[index - 1]?.[which][1]));
    }
    expect(((bars.other.a[1] - bars.other.a[0]) * 100).toFixed(2)).toBe('52.18');
    expect(((bars.other.b[1] - bars.other.b[0]) * 100).toFixed(2)).toBe('45.92');
    expect(bars.slices.map((slice) => slice.row.piece).slice(0, 3)).toEqual([' Apple', ' Nvidia', ' Intel']);
  });
});

describe('resultSentence (DESIGN.md section 8)', () => {
  const row = (id: number, piece: string, a: readonly [number, number], b: readonly [number, number]): CandidateRow => ({
    id,
    piece,
    a: { id, piece, p: a[0], logp: Math.log(a[0]), rank: a[1] },
    b: { id, piece, p: b[0], logp: Math.log(b[0]), rank: b[1] },
  });
  const said = (rows: readonly CandidateRow[]) => {
    const summary = takeaway(rows);
    return summary === null ? null : sentenceText(resultSentence(summary));
  };

  it("leads with B's top guess and its probability in both prompts, from Fake news's recording", () => {
    const recording = fakeNews as unknown as Recording;
    const rows = candidateRows(recording.union.ids, recording.union.A, recording.union.B);
    expect(said(rows)).toBe('The chance of Apple rises from 0.8% in A to 19.4% in B. A’s top guess is Nvidia, 16.5%.');
  });

  it('says falls when the new top guess lost probability, and is when it kept the same', () => {
    const london = row(1, ' London', [0.6, 1], [0.2, 2]);
    expect(said([london, row(2, ' Paris', [0.3, 2], [0.25, 1])])).toBe('The chance of Paris falls from 30.0% in A to 25.0% in B. A’s top guess is London, 60.0%.');
    expect(said([london, row(2, ' Paris', [0.3, 2], [0.30001, 1])])).toBe('The chance of Paris is 30.0% in A and 30.0% in B. A’s top guess is London, 60.0%.');
  });

  it('names the shared top guess, then the candidate that rose the most when one rose by half a point or more', () => {
    const paris = row(1, ' Paris', [0.633, 1], [0.474, 1]);
    const rome = row(2, ' Rome', [0.009, 5], [0.035, 2]);
    const lyon = row(3, ' Lyon', [0.02, 3], [0.024, 3]);
    expect(said([paris, rome, lyon])).toBe('Both guess Paris first: 63.3% in A and 47.4% in B. The chance of Rome rises the most, from 0.9% to 3.5%.');
    expect(said([paris, lyon])).toBe('Both guess Paris first: 63.3% in A and 47.4% in B.');
  });
});

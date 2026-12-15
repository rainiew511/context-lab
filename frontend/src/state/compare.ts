/** Comparing the runs of prompts A and B: next-token candidates by token ID (DESIGN.md section 8). */

import type { ProbabilitiesResult, ProbabilityItem } from '../engine/messages';
import { percent, plainWord } from '../viz/format';

/** The token IDs in either run's top list: A's in order, then B's that A's list lacks. */
export function candidateUnion(a: ReadonlyArray<{ readonly id: number }>, b: ReadonlyArray<{ readonly id: number }>): number[] {
  const ids = a.map((token) => token.id);
  for (const token of b) if (!ids.includes(token.id)) ids.push(token.id);
  return ids;
}

export interface CandidateRow {
  readonly id: number;
  readonly piece: string;
  /** The candidate's exact probability and rank in each run; null until fetched. */
  readonly a: ProbabilityItem | null;
  readonly b: ProbabilityItem | null;
}

/** One row per candidate with its probability in both runs, the most probable in either run first. */
export function candidateRows(ids: readonly number[], a: ProbabilitiesResult | null, b: ProbabilitiesResult | null): CandidateRow[] {
  const find = (result: ProbabilitiesResult | null, id: number) => result?.items.find((item) => item.id === id) ?? null;
  const rows = ids.map((id) => {
    const inA = find(a, id);
    const inB = find(b, id);
    return { id, piece: inA?.piece ?? inB?.piece ?? String(id), a: inA, b: inB };
  });
  const larger = (row: CandidateRow) => Math.max(row.a?.p ?? 0, row.b?.p ?? 0);
  return rows.sort((first, second) => larger(second) - larger(first) || first.id - second.id);
}

/** A candidate's slice in each of the two 100% bars: where it starts and ends, from 0 to 1. */
export interface ChanceSlice {
  readonly row: CandidateRow;
  readonly a: readonly [number, number];
  readonly b: readonly [number, number];
}

/** The two 100% bars: the candidates' slices in one shared order, and the rest of each bar, which every other token shares. */
export interface ChanceBars {
  readonly slices: readonly ChanceSlice[];
  readonly other: { readonly a: readonly [number, number]; readonly b: readonly [number, number] };
}

/**
 * Where the chances went (DESIGN.md section 3): each candidate's slice of A's bar and of B's, in the rows' order (the
 * larger probability first), then "every other token", 1 minus the candidates' sum, to the end of each bar.
 */
export function chanceBars(rows: readonly CandidateRow[]): ChanceBars {
  let endA = 0;
  let endB = 0;
  const slices = rows.map((row) => {
    const startA = endA;
    const startB = endB;
    endA += row.a?.p ?? 0;
    endB += row.b?.p ?? 0;
    return { row, a: [startA, endA] as const, b: [startB, endB] as const };
  });
  return { slices, other: { a: [Math.min(endA, 1), 1], b: [Math.min(endB, 1), 1] } };
}

/** What the A vs B takeaway says: the top guess changed, or stayed, with the candidate that rose the most. */
export type Takeaway =
  | { readonly kind: 'changed'; readonly from: CandidateRow; readonly to: CandidateRow }
  | { readonly kind: 'same'; readonly top: CandidateRow; readonly riser: CandidateRow | null };

/** A rise smaller than this, half a percentage point, is not worth a mention. */
const SMALLEST_RISE = 0.005;

/** The takeaway from the exact probabilities: A's and B's top guesses, or when they agree, the candidate that rose the most; null until both are fetched. */
export function takeaway(rows: readonly CandidateRow[]): Takeaway | null {
  const topA = rows.find((row) => row.a?.rank === 1);
  const topB = rows.find((row) => row.b?.rank === 1);
  if (topA === undefined || topB === undefined) return null;
  if (topA.id !== topB.id) return { kind: 'changed', from: topA, to: topB };
  const rise = (row: CandidateRow) => (row.a === null || row.b === null ? Number.NEGATIVE_INFINITY : row.b.p - row.a.p);
  const riser = rows.filter((row) => row.id !== topA.id && rise(row) >= SMALLEST_RISE).sort((first, second) => rise(second) - rise(first))[0] ?? null;
  return { kind: 'same', top: topA, riser };
}

/** The candidate the next-word lists join across A and B: the one the reader follows, else the result sentence's; null until both are fetched. */
export function featuredCandidate(rows: readonly CandidateRow[], followedId: number | null): CandidateRow | null {
  const followed = followedId === null ? undefined : rows.find((row) => row.id === followedId);
  if (followed !== undefined) return followed;
  const summary = takeaway(rows);
  if (summary === null) return null;
  return summary.kind === 'changed' ? summary.to : (summary.riser ?? summary.top);
}

/** A piece of the result sentence: plain text, a candidate token, or a probability in A's or B's color. */
export type SentencePart =
  | { readonly kind: 'text'; readonly text: string }
  | { readonly kind: 'token'; readonly row: CandidateRow }
  | { readonly kind: 'value'; readonly value: number; readonly which: 'a' | 'b' };

/**
 * The A vs B result in one sentence from the exact numbers (DESIGN.md section 8). When the top guess changes, B's top
 * guess leads with its probability in both prompts, then A's top guess: "The chance of Rome rises from 0.4% in A to
 * 58.4% in B. A’s top guess is London, 8.1%." When they agree: "Both guess Paris first: 63.3% in A and 47.5% in B.",
 * then the candidate that rose the most, if any rose by half a point or more.
 */
export function resultSentence(summary: Takeaway): SentencePart[] {
  const text = (words: string): SentencePart => ({ kind: 'text', text: words });
  const token = (row: CandidateRow): SentencePart => ({ kind: 'token', row });
  const value = (p: number, which: 'a' | 'b'): SentencePart => ({ kind: 'value', value: p, which });
  if (summary.kind === 'changed') {
    const { from, to } = summary;
    const inA = to.a?.p ?? 0;
    const inB = to.b?.p ?? 0;
    const lead =
      percent(inA) === percent(inB)
        ? [text('The chance of '), token(to), text(' is '), value(inA, 'a'), text(' in A and '), value(inB, 'b'), text(' in B. ')]
        : [text('The chance of '), token(to), text(inB > inA ? ' rises from ' : ' falls from '), value(inA, 'a'), text(' in A to '), value(inB, 'b'), text(' in B. ')];
    return [...lead, text('A’s top guess is '), token(from), text(', '), value(from.a?.p ?? 0, 'a'), text('.')];
  }
  const { top, riser } = summary;
  const parts = [text('Both guess '), token(top), text(' first: '), value(top.a?.p ?? 0, 'a'), text(' in A and '), value(top.b?.p ?? 0, 'b'), text(' in B.')];
  if (riser === null) return parts;
  return [...parts, text(' The chance of '), token(riser), text(' rises the most, from '), value(riser.a?.p ?? 0, 'a'), text(' to '), value(riser.b?.p ?? 0, 'b'), text('.')];
}

/** The sentence as plain text: tokens as plain words, probabilities with one decimal. */
export function sentenceText(parts: readonly SentencePart[]): string {
  return parts.map((part) => (part.kind === 'text' ? part.text : part.kind === 'token' ? plainWord(part.row.piece) : percent(part.value))).join('');
}

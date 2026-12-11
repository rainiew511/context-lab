/** Comparing the runs of prompts A and B: next-token candidates by token ID, attention shares by card lineage (DESIGN.md section 8). */

import type { BucketShare } from '../engine/attention';
import type { ProbabilitiesResult, ProbabilityItem } from '../engine/messages';
import type { Bucket } from '../engine/ownership';
import { percent, plainWord } from '../viz/format';
import type { Correspondence, PageRun } from './store';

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

export interface ShareRow {
  /** A card family as "lineage:" and its lineage ID, one unpaired card as "card:" and its ID, else the bucket. */
  readonly key: string;
  /** The card's number in each run, from 1; null when the row is not that run's card. */
  readonly cardA: number | null;
  readonly cardB: number | null;
  /** How the cards correspond; null for the question, joiners and the other buckets. */
  readonly match: Correspondence | null;
  readonly bucket: Bucket | null;
  /** The share in each run; null when the row has no card in that run. */
  readonly a: number | null;
  readonly b: number | null;
}

interface CardInRun {
  readonly cardId: string;
  readonly lineageId: string;
  readonly number: number;
  readonly text: string;
}

function cardsOf(run: PageRun): CardInRun[] {
  const characters = [...run.identity.prompt];
  return run.segments
    .filter((segment) => segment.kind === 'card')
    .map((segment, index) => ({
      cardId: segment.cardId ?? '',
      lineageId: segment.lineageId ?? '',
      number: index + 1,
      text: characters.slice(segment.start, segment.end).join(''),
    }));
}

/** The buckets that are not cards, in the order the comparison lists them. */
const OTHER_BUCKETS: readonly Bucket[] = ['question', 'spacing', 'special', 'first', 'boundary', 'generated'];

/**
 * The focus tokens' attention shares, compared card by card through lineage and then bucket by bucket. A lineage
 * found more than once in either run is never paired: each of its cards gets its own row (DESIGN.md section 8).
 */
export function shareRows(
  a: { readonly run: PageRun; readonly shares: readonly BucketShare[] },
  b: { readonly run: PageRun; readonly shares: readonly BucketShare[] },
): ShareRow[] {
  const cards = { a: cardsOf(a.run), b: cardsOf(b.run) };
  const shareOf = (shares: readonly BucketShare[], bucket: string) => shares.find((share) => share.bucket === bucket)?.share ?? 0;
  const count = (list: readonly CardInRun[], lineageId: string) => list.filter((card) => card.lineageId === lineageId).length;
  const rows: ShareRow[] = [];
  for (const card of cards.a) {
    const inA = count(cards.a, card.lineageId);
    const inB = count(cards.b, card.lineageId);
    const share = shareOf(a.shares, `card:${card.cardId}`);
    if (inA > 1 || inB > 1) {
      rows.push({ key: `card:${card.cardId}`, cardA: card.number, cardB: null, match: 'ambiguous', bucket: null, a: share, b: null });
    } else if (inB === 0) {
      rows.push({ key: `card:${card.cardId}`, cardA: card.number, cardB: null, match: 'only-in-a', bucket: null, a: share, b: null });
    } else {
      const partner = cards.b.find((candidate) => candidate.lineageId === card.lineageId) as CardInRun;
      rows.push({
        key: `lineage:${card.lineageId}`,
        cardA: card.number,
        cardB: partner.number,
        match: partner.text === card.text ? 'matched' : 'edited',
        bucket: null,
        a: share,
        b: shareOf(b.shares, `card:${partner.cardId}`),
      });
    }
  }
  for (const card of cards.b) {
    const inA = count(cards.a, card.lineageId);
    const inB = count(cards.b, card.lineageId);
    if (inA === 1 && inB === 1) continue;
    rows.push({
      key: `card:${card.cardId}`,
      cardA: null,
      cardB: card.number,
      match: inA > 1 || inB > 1 ? 'ambiguous' : 'only-in-b',
      bucket: null,
      a: null,
      b: shareOf(b.shares, `card:${card.cardId}`),
    });
  }
  for (const bucket of OTHER_BUCKETS) {
    const present = [...a.shares, ...b.shares].some((share) => share.bucket === bucket);
    if (present) rows.push({ key: bucket, cardA: null, cardB: null, match: null, bucket, a: shareOf(a.shares, bucket), b: shareOf(b.shares, bucket) });
  }
  return rows;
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

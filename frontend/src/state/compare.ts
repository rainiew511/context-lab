/** Comparing the runs of prompts A and B: next-token candidates by token ID, attention shares by card lineage (DESIGN.md section 8). */

import type { BucketShare } from '../engine/attention';
import type { ProbabilitiesResult, ProbabilityItem } from '../engine/messages';
import type { Bucket } from '../engine/ownership';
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
const OTHER_BUCKETS: readonly Bucket[] = ['question', 'spacing', 'special', 'boundary', 'generated'];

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

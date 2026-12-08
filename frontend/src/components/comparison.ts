import { useMemo } from 'react';
import { candidateRows, candidateUnion, type CandidateRow } from '../state/compare';
import { isShownRunOutdated, probabilitiesKey, shownRun, type Fetched, type PageRun } from '../state/store';
import { usePage } from '../state/usePage';
import { useLastShown } from './Fetched';

/** A's and B's shown runs, with every candidate's exact probability and rank in both (DESIGN.md section 8). */
export interface Comparison {
  readonly a: PageRun;
  readonly b: PageRun;
  readonly outdatedA: boolean;
  readonly outdatedB: boolean;
  /** The candidates, the most probable in either run first; while new ones load, the last ones shown, marked stale; none after a failed read. */
  readonly rows: readonly CandidateRow[] | null;
  readonly stale: boolean;
  /** The rows shown belong to an earlier pair of runs: they are dimmed at once and labeled, never shown as current. */
  readonly fromBefore: boolean;
  /** A failed read of either run's probabilities; only the failure shows then. */
  readonly failed: Fetched<unknown> | null;
  /** How A's and B's generated tokens differ, when they do, since their guesses then follow different text; null when they match. */
  readonly mismatch: string | null;
}

/** "1 generated token", "3 generated tokens". */
const generated = (count: number) => `${count} generated ${count === 1 ? 'token' : 'tokens'}`;

/** Why A's and B's next-token guesses follow different text: their generated tokens differ (DESIGN.md section 8); null when they match. */
export function continuationMismatch(a: PageRun, b: PageRun): string | null {
  const idsA = a.identity.continuationIds;
  const idsB = b.identity.continuationIds;
  if (idsA.length === idsB.length && idsA.every((id, index) => id === idsB[index])) return null;
  const why =
    idsA.length === idsB.length
      ? 'A and B generated different tokens'
      : idsA.length === 0
        ? `B has ${generated(idsB.length)} and A has none`
        : idsB.length === 0
          ? `A has ${generated(idsA.length)} and B has none`
          : `A has ${generated(idsA.length)} and B has ${idsB.length}`;
  return `${why}, so A and B guess the next token after different text.`;
}

/** The comparison of the runs A and B show; null unless both have a run of the same model. */
export function useComparison(): Comparison | null {
  const a = usePage((state) => shownRun(state, 'A'));
  const b = usePage((state) => shownRun(state, 'B'));
  const outdatedA = usePage((state) => isShownRunOutdated(state, 'A'));
  const outdatedB = usePage((state) => isShownRunOutdated(state, 'B'));
  const comparable = a !== null && b !== null && a.identity.model === b.identity.model;
  const ids = useMemo(() => (a === null || b === null ? null : candidateUnion(a.result.next.top, b.result.next.top)), [a, b]);
  const aEntry = usePage((state) => (a === null || ids === null ? null : (state.fetched.probabilities[probabilitiesKey(a.runId, ids)] ?? null)));
  const bEntry = usePage((state) => (b === null || ids === null ? null : (state.fetched.probabilities[probabilitiesKey(b.runId, ids)] ?? null)));
  const fresh = useMemo(
    () => (ids !== null && aEntry?.status === 'ready' && bEntry?.status === 'ready' ? candidateRows(ids, aEntry.result, bEntry.result) : null),
    [ids, aEntry, bEntry],
  );
  const kept = useLastShown(comparable ? fresh : null, a === null || b === null ? '' : `${a.runId}|${b.runId}`);
  if (!comparable) return null;
  const failed = aEntry?.status === 'failed' ? aEntry : bEntry?.status === 'failed' ? bEntry : null;
  return {
    a,
    b,
    outdatedA,
    outdatedB,
    rows: failed === null ? kept.value : null,
    stale: kept.stale,
    fromBefore: kept.fromBefore,
    failed,
    mismatch: continuationMismatch(a, b),
  };
}

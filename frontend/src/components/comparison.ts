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
  /** The candidates, the most probable in either run first; while new ones load, the last ones shown, marked stale. */
  readonly rows: readonly CandidateRow[] | null;
  readonly stale: boolean;
  /** A failed read of either run's probabilities. */
  readonly failed: Fetched<unknown> | null;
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
  const { value: rows, stale } = useLastShown(comparable ? fresh : null);
  if (!comparable) return null;
  const failed = aEntry?.status === 'failed' ? aEntry : bEntry?.status === 'failed' ? bEntry : null;
  return { a, b, outdatedA, outdatedB, rows, stale, failed };
}

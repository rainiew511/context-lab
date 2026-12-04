import { useRef, type ReactNode } from 'react';
import type { Fetched } from '../state/store';

/** The latest result that was ready for this run, kept while a newer one loads, so the view glides instead of flashing. */
export function useLatestReady<Result>(entry: Fetched<Result> | null, runId: string): Result | null {
  const latest = useRef<{ readonly runId: string; readonly result: Result } | null>(null);
  if (entry?.status === 'ready') latest.current = { runId, result: entry.result };
  return latest.current?.runId === runId ? latest.current.result : null;
}

/**
 * The value, or while it is null, the last value that was not, marked stale: a view keeps its old picture, dimmed,
 * while a new one loads, and then slides to it.
 */
export function useLastShown<Value>(value: Value | null): { readonly value: Value | null; readonly stale: boolean } {
  const last = useRef<Value | null>(null);
  if (value !== null) last.current = value;
  return { value: value ?? last.current, stale: value === null && last.current !== null };
}

/** The result, or a note while it loads, or why it failed. */
export function Shown<Result>({
  entry,
  result,
  what,
  children,
}: {
  readonly entry: Fetched<Result> | null;
  readonly result: Result | null;
  readonly what: string;
  readonly children: (result: Result) => ReactNode;
}) {
  if (entry?.status === 'failed' && (entry.code === 'recorded-only' || entry.code === 'past-result')) return <p className="note">{entry.message}</p>;
  if (entry?.status === 'failed') {
    const message = entry.code === 'run-dropped' ? 'This run is no longer in the engine’s memory. Run the prompt again to see it.' : entry.message;
    return <p className="error">{`Couldn’t get the ${what}: ${message}`}</p>;
  }
  if (result !== null) return children(result);
  return <p className="note">Getting the {what}…</p>;
}

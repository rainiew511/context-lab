import { useEffect, useLayoutEffect, useRef, useState, type ReactNode, type RefObject } from 'react';
import type { Fetched } from '../state/store';

/** How long a picture can wait for its new numbers before it is dimmed and says it is updating, in milliseconds. */
export const DIM_AFTER_MILLISECONDS = 200;

/**
 * A lazy read of the run: the one for the shown parameters once it is ready. While that one loads, the run's last
 * ready read, marked stale, so the view keeps its old picture and labels it with that read's own token and head
 * (DESIGN.md section 6). After a failed read, nothing, so the view shows the failure instead.
 */
export function useKeptRead<Result>(entry: Fetched<Result> | null, runId: string): { readonly result: Result | null; readonly stale: boolean } {
  const latest = useRef<{ readonly runId: string; readonly result: Result } | null>(null);
  if (entry?.status === 'ready') {
    latest.current = { runId, result: entry.result };
    return { result: entry.result, stale: false };
  }
  if (entry?.status === 'failed' || latest.current === null || latest.current.runId !== runId) return { result: null, stale: false };
  return { result: latest.current.result, stale: true };
}

/**
 * While steady is true, the element keeps at least the height it had just before, so a preview that shows less, such
 * as a recording's note in place of the share bars, doesn't move what is under the pointer (DESIGN.md section 3, goal 5).
 */
export function useSteadyHeight(element: RefObject<HTMLElement | null>, steady: boolean): void {
  const height = useRef<number | null>(null);
  useLayoutEffect(() => {
    const node = element.current;
    if (node === null) return;
    if (steady) {
      if (height.current !== null) node.style.minHeight = `${height.current}px`;
      return;
    }
    node.style.minHeight = '';
    height.current = node.getBoundingClientRect().height;
    const observer = new ResizeObserver(() => {
      height.current = node.getBoundingClientRect().height;
    });
    observer.observe(node);
    return () => observer.disconnect();
  });
}

/** True once the flag has stayed true for this many milliseconds, so a short wait doesn't flash. */
export function useLasting(flag: boolean, milliseconds = DIM_AFTER_MILLISECONDS): boolean {
  const [lasting, setLasting] = useState(false);
  useEffect(() => {
    if (!flag) {
      setLasting(false);
      return;
    }
    const timer = setTimeout(() => setLasting(true), milliseconds);
    return () => clearTimeout(timer);
  }, [flag, milliseconds]);
  return flag && lasting;
}

/** A value a view showed, with the key it belonged to, such as a pair of runs. */
export interface KeptValue<Value> {
  readonly key: string;
  readonly value: Value;
}

/** What a view shows: the value, or while it is null, the kept one, marked stale, and fromBefore when it belongs to another key. */
export interface ShownValue<Value> {
  readonly value: Value | null;
  readonly stale: boolean;
  readonly fromBefore: boolean;
}

/** What to show for this render, and what to keep for the next one (DESIGN.md section 6). */
export function nextShown<Value>(kept: KeptValue<Value> | null, value: Value | null, key: string): { readonly kept: KeptValue<Value> | null; readonly shown: ShownValue<Value> } {
  if (value !== null) return { kept: { key, value }, shown: { value, stale: false, fromBefore: false } };
  if (kept === null) return { kept, shown: { value: null, stale: false, fromBefore: false } };
  return { kept, shown: { value: kept.value, stale: true, fromBefore: kept.key !== key } };
}

/**
 * The value, or while it is null, the last value that was not, marked stale: a view keeps its old picture while a new
 * one loads, and then slides to it. The key names what the value belongs to, such as a pair of runs; a kept value of
 * an earlier key is marked fromBefore, so the view dims it at once and says it is updating (DESIGN.md section 6).
 */
export function useLastShown<Value>(value: Value | null, key: string): ShownValue<Value> {
  const last = useRef<KeptValue<Value> | null>(null);
  const { kept, shown } = nextShown(last.current, value, key);
  last.current = kept;
  return shown;
}

/** The result, or a note while it loads, or why it failed. */
export function Shown<Result>({
  entry,
  result,
  what,
  children,
}: {
  readonly entry: Fetched<unknown> | null;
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

import type { KeyboardEvent } from 'react';

/** Event handler props ("on…") of each set, merged so that every set's handler for the same event runs, in order; other props are left out. */
export function mergeHandlers<Props extends object>(...sets: readonly Props[]): Props {
  const merged: Record<string, (event: unknown) => void> = {};
  for (const set of sets) {
    for (const [name, value] of Object.entries(set)) {
      if (!name.startsWith('on') || typeof value !== 'function') continue;
      const handler = value as (event: unknown) => void;
      const before = merged[name];
      merged[name] =
        before === undefined
          ? handler
          : (event) => {
              before(event);
              handler(event);
            };
    }
  }
  return merged as Props;
}

/**
 * Moves keyboard focus to the next or previous focusable item in the element with ArrowRight or ArrowLeft, so a long
 * list of chips or slices is one stop for Tab.
 */
export function moveFocusAlong(event: KeyboardEvent<HTMLElement>, selector: string): void {
  if (event.key !== 'ArrowRight' && event.key !== 'ArrowLeft') return;
  const items = [...event.currentTarget.querySelectorAll<HTMLElement>(selector)];
  const index = items.findIndex((item) => item === document.activeElement);
  if (index < 0) return;
  const next = items[Math.min(Math.max(index + (event.key === 'ArrowRight' ? 1 : -1), 0), items.length - 1)];
  if (next === undefined) return;
  event.preventDefault();
  next.focus();
}

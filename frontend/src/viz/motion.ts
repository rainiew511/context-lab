import { flushSync } from 'react-dom';

/** Runs a state change as a view transition, so the panels glide to their new places; it just runs without support or with reduced motion. */
export function withViewTransition(change: () => void): void {
  if (typeof document.startViewTransition !== 'function' || window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
    change();
    return;
  }
  document.startViewTransition(() => flushSync(change));
}

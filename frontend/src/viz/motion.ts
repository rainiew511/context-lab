import { useEffect, useLayoutEffect, useRef, useState, type RefObject } from 'react';
import { flushSync } from 'react-dom';

/** How long numbers count and list items slide to their new places, in milliseconds. */
export const MOTION_MILLISECONDS = 500;
const EASING = 'cubic-bezier(0.2, 0.7, 0.2, 1)';

export function prefersReducedMotion(): boolean {
  return window.matchMedia('(prefers-reduced-motion: reduce)').matches;
}

/** Runs a state change as a view transition, so the panels glide to their new places; it just runs without support or with reduced motion. */
export function withViewTransition(change: () => void): void {
  if (typeof document.startViewTransition !== 'function' || prefersReducedMotion()) {
    change();
    return;
  }
  document.startViewTransition(() => flushSync(change));
}

/** The number to show: it counts from the value shown before to the new one over MOTION_MILLISECONDS, or jumps with reduced motion. */
export function useCountingNumber(target: number): number {
  const [shown, setShown] = useState(target);
  const shownNow = useRef(target);
  useEffect(() => {
    const from = shownNow.current;
    if (from === target || prefersReducedMotion() || !Number.isFinite(from) || !Number.isFinite(target)) {
      shownNow.current = target;
      setShown(target);
      return;
    }
    const start = performance.now();
    let frame = requestAnimationFrame(function step(now) {
      const progress = Math.min(1, (now - start) / MOTION_MILLISECONDS);
      const value = progress === 1 ? target : from + (target - from) * (1 - (1 - progress) ** 3);
      shownNow.current = value;
      setShown(value);
      if (progress < 1) frame = requestAnimationFrame(step);
    });
    return () => cancelAnimationFrame(frame);
  }, [target]);
  return shown;
}

/**
 * Slides the container's children that have a data-flip-key from where they were to where they are now, each time
 * the dependency changes; a new child fades in. Nothing moves with reduced motion.
 */
export function useFlipList(container: RefObject<HTMLElement | null>, dependency: unknown): void {
  const places = useRef(new Map<string, number>());
  const running = useRef(new Map<string, Animation>());
  useLayoutEffect(() => {
    const element = container.current;
    if (element === null) return;
    const reduced = prefersReducedMotion();
    const children = [...element.querySelectorAll<HTMLElement>(':scope > [data-flip-key]')];
    for (const animation of running.current.values()) animation.cancel();
    running.current.clear();
    const origin = element.getBoundingClientRect().top;
    const next = new Map<string, number>();
    for (const child of children) {
      const key = child.dataset.flipKey ?? '';
      const top = child.getBoundingClientRect().top - origin;
      next.set(key, top);
      const before = places.current.get(key);
      if (reduced || places.current.size === 0) continue;
      if (before === undefined) {
        running.current.set(key, child.animate([{ opacity: 0 }, { opacity: 1 }], { duration: 320, easing: 'ease-out' }));
      } else if (Math.abs(before - top) > 0.5) {
        running.current.set(key, child.animate([{ transform: `translateY(${before - top}px)` }, { transform: 'none' }], { duration: MOTION_MILLISECONDS, easing: EASING }));
      }
    }
    places.current = next;
  }, [container, dependency]);
}

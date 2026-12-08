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
 * Numbers that slide to new targets over MOTION_MILLISECONDS, each key on its own: a key shown before slides from where
 * it was, and a new key from where start puts it. They show their targets at once on the first render and, from the
 * render that brings them, with reduced motion.
 */
export function useTweened<Key>(
  targets: ReadonlyMap<Key, readonly number[]>,
  start: (target: readonly number[]) => readonly number[],
): ReadonlyMap<Key, readonly number[]> {
  const [shown, setShown] = useState(targets);
  const shownNow = useRef(targets);
  useEffect(() => {
    const from = shownNow.current;
    const unchanged = from.size === targets.size && [...targets].every(([key, target]) => from.get(key)?.every((value, index) => value === target[index]) === true);
    if (unchanged || prefersReducedMotion()) {
      shownNow.current = targets;
      setShown(targets);
      return;
    }
    const origins = new Map([...targets].map(([key, target]) => [key, from.get(key) ?? start(target)] as const));
    const begin = performance.now();
    let frame = requestAnimationFrame(function step(now) {
      const progress = Math.min(1, (now - begin) / MOTION_MILLISECONDS);
      const eased = 1 - (1 - progress) ** 3;
      const values =
        progress === 1
          ? targets
          : new Map(
              [...targets].map(([key, target]) => {
                const origin = origins.get(key) ?? target;
                return [key, target.map((value, index) => (origin[index] ?? value) + (value - (origin[index] ?? value)) * eased)] as const;
              }),
            );
      shownNow.current = values;
      setShown(values);
      if (progress < 1) frame = requestAnimationFrame(step);
    });
    return () => cancelAnimationFrame(frame);
  }, [targets]);
  if (prefersReducedMotion()) return targets;
  if ([...targets.keys()].every((key) => shown.has(key))) return shown;
  return new Map([...targets].map(([key, target]) => [key, shown.get(key) ?? start(target)] as const));
}

/**
 * Slides the container's children that have a data-flip-key from where they were to where they are now, each time
 * the dependency changes; a new child fades in. Nothing moves with reduced motion.
 */
/** Each sliding row's animation, so a finished one leaves alone a row that has started another. */
const sliding = new WeakMap<HTMLElement, Animation>();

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
        const animation = child.animate([{ transform: `translateY(${before - top}px)` }, { transform: 'none' }], { duration: MOTION_MILLISECONDS, easing: EASING });
        child.dataset.sliding = before > top ? 'up' : 'down';
        sliding.set(child, animation);
        const done = () => {
          if (sliding.get(child) !== animation) return;
          sliding.delete(child);
          delete child.dataset.sliding;
        };
        animation.addEventListener('finish', done);
        animation.addEventListener('cancel', done);
        running.current.set(key, animation);
      }
    }
    places.current = next;
  }, [container, dependency]);
}

import { describe, expect, it } from 'vitest';
import { mergeHandlers } from './handlers';

describe('mergeHandlers', () => {
  it("runs every set's handler for the same event in order, and leaves out props that aren't handlers", () => {
    const calls: string[] = [];
    const merged = mergeHandlers<Record<string, unknown>>(
      { onPointerEnter: () => calls.push('first enter'), title: 'left out' },
      { onPointerEnter: () => calls.push('second enter'), onFocus: () => calls.push('focus') },
    );
    expect(Object.keys(merged).sort()).toEqual(['onFocus', 'onPointerEnter']);
    (merged.onPointerEnter as () => void)();
    (merged.onFocus as () => void)();
    expect(calls).toEqual(['first enter', 'second enter', 'focus']);
  });
});

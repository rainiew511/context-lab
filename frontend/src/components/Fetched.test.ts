import { describe, expect, it } from 'vitest';
import { nextShown } from './Fetched';

describe('nextShown (DESIGN.md section 6)', () => {
  it('shows a new value, keeps it while the next one loads, and marks a kept value of an earlier key', () => {
    const first = nextShown<string>(null, 'rows of r_1 and r_2', 'r_1|r_2');
    expect(first.shown).toEqual({ value: 'rows of r_1 and r_2', stale: false, fromBefore: false });
    const sameRuns = nextShown(first.kept, null, 'r_1|r_2');
    expect(sameRuns.shown).toEqual({ value: 'rows of r_1 and r_2', stale: true, fromBefore: false });
    const newRuns = nextShown(sameRuns.kept, null, 'r_3|r_4');
    expect(newRuns.shown).toEqual({ value: 'rows of r_1 and r_2', stale: true, fromBefore: true });
    expect(nextShown(newRuns.kept, 'rows of r_3 and r_4', 'r_3|r_4').shown).toEqual({ value: 'rows of r_3 and r_4', stale: false, fromBefore: false });
  });

  it('shows nothing before any value arrived', () => {
    expect(nextShown<string>(null, null, 'r_1|r_2').shown).toEqual({ value: null, stale: false, fromBefore: false });
  });
});

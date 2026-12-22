import { describe, expect, it } from 'vitest';
import {
  EVERYTHING_ON,
  canonicalSwitchedOff,
  isEverythingOn,
  sameSwitchedOff,
  switchInputs,
  switchedOffProblem,
  withHead,
  withLayer,
} from './switches';

describe('switched-off parts (DESIGN.md sections 11 and 14)', () => {
  it('sorts heads and layers, drops repeats, and leaves out the heads of a layer that is off', () => {
    const canonical = canonicalSwitchedOff({
      heads: [{ layer: 10, head: 7 }, { layer: 2, head: 5 }, { layer: 10, head: 7 }, { layer: 2, head: 1 }, { layer: 11, head: 0 }],
      layers: [11, 4, 11],
    });
    expect(canonical).toEqual({ heads: [{ layer: 2, head: 1 }, { layer: 2, head: 5 }, { layer: 10, head: 7 }], layers: [4, 11] });
  });

  it('compares sets of parts in any order', () => {
    expect(sameSwitchedOff({ heads: [{ layer: 1, head: 2 }, { layer: 0, head: 3 }], layers: [5] }, { heads: [{ layer: 0, head: 3 }, { layer: 1, head: 2 }], layers: [5] })).toBe(true);
    expect(sameSwitchedOff({ heads: [{ layer: 1, head: 2 }], layers: [] }, { heads: [{ layer: 1, head: 3 }], layers: [] })).toBe(false);
    expect(sameSwitchedOff({ heads: [], layers: [5] }, EVERYTHING_ON)).toBe(false);
    expect(isEverythingOn(EVERYTHING_ON)).toBe(true);
    expect(isEverythingOn({ heads: [], layers: [0] })).toBe(false);
  });

  it("refuses parts outside the model, or a value that doesn't list heads and layers", () => {
    expect(switchedOffProblem({ heads: [{ layer: 11, head: 11 }], layers: [0, 11] }, 12, 12)).toBeNull();
    expect(switchedOffProblem({ heads: [], layers: [12] }, 12, 12)).toBe('a layer that is off must be from 0 to 11');
    expect(switchedOffProblem({ heads: [], layers: [1.5] }, 12, 12)).toBe('a layer that is off must be from 0 to 11');
    expect(switchedOffProblem({ heads: [{ layer: 0, head: 12 }], layers: [] }, 12, 12)).toBe('a head that is off is wrong: the head must be from 0 to 11');
    expect(switchedOffProblem({ heads: [] }, 12, 12)).toBe('switchedOff must list the heads and the layers that are off');
    expect(switchedOffProblem(null, 12, 12)).toBe('switchedOff must list the heads and the layers that are off');
  });

  it('switches one head off and back on, and leaves a head alone while its layer is off', () => {
    const one = withHead(EVERYTHING_ON, { layer: 10, head: 7 }, true);
    expect(one).toEqual({ heads: [{ layer: 10, head: 7 }], layers: [] });
    expect(withHead(one, { layer: 10, head: 7 }, false)).toEqual(EVERYTHING_ON);
    const layerOff = { heads: [], layers: [3] };
    expect(withHead(layerOff, { layer: 3, head: 1 }, false)).toBe(layerOff);
  });

  it("switches a whole layer off, which takes its heads with it, and back on with all of its heads", () => {
    const heads = { heads: [{ layer: 3, head: 1 }, { layer: 5, head: 0 }], layers: [] };
    const layerOff = withLayer(heads, 3, true);
    expect(layerOff).toEqual({ heads: [{ layer: 5, head: 0 }], layers: [3] });
    expect(withLayer(layerOff, 3, false)).toEqual({ heads: [{ layer: 5, head: 0 }], layers: [] });
  });

  it('makes the model file inputs: 1 for every part that is on, 0 for the parts that are off', () => {
    const { headSwitches, attentionSwitches, feedForwardSwitches } = switchInputs({ heads: [{ layer: 1, head: 2 }], layers: [0] }, 2, 3);
    expect(Array.from(headSwitches)).toEqual([1, 1, 1, 1, 1, 0]);
    expect(Array.from(attentionSwitches)).toEqual([0, 1]);
    expect(Array.from(feedForwardSwitches)).toEqual([0, 1]);
    expect(Array.from(switchInputs(EVERYTHING_ON, 2, 3).headSwitches)).toEqual([1, 1, 1, 1, 1, 1]);
  });
});

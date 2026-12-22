/** The parts of a model switched off for a run, and the model file's switch inputs (DESIGN.md sections 10, 11 and 14). */

import { selectionProblem, type HeadSelection } from './attention';

/** The model file's inputs, in the order the export wrote them. */
export const INPUT_NAMES: readonly string[] = ['input_ids', 'head_switches', 'attention_switches', 'feed_forward_switches'];

/** The heads and the whole layers that are off. */
export interface SwitchedOff {
  /** Sorted by layer and then head, without repeats; a head in a layer that is off is left out. */
  readonly heads: readonly HeadSelection[];
  /** Sorted, without repeats. */
  readonly layers: readonly number[];
}

export const EVERYTHING_ON: SwitchedOff = { heads: [], layers: [] };

export function isEverythingOn(switchedOff: SwitchedOff): boolean {
  return switchedOff.heads.length === 0 && switchedOff.layers.length === 0;
}

/** The same parts, sorted and without repeats, leaving out the heads of a layer that is off. */
export function canonicalSwitchedOff(switchedOff: SwitchedOff): SwitchedOff {
  const layers = [...new Set(switchedOff.layers)].sort((first, second) => first - second);
  const heads = new Map<string, HeadSelection>();
  for (const { layer, head } of switchedOff.heads) if (!layers.includes(layer)) heads.set(`${layer}.${head}`, { layer, head });
  return { heads: [...heads.values()].sort((first, second) => first.layer - second.layer || first.head - second.head), layers };
}

export function sameSwitchedOff(first: SwitchedOff, second: SwitchedOff): boolean {
  const [one, other] = [canonicalSwitchedOff(first), canonicalSwitchedOff(second)];
  return (
    one.layers.length === other.layers.length &&
    one.layers.every((layer, index) => layer === other.layers[index]) &&
    one.heads.length === other.heads.length &&
    one.heads.every(({ layer, head }, index) => layer === other.heads[index]?.layer && head === other.heads[index]?.head)
  );
}

/** Why the value can't say which parts of a model with this many layers and heads are off, or null. */
export function switchedOffProblem(value: unknown, layers: number, heads: number): string | null {
  const { heads: offHeads, layers: offLayers } = (typeof value === 'object' && value !== null ? value : {}) as { heads?: unknown; layers?: unknown };
  if (!Array.isArray(offHeads) || !Array.isArray(offLayers)) return 'switchedOff must list the heads and the layers that are off';
  for (const layer of offLayers) {
    if (!Number.isInteger(layer) || layer < 0 || layer >= layers) return `a layer that is off must be from 0 to ${layers - 1}`;
  }
  for (const selection of offHeads) {
    const problem = selectionProblem(selection as HeadSelection, layers, heads);
    if (problem !== null) return `a head that is off is wrong: ${problem}`;
  }
  return null;
}

/** The parts with one head switched off or back on; a head in a layer that is off stays off with its layer. */
export function withHead(switchedOff: SwitchedOff, selection: HeadSelection, off: boolean): SwitchedOff {
  if (switchedOff.layers.includes(selection.layer)) return switchedOff;
  const others = switchedOff.heads.filter(({ layer, head }) => layer !== selection.layer || head !== selection.head);
  return canonicalSwitchedOff({ heads: off ? [...others, selection] : others, layers: switchedOff.layers });
}

/**
 * The parts with one whole layer switched off or back on. Switching a layer off drops its heads from the list, since
 * they are off with it, so switching it back on turns all of them on.
 */
export function withLayer(switchedOff: SwitchedOff, layer: number, off: boolean): SwitchedOff {
  const others = switchedOff.layers.filter((other) => other !== layer);
  return canonicalSwitchedOff({ heads: switchedOff.heads, layers: off ? [...others, layer] : others });
}

/** The model file's switch inputs: 1 for each part that is on and 0 for each part that is off. */
export function switchInputs(
  switchedOff: SwitchedOff,
  layers: number,
  heads: number,
): { readonly headSwitches: Float32Array; readonly attentionSwitches: Float32Array; readonly feedForwardSwitches: Float32Array } {
  const headSwitches = new Float32Array(layers * heads).fill(1);
  const attentionSwitches = new Float32Array(layers).fill(1);
  const feedForwardSwitches = new Float32Array(layers).fill(1);
  for (const { layer, head } of switchedOff.heads) headSwitches[layer * heads + head] = 0;
  for (const layer of switchedOff.layers) {
    attentionSwitches[layer] = 0;
    feedForwardSwitches[layer] = 0;
  }
  return { headSwitches, attentionSwitches, feedForwardSwitches };
}

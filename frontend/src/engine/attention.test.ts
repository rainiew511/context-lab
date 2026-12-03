import { describe, expect, it } from 'vitest';
import { THUMBNAIL_SIZE, attentionMatrix, attentionRow, bucketShares, headThumbnails, selectionProblem, type HeadSelection } from './attention';
import type { Bucket } from './ownership';

type AttentionValue = (layer: number, head: number, row: number, column: number) => number;

/** Each layer's attention laid out [head, row, column], with every value from `value`. */
function makeAttention(layers: number, heads: number, tokens: number, value: AttentionValue): Float32Array[] {
  return Array.from({ length: layers }, (_, layer) => {
    const data = new Float32Array(heads * tokens * tokens);
    for (let head = 0; head < heads; head++) {
      for (let row = 0; row < tokens; row++) {
        for (let column = 0; column < tokens; column++) data[(head * tokens + row) * tokens + column] = value(layer, head, row, column);
      }
    }
    return data;
  });
}

/** Causal attention spread evenly over the tokens up to the row. */
const even: AttentionValue = (_layer, _head, row, column) => (column <= row ? 1 / (row + 1) : 0);

/** Causal attention that differs by layer and head, each row summing to 1. */
const varied: AttentionValue = (layer, head, row, column) => {
  if (column > row) return 0;
  const weight = (index: number) => 1 + layer + 2 * head + index;
  let total = 0;
  for (let index = 0; index <= row; index++) total += weight(index);
  return weight(column) / total;
};

/** The value as the float32 attention holds it. */
const stored = (layer: number, head: number, row: number, column: number) => Math.fround(varied(layer, head, row, column));

describe('selectionProblem', () => {
  it('accepts a head, a layer or every head, within the model', () => {
    const selections: HeadSelection[] = ['all', { layer: 0 }, { layer: 11 }, { layer: 11, head: 11 }];
    for (const selection of selections) expect(selectionProblem(selection, 12, 12)).toBeNull();
  });

  it('names the problem with a layer or head outside the model', () => {
    expect(selectionProblem({ layer: 12 }, 12, 12)).toBe('the layer must be from 0 to 11');
    expect(selectionProblem({ layer: -1, head: 0 }, 12, 12)).toBe('the layer must be from 0 to 11');
    expect(selectionProblem({ layer: 1.5 }, 12, 12)).toBe('the layer must be from 0 to 11');
    expect(selectionProblem({ layer: 0, head: 12 }, 12, 12)).toBe('the head must be from 0 to 11');
    for (const selection of ['every', null]) {
      expect(selectionProblem(selection as unknown as HeadSelection, 12, 12)).toBe('the selection must be a layer, a layer and a head, or "all"');
    }
  });
});

describe('attentionRow', () => {
  const [layers, heads, tokens] = [3, 4, 5];
  const attention = makeAttention(layers, heads, tokens, varied);
  /** The float32 mean of the heads' rows, added in the same order as attentionRow adds them. */
  const meanRow = (chosen: ReadonlyArray<readonly [number, number]>, row: number) =>
    Array.from({ length: tokens }, (_, column) => Math.fround(chosen.reduce((sum, [layer, head]) => sum + stored(layer, head, row, column), 0) / chosen.length));
  const headsOf = (layer: number) => Array.from({ length: heads }, (_, head) => [layer, head] as const);

  it("gives one head's row at the position", () => {
    expect(Array.from(attentionRow(attention, heads, tokens, { layer: 1, head: 2 }, 3))).toEqual(
      Array.from({ length: tokens }, (_, column) => stored(1, 2, 3, column)),
    );
  });

  it("averages a layer's heads, or every head of every layer, at the position", () => {
    expect(Array.from(attentionRow(attention, heads, tokens, { layer: 2 }, 4))).toEqual(meanRow(headsOf(2), 4));
    const everyHead = Array.from({ length: layers }, (_, layer) => headsOf(layer)).flat();
    expect(Array.from(attentionRow(attention, heads, tokens, 'all', 4))).toEqual(meanRow(everyHead, 4));
  });

  it('gives rows that sum to 1, for a head and for the means', () => {
    const selections: HeadSelection[] = [{ layer: 2, head: 3 }, { layer: 0 }, 'all'];
    for (const selection of selections) {
      const row = attentionRow(attention, heads, tokens, selection, 4);
      expect(row.reduce((sum, value) => sum + value, 0)).toBeCloseTo(1, 6);
    }
  });
});

describe('attentionMatrix', () => {
  it("gives one head's matrix, [row, column], as a copy", () => {
    const attention = makeAttention(2, 3, 4, varied);
    const matrix = attentionMatrix(attention, 4, 1, 2);
    expect(Array.from(matrix)).toEqual(Array.from({ length: 16 }, (_, index) => stored(1, 2, Math.floor(index / 4), index % 4)));
    matrix.fill(0);
    expect(attention[1]?.[(2 * 4 + 3) * 4]).toBe(stored(1, 2, 3, 0));
  });
});

describe('bucketShares', () => {
  it('adds up each bucket in the order the buckets first appear, with card lineages', () => {
    const buckets: Bucket[] = ['special', 'card:c1', 'card:c1', 'spacing', 'card:c2', 'question', 'boundary', 'card:c1', 'generated'];
    const row = [0.25, 0.125, 0.0625, 0.03125, 0.25, 0.125, 0.0625, 0.0625, 0.03125];
    const lineages = new Map([
      ['c1', 'l1'],
      ['c2', 'l2'],
    ]);
    expect(bucketShares(row, buckets.map((bucket) => ({ bucket })), lineages)).toEqual([
      { bucket: 'special', share: 0.25 },
      { bucket: 'card:c1', lineageId: 'l1', share: 0.25 },
      { bucket: 'spacing', share: 0.03125 },
      { bucket: 'card:c2', lineageId: 'l2', share: 0.25 },
      { bucket: 'question', share: 0.125 },
      { bucket: 'boundary', share: 0.0625 },
      { bucket: 'generated', share: 0.03125 },
    ]);
  });

  it('leaves out the lineage of a card the run has no lineage for', () => {
    expect(bucketShares([1], [{ bucket: 'card:c9' }], new Map())).toStrictEqual([{ bucket: 'card:c9', share: 1 }]);
  });
});

describe('headThumbnails', () => {
  it('keeps one cell per pair of tokens up to 64 tokens, each round(255 × √attention), in layer and then head order', () => {
    const [layers, heads, tokens] = [2, 3, 5];
    const { size, data } = headThumbnails(makeAttention(layers, heads, tokens, varied), heads, tokens);
    const expected: number[] = [];
    for (let layer = 0; layer < layers; layer++) {
      for (let head = 0; head < heads; head++) {
        for (let row = 0; row < tokens; row++) {
          for (let column = 0; column < tokens; column++) expected.push(Math.round(255 * Math.sqrt(stored(layer, head, row, column))));
        }
      }
    }
    expect(size).toBe(tokens);
    expect(Array.from(data)).toEqual(expected);
  });

  it('averages blocks of tokens into 64 × 64 cells for longer sequences', () => {
    const tokens = 130;
    const { size, data } = headThumbnails(makeAttention(1, 1, tokens, even), 1, tokens);
    expect([THUMBNAIL_SIZE, size, data.length]).toEqual([64, 64, 64 * 64]);
    // The first block is rows 0 to 1 and columns 0 to 1: 1, 0, 1/2 and 1/2.
    expect(data[0]).toBe(Math.round(255 * Math.sqrt(2 / 4)));
    expect(data[63]).toBe(0);
    // The last block is rows 127 to 129 and columns 127 to 129.
    const lastBlock = Math.fround(1 / 128) + 2 * Math.fround(1 / 129) + 3 * Math.fround(1 / 130);
    expect(data[64 * 64 - 1]).toBe(Math.round(255 * Math.sqrt(lastBlock / 9)));
  });

  it('covers every token: constant attention gives the same value in every cell', () => {
    const tokens = 130;
    const { data } = headThumbnails(makeAttention(1, 1, tokens, () => 0.25), 1, tokens);
    expect(new Set(data)).toEqual(new Set([Math.round(255 * 0.5)]));
  });
});

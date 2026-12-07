import { describe, expect, it } from 'vitest';
import { THUMBNAIL_SIZE, allHeadRows, attentionMatrix, attentionRow, bucketShares, headThumbnails, selectionProblem, type HeadSelection } from './attention';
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
  it('accepts one head of the model', () => {
    for (const selection of [
      { layer: 0, head: 0 },
      { layer: 11, head: 11 },
    ]) {
      expect(selectionProblem(selection, 12, 12)).toBeNull();
    }
  });

  it('names the problem with a layer or head outside the model, and refuses averages over heads', () => {
    expect(selectionProblem({ layer: 12, head: 0 }, 12, 12)).toBe('the layer must be from 0 to 11');
    expect(selectionProblem({ layer: -1, head: 0 }, 12, 12)).toBe('the layer must be from 0 to 11');
    expect(selectionProblem({ layer: 1.5, head: 0 }, 12, 12)).toBe('the layer must be from 0 to 11');
    expect(selectionProblem({ layer: 0, head: 12 }, 12, 12)).toBe('the head must be from 0 to 11');
    expect(selectionProblem({ layer: 0 } as unknown as HeadSelection, 12, 12)).toBe('the head must be from 0 to 11');
    for (const selection of ['all', null]) {
      expect(selectionProblem(selection as unknown as HeadSelection, 12, 12)).toBe('the selection must be one head: a layer and a head');
    }
  });
});

describe('attentionRow', () => {
  const [layers, heads, tokens] = [3, 4, 5];
  const attention = makeAttention(layers, heads, tokens, varied);

  it("gives one head's row at the position, as a copy that sums to 1", () => {
    const row = attentionRow(attention, tokens, { layer: 1, head: 2 }, 3);
    expect(Array.from(row)).toEqual(Array.from({ length: tokens }, (_, column) => stored(1, 2, 3, column)));
    expect(row.reduce((sum, value) => sum + value, 0)).toBeCloseTo(1, 6);
    row.fill(0);
    expect(attention[1]?.[(2 * tokens + 3) * tokens]).toBe(stored(1, 2, 3, 0));
  });
});

describe('allHeadRows (DESIGN.md section 11)', () => {
  it("gives every head's row at the position in layer and then head order, each equal to attentionRow's", () => {
    const [layers, heads, tokens] = [3, 4, 5];
    const attention = makeAttention(layers, heads, tokens, varied);
    for (const position of [0, 2, 4]) {
      const rows = allHeadRows(attention, heads, tokens, position);
      expect(rows).toHaveLength(layers * heads * tokens);
      for (let layer = 0; layer < layers; layer++) {
        for (let head = 0; head < heads; head++) {
          const start = (layer * heads + head) * tokens;
          expect(Array.from(rows.subarray(start, start + tokens))).toEqual(Array.from(attentionRow(attention, tokens, { layer, head }, position)));
        }
      }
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

  it('makes fewer, larger blocks when asked for a smaller size', () => {
    const tokens = 40;
    const { size, data } = headThumbnails(makeAttention(2, 3, tokens, () => 0.25), 3, tokens, 16);
    expect([size, data.length]).toEqual([16, 2 * 3 * 16 * 16]);
    expect(new Set(data)).toEqual(new Set([Math.round(255 * 0.5)]));
  });

  it('covers every token: constant attention gives the same value in every cell', () => {
    const tokens = 130;
    const { data } = headThumbnails(makeAttention(1, 1, tokens, () => 0.25), 1, tokens);
    expect(new Set(data)).toEqual(new Set([Math.round(255 * 0.5)]));
  });
});

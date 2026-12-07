/** Attention rows, bucket shares and head thumbnails from a run's attention (DESIGN.md section 9). */

import type { Bucket } from './ownership';

/** One attention head: a layer, and a head in it, both counted from 0. */
export interface HeadSelection {
  readonly layer: number;
  readonly head: number;
}

export interface BucketShare {
  readonly bucket: Bucket;
  /** The card's lineage, for card buckets. */
  readonly lineageId?: string;
  readonly share: number;
}

/** The largest side of a head thumbnail, in cells. */
export const THUMBNAIL_SIZE = 64;

/** Why the selection isn't one head of a model with this many layers and heads, or null when it is. */
export function selectionProblem(selection: HeadSelection, layers: number, heads: number): string | null {
  if (typeof selection !== 'object' || selection === null) return 'the selection must be one head: a layer and a head';
  if (!Number.isInteger(selection.layer) || selection.layer < 0 || selection.layer >= layers) return `the layer must be from 0 to ${layers - 1}`;
  if (!Number.isInteger(selection.head) || selection.head < 0 || selection.head >= heads) return `the head must be from 0 to ${heads - 1}`;
  return null;
}

/**
 * What the token at a position attends to in one head: that row of the head's matrix, which sums to 1. Each layer's
 * attention is laid out [head, row, column] for a sequence of `tokens` tokens.
 */
export function attentionRow(attention: readonly Float32Array[], tokens: number, selection: HeadSelection, position: number): Float32Array {
  const offset = (selection.head * tokens + position) * tokens;
  return (attention[selection.layer] as Float32Array).slice(offset, offset + tokens);
}

/**
 * Every head's row at a position, in layer and then head order, each `tokens` long: what the token there attends to,
 * in every head at once (DESIGN.md section 11).
 */
export function allHeadRows(attention: readonly Float32Array[], heads: number, tokens: number, position: number): Float32Array {
  const rows = new Float32Array(attention.length * heads * tokens);
  attention.forEach((layerAttention, layer) => {
    for (let head = 0; head < heads; head++) {
      const offset = (head * tokens + position) * tokens;
      rows.set(layerAttention.subarray(offset, offset + tokens), (layer * heads + head) * tokens);
    }
  });
  return rows;
}

/** One head's full attention matrix, [row, column]. */
export function attentionMatrix(attention: readonly Float32Array[], tokens: number, layer: number, head: number): Float32Array {
  const size = tokens * tokens;
  return (attention[layer] as Float32Array).slice(head * size, (head + 1) * size);
}

/** Each bucket's share of a row, in the order the buckets first appear in the tokens; the shares add up to the row's sum. */
export function bucketShares(
  row: ArrayLike<number>,
  tokens: ReadonlyArray<{ readonly bucket: Bucket }>,
  lineageOfCard: ReadonlyMap<string, string>,
): BucketShare[] {
  const shares = new Map<Bucket, number>();
  tokens.forEach((token, index) => shares.set(token.bucket, (shares.get(token.bucket) ?? 0) + (row[index] ?? 0)));
  return [...shares].map(([bucket, share]) => {
    const lineageId = bucket.startsWith('card:') ? lineageOfCard.get(bucket.slice('card:'.length)) : undefined;
    return lineageId === undefined ? { bucket, share } : { bucket, lineageId, share };
  });
}

/**
 * One thumbnail per head, in layer and then head order: the head's matrix averaged over blocks into at most
 * largest × largest cells, THUMBNAIL_SIZE unless asked for fewer, each stored as round(255 × √mean). They are for display only.
 */
export function headThumbnails(
  attention: readonly Float32Array[],
  heads: number,
  tokens: number,
  largest: number = THUMBNAIL_SIZE,
): { readonly size: number; readonly data: Uint8Array } {
  const size = Math.min(tokens, largest, THUMBNAIL_SIZE);
  const bounds = Array.from({ length: size + 1 }, (_, index) => Math.floor((index * tokens) / size));
  const data = new Uint8Array(attention.length * heads * size * size);
  let cell = 0;
  for (const layerAttention of attention) {
    for (let head = 0; head < heads; head++) {
      const base = head * tokens * tokens;
      for (let blockRow = 0; blockRow < size; blockRow++) {
        const rowStart = bounds[blockRow] as number;
        const rowEnd = bounds[blockRow + 1] as number;
        for (let blockColumn = 0; blockColumn < size; blockColumn++) {
          const columnStart = bounds[blockColumn] as number;
          const columnEnd = bounds[blockColumn + 1] as number;
          let sum = 0;
          for (let row = rowStart; row < rowEnd; row++) {
            for (let column = columnStart; column < columnEnd; column++) sum += layerAttention[base + row * tokens + column] as number;
          }
          data[cell++] = Math.round(255 * Math.sqrt(sum / ((rowEnd - rowStart) * (columnEnd - columnStart))));
        }
      }
    }
  }
  return { size, data };
}

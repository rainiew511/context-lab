/** Attention rows, bucket shares and head thumbnails from a run's attention (DESIGN.md section 9). */

import type { Bucket } from './ownership';

/** One head, the mean of one layer's heads, or the mean of every head in every layer. */
export type HeadSelection = { readonly layer: number; readonly head: number } | { readonly layer: number } | 'all';

export interface BucketShare {
  readonly bucket: Bucket;
  /** The card's lineage, for card buckets. */
  readonly lineageId?: string;
  readonly share: number;
}

/** The largest side of a head thumbnail, in cells. */
export const THUMBNAIL_SIZE = 64;

/** Why the selection doesn't fit a model with this many layers and heads, or null when it does. */
export function selectionProblem(selection: HeadSelection, layers: number, heads: number): string | null {
  if (selection === 'all') return null;
  if (typeof selection !== 'object' || selection === null) return 'the selection must be a layer, a layer and a head, or "all"';
  if (!Number.isInteger(selection.layer) || selection.layer < 0 || selection.layer >= layers) return `the layer must be from 0 to ${layers - 1}`;
  if ('head' in selection && (!Number.isInteger(selection.head) || selection.head < 0 || selection.head >= heads)) {
    return `the head must be from 0 to ${heads - 1}`;
  }
  return null;
}

/**
 * What the token at a position attends to: one head's row, or the mean of the selected heads' rows. Each layer's
 * attention is laid out [head, row, column] for a sequence of `tokens` tokens; each head's row sums to 1, so the mean does too.
 */
export function attentionRow(
  attention: readonly Float32Array[],
  heads: number,
  tokens: number,
  selection: HeadSelection,
  position: number,
): Float32Array {
  const everyHead = (layer: number) => Array.from({ length: heads }, (_, head): readonly [number, number] => [layer, head]);
  const chosen =
    selection === 'all' ? attention.flatMap((_, layer) => everyHead(layer)) : 'head' in selection ? [[selection.layer, selection.head] as const] : everyHead(selection.layer);
  const sums = new Float64Array(tokens);
  for (const [layer, head] of chosen) {
    const layerAttention = attention[layer] as Float32Array;
    const offset = (head * tokens + position) * tokens;
    for (let column = 0; column < tokens; column++) sums[column] = (sums[column] as number) + (layerAttention[offset + column] as number);
  }
  return Float32Array.from(sums, (sum) => sum / chosen.length);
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
 * THUMBNAIL_SIZE × THUMBNAIL_SIZE cells, each stored as round(255 × √mean). They are for display only.
 */
export function headThumbnails(attention: readonly Float32Array[], heads: number, tokens: number): { readonly size: number; readonly data: Uint8Array } {
  const size = Math.min(tokens, THUMBNAIL_SIZE);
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

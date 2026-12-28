/** The logit lens at one token: what the model would guess if it stopped after each layer (DESIGN.md sections 11 and 14). */

import type { TokenProbability } from './messages';
import { logProbabilities, topTokens } from './probabilities';

/** How many of each row's most probable next tokens a lens read returns. */
export const LENS_TOP_COUNT = 10;
/** The most token IDs one lens read may ask about. */
export const MAX_LENS_TOKEN_IDS = 100;

export interface LensResult {
  readonly run: string;
  readonly position: number;
  /** After the embeddings, then after each layer; the last row is the run's own result at that token. */
  readonly rows: ReadonlyArray<{ readonly top: readonly TokenProbability[] }>;
  /** Each asked token's chance in every row. */
  readonly tokens: ReadonlyArray<{ readonly id: number; readonly piece: string; readonly p: readonly number[] }>;
  /** True when the engine answered from the latest lens it computed, without running the model again. */
  readonly reused: boolean;
}

/** Each row's natural-log probabilities, from the lens's logits laid out [rows, vocabularySize], computed like a run's. */
export function lensLogProbabilities(logits: Float32Array, rows: number, vocabularySize: number): Float32Array[] {
  return Array.from({ length: rows }, (_, row) => logProbabilities(Float64Array.from(logits.subarray(row * vocabularySize, (row + 1) * vocabularySize))));
}

/** Why the lens can't be read at the position for these token IDs, in a run of this many tokens, or null. */
export function lensProblem(position: unknown, tokenIds: unknown, tokens: number, tokenCount: number): string | null {
  if (!Number.isInteger(position) || (position as number) < 0 || (position as number) >= tokens) return `the position must be from 0 to ${tokens - 1}`;
  if (!Array.isArray(tokenIds) || tokenIds.length > MAX_LENS_TOKEN_IDS) return `tokenIds must list at most ${MAX_LENS_TOKEN_IDS} token IDs`;
  const wrong = tokenIds.find((id) => !Number.isInteger(id) || id < 0 || id >= tokenCount);
  return wrong === undefined ? null : `${String(wrong)} is not a token ID from 0 to ${tokenCount - 1}`;
}

/** The lens read's answer, from each row's log-probabilities: every row's top tokens, and the asked tokens' chances. */
export function lensResult(
  run: string,
  position: number,
  rows: readonly Float32Array[],
  tokenIds: readonly number[],
  piece: (id: number) => string,
  tokenCount: number,
  reused: boolean,
): LensResult {
  return {
    run,
    position,
    rows: rows.map((row) => ({ top: topTokens(row, LENS_TOP_COUNT, tokenCount).map(({ id }) => ({ id, piece: piece(id), p: Math.exp(row[id] as number) })) })),
    tokens: tokenIds.map((id) => ({ id, piece: piece(id), p: rows.map((row) => Math.exp(row[id] as number)) })),
    reused,
  };
}

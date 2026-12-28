import { describe, expect, it } from 'vitest';
import { LENS_TOP_COUNT, MAX_LENS_TOKEN_IDS, lensLogProbabilities, lensProblem, lensResult } from './lens';

describe('the logit lens (DESIGN.md sections 11 and 14)', () => {
  it('turns each row of logits into log-probabilities that add up to one', () => {
    const rows = lensLogProbabilities(Float32Array.from([0, 0, Math.log(2), 1000, 1000, 998]), 2, 3);
    expect(Array.from(rows[0] ?? [], Math.exp)).toEqual([expect.closeTo(0.25, 6), expect.closeTo(0.25, 6), expect.closeTo(0.5, 6)]);
    const second = Array.from(rows[1] ?? [], Math.exp);
    expect(second.reduce((sum, value) => sum + value, 0)).toBeCloseTo(1, 6);
    expect(second[0]).toBeCloseTo(second[1] ?? 0, 6);
  });

  it("lists each row's top tokens, highest first with ties to the lower ID, and the asked tokens' chances in every row", () => {
    const rows = lensLogProbabilities(Float32Array.from([1, 3, 3, 2, 0, 5, 1, 1, 1, 1]), 2, 5);
    const result = lensResult('r_1', 4, rows, [2, 0], (id) => `t${id}`, 5, false);
    expect(result.rows.map((row) => row.top.map((token) => token.id))).toEqual([
      [1, 2, 3, 0, 4],
      [0, 1, 2, 3, 4],
    ]);
    expect(result.tokens.map((token) => token.piece)).toEqual(['t2', 't0']);
    expect(result.tokens[0]?.p[0]).toBeCloseTo(result.rows[0]?.top[1]?.p ?? 0, 9);
    expect(result).toMatchObject({ run: 'r_1', position: 4, reused: false });
  });

  it('never lists IDs past the tokenizer’s tokens, and keeps at most the top count', () => {
    const vocabulary = 30;
    const rows = lensLogProbabilities(Float32Array.from({ length: vocabulary }, (_, id) => id), 1, vocabulary);
    const top = lensResult('r_1', 0, rows, [], String, 25, false).rows[0]?.top ?? [];
    expect(top).toHaveLength(LENS_TOP_COUNT);
    expect(top[0]?.id).toBe(24);
  });

  it('refuses a position outside the run, too many token IDs, or an ID that is not a token', () => {
    expect(lensProblem(3, [1, 2], 4, 10)).toBeNull();
    expect(lensProblem(4, [], 4, 10)).toBe('the position must be from 0 to 3');
    expect(lensProblem(1.5, [], 4, 10)).toBe('the position must be from 0 to 3');
    expect(lensProblem(0, Array.from({ length: MAX_LENS_TOKEN_IDS + 1 }, () => 1), 4, 10)).toBe(`tokenIds must list at most ${MAX_LENS_TOKEN_IDS} token IDs`);
    expect(lensProblem(0, [10], 4, 10)).toBe('10 is not a token ID from 0 to 9');
  });
});

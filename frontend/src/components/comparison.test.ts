import { describe, expect, it } from 'vitest';
import type { PageRun } from '../state/store';
import { continuationMismatch } from './comparison';

/** A run with these generated token IDs. */
const run = (continuationIds: readonly number[]) => ({ identity: { continuationIds } }) as unknown as PageRun;

describe('continuationMismatch (DESIGN.md section 8)', () => {
  it("says nothing when A's and B's generated tokens match", () => {
    expect(continuationMismatch(run([]), run([]))).toBeNull();
    expect(continuationMismatch(run([10598]), run([10598]))).toBeNull();
  });

  it('says why the two guesses follow different text', () => {
    expect(continuationMismatch(run([]), run([10598]))).toBe('B has 1 generated token and A has none, so A and B guess the next token after different text.');
    expect(continuationMismatch(run([5, 6]), run([]))).toBe('A has 2 generated tokens and B has none, so A and B guess the next token after different text.');
    expect(continuationMismatch(run([5, 6]), run([7]))).toBe('A has 2 generated tokens and B has 1, so A and B guess the next token after different text.');
    expect(continuationMismatch(run([5]), run([7]))).toBe('A and B generated different tokens, so A and B guess the next token after different text.');
  });
});

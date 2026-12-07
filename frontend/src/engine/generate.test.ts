import { describe, expect, it } from 'vitest';
import { MAX_SEED, generationProblem, pickToken, seededRandom, type GenerationMode } from './generate';

/** mulberry32 in its common JavaScript form, for comparing with seededRandom. */
function referenceMulberry32(seed: number): () => number {
  let a = seed;
  return () => {
    let t = (a += 0x6d2b79f5);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const logOf = (probabilities: readonly number[]) => Float32Array.from(probabilities, Math.log);

/** How often each token is drawn with seeds 0 to draws - 1, as fractions. */
function drawFrequencies(probabilities: readonly number[], temperature: number, draws: number): number[] {
  const counts = probabilities.map(() => 0);
  const logProbabilities = logOf(probabilities);
  for (let seed = 0; seed < draws; seed++) {
    const { id } = pickToken(logProbabilities, { mode: 'sample', temperature, seed });
    counts[id] = (counts[id] ?? 0) + 1;
  }
  return counts.map((count) => count / draws);
}

describe('seededRandom', () => {
  it('gives the same numbers for the same seed, from 0 up to but not including 1', () => {
    const draw = (seed: number) => {
      const random = seededRandom(seed);
      return Array.from({ length: 1000 }, () => random());
    };
    const numbers = draw(42);
    expect(draw(42)).toEqual(numbers);
    expect(numbers.every((number) => number >= 0 && number < 1)).toBe(true);
    expect(draw(43)[0]).not.toBe(numbers[0]);
  });

  it('gives the same numbers as mulberry32, from the smallest seed to the largest', () => {
    for (const seed of [0, 1, 42, 2 ** 31, MAX_SEED]) {
      const random = seededRandom(seed);
      const reference = referenceMulberry32(seed);
      const pairs = Array.from({ length: 1000 }, () => [random(), reference()]);
      expect(pairs.every(([ours, theirs]) => ours === theirs)).toBe(true);
    }
  });
});

describe('generationProblem', () => {
  it('accepts greedy, and sampling with a temperature above 0 and a 32-bit seed', () => {
    const settings: GenerationMode[] = [
      { mode: 'greedy' },
      { mode: 'sample', temperature: 0.7, seed: 0 },
      { mode: 'sample', temperature: 2, seed: MAX_SEED },
    ];
    for (const generation of settings) expect(generationProblem(generation)).toBeNull();
  });

  it('names the problem with other settings', () => {
    expect(generationProblem({ mode: 'beam' } as unknown as GenerationMode)).toBe('the mode must be greedy or sample');
    for (const temperature of [0, -1, Number.NaN, Number.POSITIVE_INFINITY]) {
      expect(generationProblem({ mode: 'sample', temperature, seed: 1 })).toBe('the temperature must be a number above 0');
    }
    for (const seed of [-1, 1.5, MAX_SEED + 1, Number.NaN]) {
      expect(generationProblem({ mode: 'sample', temperature: 1, seed })).toBe(`the seed must be a whole number from 0 to ${MAX_SEED}`);
    }
  });
});

describe('pickToken', () => {
  it('greedy takes the most probable token, and gives its probability', () => {
    const picked = pickToken(logOf([0.2, 0.5, 0.3]), { mode: 'greedy' });
    expect(picked.id).toBe(1);
    expect(picked.p).toBeCloseTo(0.5, 6);
  });

  it('greedy takes the lowest ID on a tie', () => {
    expect(pickToken(logOf([0.1, 0.45, 0.45]), { mode: 'greedy' }).id).toBe(1);
  });

  it("sampling gives the same token for the same seed, with the model's probability, not the tempered one", () => {
    const probabilities = [0.5, 0.3, 0.2];
    const generation: GenerationMode = { mode: 'sample', temperature: 3, seed: 7 };
    const picked = pickToken(logOf(probabilities), generation);
    expect(pickToken(logOf(probabilities), generation)).toEqual(picked);
    expect(picked.p).toBeCloseTo(probabilities[picked.id] ?? Number.NaN, 6);
  });

  it('sampling at temperature 1 draws each token about as often as its probability', () => {
    const frequencies = drawFrequencies([0.5, 0.3, 0.2], 1, 10_000);
    [0.5, 0.3, 0.2].forEach((probability, id) => expect(Math.abs((frequencies[id] ?? 0) - probability)).toBeLessThan(0.02));
  });

  it('a low temperature picks the most probable token; a high one draws the tokens about equally', () => {
    expect(drawFrequencies([0.5, 0.3, 0.2], 0.01, 1000)).toEqual([1, 0, 0]);
    for (const frequency of drawFrequencies([0.5, 0.3, 0.2], 1000, 10_000)) expect(Math.abs(frequency - 1 / 3)).toBeLessThan(0.02);
  });

  it('never picks an ID at or past the token count, the output rows that have no token', () => {
    const logProbabilities = logOf([0.1, 0.2, 0.7]);
    expect(pickToken(logProbabilities, { mode: 'greedy' }, 2)).toEqual({ id: 1, p: Math.exp(logProbabilities[1] as number) });
    for (let seed = 0; seed < 2000; seed++) expect(pickToken(logProbabilities, { mode: 'sample', temperature: 2, seed }, 2).id).toBeLessThan(2);
  });
});

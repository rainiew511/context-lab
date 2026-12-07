/** Choosing the next token from a run's final-position probabilities (DESIGN.md section 7). */

/** Greedy picks the most probable token; sampling draws one at a temperature, from a seeded generator. */
export type GenerationMode = { readonly mode: 'greedy' } | { readonly mode: 'sample'; readonly temperature: number; readonly seed: number };

/** The largest seed; seeds are 32-bit, so each one gives its own numbers. */
export const MAX_SEED = 0xffffffff;

/** A seeded random number generator (mulberry32): the same seed gives the same numbers, from 0 up to but not including 1. */
export function seededRandom(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) | 0;
    let value = Math.imul(state ^ (state >>> 15), 1 | state);
    value = (value + Math.imul(value ^ (value >>> 7), 61 | value)) ^ value;
    return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
  };
}

/** Why the generation settings can't be used, or null when they can. */
export function generationProblem(generation: GenerationMode): string | null {
  if (generation.mode === 'greedy') return null;
  if (generation.mode !== 'sample') return 'the mode must be greedy or sample';
  if (!(Number.isFinite(generation.temperature) && generation.temperature > 0)) return 'the temperature must be a number above 0';
  if (!Number.isInteger(generation.seed) || generation.seed < 0 || generation.seed > MAX_SEED) return `the seed must be a whole number from 0 to ${MAX_SEED}`;
  return null;
}

/**
 * The next token and the model's probability for it, from the IDs below tokenCount, the ones with a token. Greedy
 * takes the most probable token, the lowest ID on a tie; sampling divides the log-probabilities by the temperature
 * and draws with the seeded generator.
 */
export function pickToken(
  logProbabilities: Float32Array,
  generation: GenerationMode,
  tokenCount: number = logProbabilities.length,
): { readonly id: number; readonly p: number } {
  const candidates = logProbabilities.subarray(0, Math.min(tokenCount, logProbabilities.length));
  let best = 0;
  for (let id = 1; id < candidates.length; id++) if ((candidates[id] as number) > (candidates[best] as number)) best = id;
  if (generation.mode === 'greedy') return { id: best, p: Math.exp(candidates[best] as number) };

  const largest = candidates[best] as number;
  const weights = Float64Array.from(candidates, (logp) => Math.exp((logp - largest) / generation.temperature));
  let total = 0;
  for (const weight of weights) total += weight;
  let remaining = seededRandom(generation.seed)() * total;
  let id = 0;
  for (; id < weights.length - 1; id++) {
    remaining -= weights[id] as number;
    if (remaining < 0) break;
  }
  return { id, p: Math.exp(candidates[id] as number) };
}

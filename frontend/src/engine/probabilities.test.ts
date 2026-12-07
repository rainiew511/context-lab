import { describe, expect, it } from 'vitest';
import { entropyBits, float16BitsToNumber, logProbabilities, softmax, topTokens } from './probabilities';

describe('float16BitsToNumber', () => {
  it('decodes normal, subnormal and special values', () => {
    expect(float16BitsToNumber(0x3c00)).toBe(1);
    expect(float16BitsToNumber(0xc000)).toBe(-2);
    expect(float16BitsToNumber(0x3555)).toBe(0.333251953125);
    expect(float16BitsToNumber(0x7bff)).toBe(65504);
    expect(float16BitsToNumber(0x0001)).toBe(2 ** -24);
    expect(float16BitsToNumber(0x0000)).toBe(0);
    expect(float16BitsToNumber(0x7c00)).toBe(Infinity);
    expect(float16BitsToNumber(0xfc00)).toBe(-Infinity);
    expect(float16BitsToNumber(0x7e00)).toBeNaN();
  });
});

describe('softmax and topTokens', () => {
  it('match a softmax computed by hand', () => {
    const probabilities = softmax(Float64Array.from([1, 2, 3, 3]));
    const denominator = Math.exp(1) + Math.exp(2) + 2 * Math.exp(3);
    expect(probabilities[0]).toBeCloseTo(Math.exp(1) / denominator, 15);
    expect(probabilities[3]).toBeCloseTo(Math.exp(3) / denominator, 15);
    expect(topTokens(probabilities, 3).map((token) => token.id)).toEqual([2, 3, 1]);
  });

  it('leave out IDs at or past the token count', () => {
    const probabilities = softmax(Float64Array.from([1, 2, 3, 3]));
    expect(topTokens(probabilities, 3, 3).map((token) => token.id)).toEqual([2, 1, 0]);
  });

  it('stay finite for large logits', () => {
    const probabilities = softmax(Float64Array.from([1000, 1000]));
    expect(Array.from(probabilities)).toEqual([0.5, 0.5]);
  });
});

describe('entropyBits', () => {
  it('is 0 for a certain token, 1 for a coin flip and 2 for four equal tokens', () => {
    expect(entropyBits(Float64Array.from([1, 0, 0]))).toBe(0);
    expect(entropyBits(Float64Array.from([0.5, 0.5]))).toBe(1);
    expect(entropyBits(Float64Array.from([0.25, 0.25, 0.25, 0.25]))).toBe(2);
  });
});

describe('logProbabilities', () => {
  it('equal the log of the softmax, as float32', () => {
    const logits = Float64Array.from([1, 2, 3, 3, -1000]);
    const expected = softmax(logits);
    const logs = logProbabilities(logits);
    expect(logs).toBeInstanceOf(Float32Array);
    logs.forEach((value, index) => expect(Math.exp(value)).toBeCloseTo(expected[index] as number, 7));
    expect(logs[4]).toBeCloseTo(-1000 - Math.log(Math.exp(1) + Math.exp(2) + 2 * Math.exp(3)), 3);
  });
});

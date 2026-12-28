import type { Tensor } from 'onnxruntime-web/webgpu';

/** Converts the 16 bits of an IEEE 754 half-precision number to a number. */
export function float16BitsToNumber(bits: number): number {
  const sign = bits & 0x8000 ? -1 : 1;
  const exponent = (bits >> 10) & 0x1f;
  const fraction = bits & 0x3ff;
  if (exponent === 0) return sign * 2 ** -14 * (fraction / 1024);
  if (exponent === 0x1f) return fraction === 0 ? sign * Infinity : Number.NaN;
  return sign * 2 ** (exponent - 15) * (1 + fraction / 1024);
}

function isFloat16Array(data: unknown): data is ArrayLike<number> {
  return Object.prototype.toString.call(data) === '[object Float16Array]';
}

export interface FinalPositionLogits {
  readonly values: Float64Array;
  /** How the tensor held its values: Float32Array, Float16Array, or Uint16Array holding float16 bits. */
  readonly storage: string;
}

/** The logits at the last position of a [1, T, vocabulary] tensor, as float64. */
export function finalPositionLogits(logits: Tensor, vocabularySize: number): FinalPositionLogits {
  const sequenceLength = logits.dims[1] as number;
  const offset = (sequenceLength - 1) * vocabularySize;
  const values = new Float64Array(vocabularySize);
  const data = logits.data;
  if (data instanceof Uint16Array) {
    for (let index = 0; index < vocabularySize; index++) values[index] = float16BitsToNumber(data[offset + index] as number);
    return { values, storage: 'Uint16Array' };
  }
  if (data instanceof Float32Array || isFloat16Array(data)) {
    for (let index = 0; index < vocabularySize; index++) values[index] = data[offset + index] as number;
    return { values, storage: data instanceof Float32Array ? 'Float32Array' : 'Float16Array' };
  }
  throw new Error(`Unsupported logits type ${logits.type}`);
}

/** Softmax computed in float64. */
export function softmax(logits: Float64Array): Float64Array {
  let largest = -Infinity;
  for (const value of logits) largest = Math.max(largest, value);
  const probabilities = new Float64Array(logits.length);
  let sum = 0;
  for (let index = 0; index < logits.length; index++) {
    const exponential = Math.exp((logits[index] as number) - largest);
    probabilities[index] = exponential;
    sum += exponential;
  }
  for (let index = 0; index < probabilities.length; index++) probabilities[index] = (probabilities[index] as number) / sum;
  return probabilities;
}

/** Entropy in bits of a probability distribution. */
export function entropyBits(probabilities: Float64Array): number {
  let entropy = 0;
  for (const probability of probabilities) {
    if (probability > 0) entropy -= probability * Math.log2(probability);
  }
  return entropy;
}

/** Natural-log probabilities computed in float64 from logits, stored as float32. */
export function logProbabilities(logits: Float64Array): Float32Array {
  let largest = -Infinity;
  for (const value of logits) largest = Math.max(largest, value);
  let sum = 0;
  for (const value of logits) sum += Math.exp(value - largest);
  const logOfSum = largest + Math.log(sum);
  return Float32Array.from(logits, (value) => value - logOfSum);
}

export interface RankedToken {
  readonly id: number;
  readonly probability: number;
}

/**
 * The most probable token IDs below tokenCount, highest first; ties go to the lower ID. Log-probabilities give the
 * same IDs, with log-probabilities as their values.
 */
export function topTokens(probabilities: ArrayLike<number>, count: number, tokenCount: number = probabilities.length): RankedToken[] {
  const top: RankedToken[] = [];
  for (let id = 0; id < Math.min(tokenCount, probabilities.length); id++) {
    const probability = probabilities[id] as number;
    if (top.length === count && probability <= (top[count - 1] as RankedToken).probability) continue;
    let position = top.length;
    while (position > 0 && probability > (top[position - 1] as RankedToken).probability) position--;
    top.splice(position, 0, { id, probability });
    if (top.length > count) top.pop();
  }
  return top;
}

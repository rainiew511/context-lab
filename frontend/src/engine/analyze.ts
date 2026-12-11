import { Tensor, type InferenceSession } from 'onnxruntime-web/webgpu';
import packageJson from '../../package.json';
import { EngineFailure } from './errors';
import { checkTokenLimits } from './limits';
import type { AnalyzeRequest, AnalyzeResult, AnalyzedToken, RunIdentity, RunMetadata } from './messages';
import { sha256Hex } from './modelFiles';
import { fileUrl, type Backend, type ModelEntry } from './models';
import { segmentProblem, tokenBucket, type Segment } from './ownership';
import { entropyBits, finalPositionLogits, logProbabilities, softmax, topTokens } from './probabilities';
import type { RunRecord } from './runStore';
import type { ModelTokenizer } from './tokenize';

/** The most next tokens one analyze request may ask for. */
export const MAX_TOP_K = 100;

export interface LoadedModel {
  readonly model: ModelEntry;
  readonly backend: Backend;
  readonly session: InferenceSession;
  readonly tokenizer: ModelTokenizer;
  readonly adapter: { readonly vendor: string; readonly architecture: string } | null;
  readonly onnxruntimeWeb: string;
}

/** An immutable snapshot of one run; only its attention can be dropped later (DESIGN.md sections 6 and 10). */
export interface StoredRun extends RunRecord {
  readonly identity: RunIdentity;
  readonly segments: readonly Segment[];
  readonly tokens: readonly AnalyzedToken[];
  readonly metadata: RunMetadata;
  /** Natural-log next-token probabilities at the final position. */
  readonly finalLogProbabilities: Float32Array;
}

const utf8 = new TextEncoder();
let runCount = 0;

/** Makes this engine's run IDs start after the given run number, so they never repeat the IDs of an engine it replaces. */
export function continueRunNumbers(after: number): void {
  runCount = Math.max(runCount, after);
}

export interface ModelOutputs {
  /** The logits at the final position, as float64. */
  readonly finalLogits: Float64Array;
  /** Each layer's attention, laid out [head, row, column]. */
  readonly attention: Float32Array[];
  readonly forwardMilliseconds: number;
}

/** Runs token IDs through the loaded model, reading back the logits and every layer's attention but no hidden states (DESIGN.md section 10). */
export async function runModel(loaded: LoadedModel, ids: readonly number[]): Promise<ModelOutputs> {
  const { model, session } = loaded;
  const start = performance.now();
  const attentionNames = Array.from({ length: model.layers }, (_, layer) => `attn.${layer}`);
  const inputIds = new Tensor('int64', BigInt64Array.from(ids, (id) => BigInt(id)), [1, ids.length]);
  let outputs: InferenceSession.OnnxValueMapType;
  try {
    outputs = await session.run({ input_ids: inputIds }, ['logits', ...attentionNames]);
  } finally {
    inputIds.dispose();
  }
  const forwardMilliseconds = performance.now() - start;
  const logits = outputs.logits;
  if (logits === undefined) throw new EngineFailure('engine-failure', 'the model returned no logits');
  const finalLogits = finalPositionLogits(logits, model.vocabularySize).values;
  const attention = attentionNames.map((name) => {
    const data = outputs[name]?.data;
    if (data === undefined) throw new EngineFailure('engine-failure', `the model returned no ${name}`);
    return data instanceof Float32Array ? data : Float32Array.from(data as ArrayLike<number>);
  });
  for (const tensor of Object.values(outputs)) tensor.dispose();
  return { finalLogits, attention, forwardMilliseconds };
}

function isTokenId(value: unknown, tokenCount: number): boolean {
  return Number.isInteger(value) && (value as number) >= 0 && (value as number) < tokenCount;
}

function checkRequest(request: AnalyzeRequest, model: ModelEntry): void {
  if (typeof request.prompt !== 'string') throw new EngineFailure('invalid-request', 'the prompt must be text');
  if (!Array.isArray(request.continuationIds) || !request.continuationIds.every((id) => isTokenId(id, model.tokenCount))) {
    throw new EngineFailure('invalid-request', `continuation IDs must be token IDs from 0 to ${model.tokenCount - 1}`);
  }
  if (!Number.isInteger(request.topK) || request.topK < 1 || request.topK > MAX_TOP_K) {
    throw new EngineFailure('invalid-request', `topK must be a whole number from 1 to ${MAX_TOP_K}`);
  }
  const problem = Array.isArray(request.segments) ? segmentProblem(request.segments, [...request.prompt].length) : 'segments are missing';
  if (problem !== null) throw new EngineFailure('invalid-request', problem);
}

/**
 * Runs the prompt and its generated tokens through the loaded model, reading back the logits and every
 * layer's attention but no hidden states (DESIGN.md section 10). Returns the run to store and its result,
 * which the caller completes with the run store's state.
 */
export async function analyzePrompt(
  loaded: LoadedModel,
  request: AnalyzeRequest,
  queueMilliseconds: number,
): Promise<{ readonly run: StoredRun; readonly result: Omit<AnalyzeResult, 'store'> }> {
  const startedAt = performance.now();
  const { model, tokenizer } = loaded;
  checkRequest(request, model);

  const encoded = tokenizer.encodeText(request.prompt);
  if (!encoded.ok) {
    throw new EngineFailure(
      encoded.reason,
      encoded.reason === 'changed-by-normalization'
        ? `${model.label} would join some characters in this text before reading it, such as a letter and a separate accent mark (Unicode NFC), so it can't run exactly as written.`
        : "the token bytes don't rebuild the prompt",
    );
  }
  const limits = checkTokenLimits(model.startTokenIds.length, encoded.tokens.length, request.continuationIds.length);
  if (!limits.ok) throw new EngineFailure(limits.reason === 'empty' ? 'invalid-request' : 'over-token-limit', limits.message, null, limits.limit);

  const positioned = [
    ...model.startTokenIds.map((id) => ({ id, start: null, end: null, generated: false })),
    ...encoded.tokens.map((token) => ({ id: token.id, start: token.start, end: token.end, generated: false })),
    ...request.continuationIds.map((id) => ({ id, start: null, end: null, generated: true })),
  ];
  const tokens = positioned.map(
    (token, index): AnalyzedToken => ({
      index,
      id: token.id,
      piece: tokenizer.piece(token.id),
      special: tokenizer.isSpecial(token.id),
      typedAsText: tokenizer.isSpecial(token.id) && token.start !== null,
      start: token.start,
      end: token.end,
      bucket: tokenBucket({ ...token, index }, request.segments),
    }),
  );
  const tokenizeMilliseconds = performance.now() - startedAt;

  const { finalLogits, attention, forwardMilliseconds } = await runModel(
    loaded,
    tokens.map((token) => token.id),
  );
  const probabilities = softmax(finalLogits);

  const identity: RunIdentity = {
    model: model.key,
    fileSha256: model.fileSha256,
    startTokenIds: model.startTokenIds,
    promptSha256: await sha256Hex(utf8.encode(request.prompt)),
    continuationIds: [...request.continuationIds],
  };
  const metadata: RunMetadata = {
    precision: 'float32',
    weightPrecision: model.weightPrecision,
    fileUrl: fileUrl(model, 'model.onnx'),
    backend: loaded.backend,
    adapter: loaded.adapter,
    onnxruntimeWeb: loaded.onnxruntimeWeb,
    tokenizers: packageJson.dependencies['@huggingface/tokenizers'],
    appVersion: packageJson.version,
    tokenCount: tokens.length,
  };
  const runId = `r_${++runCount}`;
  const run: StoredRun = {
    runId,
    identity,
    segments: request.segments.map((segment) => ({ ...segment })),
    tokens,
    metadata,
    finalLogProbabilities: logProbabilities(finalLogits),
    attention,
  };
  const result: Omit<AnalyzeResult, 'store'> = {
    request: request.request,
    runId,
    identity,
    limit: limits.limit,
    tokens,
    next: {
      position: tokens.length - 1,
      top: topTokens(probabilities, request.topK, model.tokenCount).map(({ id, probability }) => ({ id, piece: tokenizer.piece(id), p: probability })),
      entropyBits: entropyBits(probabilities),
    },
    attention: { layers: model.layers, heads: model.heads, tokens: tokens.length, retained: true },
    continuation: tokenizer.decodeContinuation(request.continuationIds),
    metadata,
    timingMilliseconds: {
      queue: queueMilliseconds,
      tokenize: tokenizeMilliseconds,
      forward: forwardMilliseconds,
      total: queueMilliseconds + performance.now() - startedAt,
    },
  };
  return { run, result };
}

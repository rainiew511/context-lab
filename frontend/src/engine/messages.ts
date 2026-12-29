/** Messages between the page and the engine worker (DESIGN.md section 11). */

import type { BucketShare, HeadSelection } from './attention';
import type { GenerationMode } from './generate';
import type { LensResult } from './lens';
import type { TokenLimit } from './limits';
import type { Backend, ModelKey } from './models';
import type { Bucket, Segment } from './ownership';
import type { SelfTestResult } from './selfTest';
import type { Fallback } from './session';
import type { SwitchedOff } from './switches';
import type { EncodeResult } from './tokenize';

/** Engine states shown in the page (DESIGN.md section 13). */
export type EngineState = 'idle' | 'checking-webgpu' | 'downloading' | 'loading' | 'ready' | 'busy' | 'unavailable' | 'failed';

export interface RequestEnvelope {
  readonly id: number;
}

/** A slot's request: which slot, which lifetime of the slot, and which edit of it (DESIGN.md section 6). */
export interface SlotRequestEnvelope extends RequestEnvelope {
  readonly slot: 'A' | 'B';
  readonly lifecycle: string;
  readonly revision: number;
}

export interface AnalyzeRequest {
  readonly type: 'analyze';
  readonly request: SlotRequestEnvelope;
  readonly model: ModelKey;
  /** The exact prompt text. */
  readonly prompt: string;
  /** Generated token IDs that follow the prompt (DESIGN.md section 7). */
  readonly continuationIds: readonly number[];
  /** The heads and whole layers to switch off for this run (DESIGN.md section 14). */
  readonly switchedOff: SwitchedOff;
  /** The prompt's parts as code-point ranges, which become the run's segment snapshot. */
  readonly segments: readonly Segment[];
  /** How many of the most probable next tokens to return. */
  readonly topK: number;
}

/** The next token for a run's sequence, from the run's own final-position probabilities (DESIGN.md section 7). */
export type GenerateRequest = {
  readonly type: 'generate';
  readonly request: SlotRequestEnvelope;
  readonly run: string;
} & GenerationMode;

export type EngineRequest =
  | { readonly type: 'load'; readonly request: RequestEnvelope; readonly model: ModelKey }
  | { readonly type: 'tokenize'; readonly request: RequestEnvelope; readonly text: string }
  | AnalyzeRequest
  | { readonly type: 'probs'; readonly request: RequestEnvelope; readonly run: string; readonly tokenIds: readonly number[] }
  | { readonly type: 'attentionRow'; readonly request: RequestEnvelope; readonly run: string; readonly position: number; readonly selection: HeadSelection }
  | { readonly type: 'attentionRows'; readonly request: RequestEnvelope; readonly run: string; readonly position: number }
  | { readonly type: 'attentionMatrix'; readonly request: RequestEnvelope; readonly run: string; readonly layer: number; readonly head: number }
  | { readonly type: 'attentionThumbs'; readonly request: RequestEnvelope; readonly run: string; readonly size?: number }
  /** The logit lens at one token of a run, with the chances of the given token IDs in every row (DESIGN.md section 11). */
  | { readonly type: 'lens'; readonly request: RequestEnvelope; readonly run: string; readonly position: number; readonly tokenIds: readonly number[] }
  | GenerateRequest
  | { readonly type: 'cancel'; readonly request: RequestEnvelope; readonly target: number }
  /** For the browser tests: destroys the engine's GPU device, as a lost GPU would. */
  | { readonly type: 'loseDevice'; readonly request: RequestEnvelope }
  /** For the browser tests: makes the next WebGPU self-test fail, as a broken WebGPU would. */
  | { readonly type: 'failNextWebGpuSelfTest'; readonly request: RequestEnvelope }
  /** Makes a new engine's run IDs start after this run number, the last one the engine it replaces gave. */
  | { readonly type: 'continueRunNumbers'; readonly request: RequestEnvelope; readonly after: number };

export interface StatusMessage {
  readonly type: 'status';
  readonly state: EngineState;
  readonly model: ModelKey | null;
  readonly backend: Backend | null;
  readonly receivedBytes: number | null;
  readonly totalBytes: number | null;
  readonly message: string | null;
  /** Requests waiting behind the one being worked on. */
  readonly queueLength: number;
}

export type EngineErrorCode =
  | 'invalid-request'
  | 'unknown-model'
  | 'unknown-run'
  | 'run-dropped'
  | 'model-not-ready'
  | 'needs-webgpu'
  | 'download-failed'
  | 'self-test-failed'
  | 'over-token-limit'
  | 'changed-by-normalization'
  | 'bytes-do-not-rebuild-text'
  | 'out-of-memory'
  | 'cancelled'
  | 'device-lost'
  | 'engine-failure';

export interface EngineError {
  readonly code: EngineErrorCode;
  readonly message: string;
  /** The load report, when a model loaded but failed its self-test. */
  readonly report: LoadReport | null;
  /** The token counts, when a prompt is over the limit. */
  readonly limit: TokenLimit | null;
}

export interface LoadReport {
  readonly model: ModelKey;
  readonly backend: Backend;
  readonly fileUrl: string;
  readonly fileSha256: string;
  readonly source: 'network' | 'cache';
  readonly cache: { readonly stored: boolean; readonly detail: string };
  readonly storage: { readonly usageBytes: number | null; readonly quotaBytes: number | null; readonly persisted: boolean | null };
  readonly adapter: { readonly vendor: string; readonly architecture: string; readonly device: string; readonly description: string } | null;
  readonly versions: { readonly onnxruntimeWeb: string; readonly tokenizers: string };
  readonly crossOriginIsolated: boolean;
  readonly wasmThreads: number;
  readonly timingsMilliseconds: Readonly<Record<string, number>>;
  readonly selfTest: SelfTestResult;
  /** Set when the model runs on a later backend than its first, with why the first was given up (DESIGN.md section 10). */
  readonly fallback: Fallback | null;
}

export type TokenizeResult = EncodeResult & { readonly model: ModelKey; readonly startTokenCount: number };

export interface AnalyzedToken {
  readonly index: number;
  readonly id: number;
  /** How the token reads; bytes of an unfinished character are shown in hex, like ⟨E6 97⟩. */
  readonly piece: string;
  readonly special: boolean;
  /** True for a special token spelled out in the prompt's text, such as a typed <|endoftext|> (DESIGN.md section 5). */
  readonly typedAsText: boolean;
  /** Code-point range in the prompt; null for start tokens and generated tokens. */
  readonly start: number | null;
  readonly end: number | null;
  readonly bucket: Bucket;
}

export interface TokenProbability {
  readonly id: number;
  readonly piece: string;
  readonly p: number;
}

/** What a run computed; the same identity gives the same numbers within the model's tolerance (DESIGN.md section 6). */
export interface RunIdentity {
  readonly model: ModelKey;
  readonly fileSha256: string;
  readonly startTokenIds: readonly number[];
  readonly promptSha256: string;
  readonly continuationIds: readonly number[];
  readonly switchedOff: SwitchedOff;
}

/** Stored with every run (DESIGN.md section 10). */
export interface RunMetadata {
  /** The number format of the calculations and outputs. */
  readonly precision: 'float32';
  readonly weightPrecision: 'float32' | 'float16' | 'int8' | 'int4';
  readonly fileUrl: string;
  readonly backend: Backend;
  readonly adapter: { readonly vendor: string; readonly architecture: string } | null;
  readonly onnxruntimeWeb: string;
  readonly tokenizers: string;
  readonly appVersion: string;
  readonly tokenCount: number;
}

/** The next token after the final position: the most probable ones and the entropy of the whole distribution. */
export interface NextTokens {
  readonly position: number;
  readonly top: readonly TokenProbability[];
  readonly entropyBits: number;
}

export interface AnalyzeResult {
  readonly request: SlotRequestEnvelope;
  readonly runId: string;
  readonly identity: RunIdentity;
  readonly limit: TokenLimit;
  readonly tokens: readonly AnalyzedToken[];
  readonly next: NextTokens;
  /**
   * With parts switched off, the same token IDs run with every switch on, for comparison; `probs` reads more of its
   * probabilities, and it keeps no attention (DESIGN.md section 11). Null when everything was on.
   */
  readonly everythingOn: { readonly runId: string; readonly next: NextTokens } | null;
  readonly attention: { readonly layers: number; readonly heads: number; readonly tokens: number; readonly retained: boolean };
  /** The generated tokens decoded as one text, and the hex bytes of an unfinished last character (DESIGN.md section 7). */
  readonly continuation: { readonly text: string; readonly pendingBytes: string };
  /** The run store after this run was added. */
  readonly store: {
    readonly runs: number;
    readonly retainedAttentionBytes: number;
    readonly droppedRunIds: readonly string[];
    readonly attentionDroppedRunIds: readonly string[];
  };
  readonly metadata: RunMetadata;
  readonly timingMilliseconds: { readonly queue: number; readonly tokenize: number; readonly forward: number; readonly total: number };
}

export interface ProbabilityItem {
  readonly id: number;
  readonly piece: string;
  readonly p: number;
  /** Natural-log probability. */
  readonly logp: number;
  /** 1 for the most probable token. */
  readonly rank: number;
}

export interface ProbabilitiesResult {
  readonly run: string;
  readonly position: number;
  readonly items: readonly ProbabilityItem[];
}

/** The attention of the token at a position in one head, with each bucket's share, from the run's own attention (DESIGN.md section 9). */
export interface AttentionRowResult {
  readonly run: string;
  readonly position: number;
  readonly selection: HeadSelection;
  readonly row: Float32Array;
  readonly shares: readonly BucketShare[];
  readonly sum: number;
  /** True when the run's attention had been dropped and was computed again from its token IDs. */
  readonly recomputed: boolean;
}

/** Every head's exact row at one position; the page adds up each head's shares with the run's card mapping (DESIGN.md section 11). */
export interface AttentionRowsResult {
  readonly run: string;
  readonly position: number;
  readonly layers: number;
  readonly heads: number;
  readonly tokens: number;
  /** Layer and then head order, `tokens` values per head. */
  readonly rows: Float32Array;
  readonly recomputed: boolean;
}

export interface AttentionMatrixResult {
  readonly run: string;
  readonly layer: number;
  readonly head: number;
  readonly tokens: number;
  /** [row, column], tokens × tokens. */
  readonly values: Float32Array;
  readonly recomputed: boolean;
}

/** One thumbnail per head, in layer and then head order, each size × size cells of round(255 × √attention); for display only. */
export interface AttentionThumbsResult {
  readonly run: string;
  readonly layers: number;
  readonly heads: number;
  readonly size: number;
  readonly data: Uint8Array;
  readonly recomputed: boolean;
}

export interface GenerateResult {
  readonly request: SlotRequestEnvelope;
  readonly token: { readonly id: number; readonly piece: string; readonly isEndOfText: boolean };
  /** The model's probability for the token. */
  readonly p: number;
  /** The run's generated tokens with the new one appended. */
  readonly continuationIds: readonly number[];
  readonly decoded: { readonly text: string; readonly pendingBytes: string };
}

export type EngineResponse =
  | StatusMessage
  | { readonly type: 'loaded'; readonly request: RequestEnvelope; readonly report: LoadReport }
  | { readonly type: 'tokenized'; readonly request: RequestEnvelope; readonly result: TokenizeResult }
  | { readonly type: 'analyzed'; readonly request: SlotRequestEnvelope; readonly result: AnalyzeResult }
  | { readonly type: 'probabilities'; readonly request: RequestEnvelope; readonly result: ProbabilitiesResult }
  | { readonly type: 'attentionRow'; readonly request: RequestEnvelope; readonly result: AttentionRowResult }
  | { readonly type: 'attentionRows'; readonly request: RequestEnvelope; readonly result: AttentionRowsResult }
  | { readonly type: 'attentionMatrix'; readonly request: RequestEnvelope; readonly result: AttentionMatrixResult }
  | { readonly type: 'attentionThumbs'; readonly request: RequestEnvelope; readonly result: AttentionThumbsResult }
  | { readonly type: 'lens'; readonly request: RequestEnvelope; readonly result: LensResult }
  | { readonly type: 'generated'; readonly request: SlotRequestEnvelope; readonly result: GenerateResult }
  | { readonly type: 'cancelled'; readonly request: RequestEnvelope; readonly found: boolean }
  /** The GPU device was lost; the worker can't run the model any more (DESIGN.md section 13). */
  | { readonly type: 'deviceLost'; readonly reason: string; readonly message: string }
  | { readonly type: 'error'; readonly request: RequestEnvelope; readonly error: EngineError };

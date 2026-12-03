/** Messages between the page and the engine worker (DESIGN.md section 11). */

import type { TokenLimit } from './limits';
import type { Backend, ModelKey } from './models';
import type { Bucket, Segment } from './ownership';
import type { SelfTestResult } from './selfTest';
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
  /** The prompt's parts as code-point ranges, which become the run's segment snapshot. */
  readonly segments: readonly Segment[];
  /** How many of the most probable next tokens to return. */
  readonly topK: number;
}

export type EngineRequest =
  | { readonly type: 'load'; readonly request: RequestEnvelope; readonly model: ModelKey }
  | { readonly type: 'tokenize'; readonly request: RequestEnvelope; readonly text: string }
  | AnalyzeRequest
  | { readonly type: 'probs'; readonly request: RequestEnvelope; readonly run: string; readonly tokenIds: readonly number[] }
  | { readonly type: 'cancel'; readonly request: RequestEnvelope; readonly target: number };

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
}

/** Stored with every run (DESIGN.md section 10). */
export interface RunMetadata {
  /** The number format of the calculations and outputs. */
  readonly precision: 'float32';
  readonly weightPrecision: 'float32' | 'float16';
  readonly fileUrl: string;
  readonly backend: Backend;
  readonly adapter: { readonly vendor: string; readonly architecture: string } | null;
  readonly onnxruntimeWeb: string;
  readonly tokenizers: string;
  readonly appVersion: string;
  readonly tokenCount: number;
}

export interface AnalyzeResult {
  readonly request: SlotRequestEnvelope;
  readonly runId: string;
  readonly identity: RunIdentity;
  readonly limit: TokenLimit;
  readonly tokens: readonly AnalyzedToken[];
  /** The next token after the final position: the most probable ones and the entropy of the whole distribution. */
  readonly next: { readonly position: number; readonly top: readonly TokenProbability[]; readonly entropyBits: number };
  readonly attention: { readonly layers: number; readonly heads: number; readonly tokens: number; readonly retained: boolean };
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

export type EngineResponse =
  | StatusMessage
  | { readonly type: 'loaded'; readonly request: RequestEnvelope; readonly report: LoadReport }
  | { readonly type: 'tokenized'; readonly request: RequestEnvelope; readonly result: TokenizeResult }
  | { readonly type: 'analyzed'; readonly request: SlotRequestEnvelope; readonly result: AnalyzeResult }
  | { readonly type: 'probabilities'; readonly request: RequestEnvelope; readonly result: ProbabilitiesResult }
  | { readonly type: 'cancelled'; readonly request: RequestEnvelope; readonly found: boolean }
  | { readonly type: 'error'; readonly request: RequestEnvelope; readonly error: EngineError };

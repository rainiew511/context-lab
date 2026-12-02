/** Messages between the page and the engine worker (DESIGN.md section 11). */

import type { Backend, ModelKey } from './models';
import type { SelfTestResult } from './selfTest';
import type { EncodeResult } from './tokenize';

/** Engine states shown in the page (DESIGN.md section 13). */
export type EngineState = 'idle' | 'checking-webgpu' | 'downloading' | 'loading' | 'ready' | 'unavailable' | 'failed';

export interface RequestEnvelope {
  readonly id: number;
}

export type EngineRequest =
  | { readonly type: 'load'; readonly request: RequestEnvelope; readonly model: ModelKey }
  | { readonly type: 'tokenize'; readonly request: RequestEnvelope; readonly text: string };

export interface StatusMessage {
  readonly type: 'status';
  readonly state: EngineState;
  readonly model: ModelKey | null;
  readonly backend: Backend | null;
  readonly receivedBytes: number | null;
  readonly totalBytes: number | null;
  readonly message: string | null;
}

export type EngineErrorCode =
  | 'invalid-request'
  | 'unknown-model'
  | 'model-not-ready'
  | 'needs-webgpu'
  | 'download-failed'
  | 'self-test-failed'
  | 'engine-failure';

export interface EngineError {
  readonly code: EngineErrorCode;
  readonly message: string;
  /** The load report, when a model loaded but failed its self-test. */
  readonly report: LoadReport | null;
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

export type EngineResponse =
  | StatusMessage
  | { readonly type: 'loaded'; readonly request: RequestEnvelope; readonly report: LoadReport }
  | { readonly type: 'tokenized'; readonly request: RequestEnvelope; readonly result: TokenizeResult }
  | { readonly type: 'error'; readonly request: RequestEnvelope; readonly error: EngineError };

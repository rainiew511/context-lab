import type { HeadSelection } from './attention';
import type { GenerationMode } from './generate';
import type { LensResult } from './lens';
import type { TokenLimit } from './limits';
import type {
  AnalyzedToken,
  AnalyzeResult,
  AttentionMatrixResult,
  AttentionRowsResult,
  AttentionRowResult,
  AttentionThumbsResult,
  EngineError,
  EngineErrorCode,
  EngineRequest,
  EngineResponse,
  GenerateResult,
  LoadReport,
  ProbabilitiesResult,
  SlotRequestEnvelope,
  StatusMessage,
  TokenizeResult,
} from './messages';
import type { ModelKey } from './models';
import type { Segment } from './ownership';
import { EVERYTHING_ON, type SwitchedOff } from './switches';

export class EngineRequestError extends Error {
  override readonly name = 'EngineRequestError';
  readonly code: EngineErrorCode;
  readonly report: LoadReport | null;
  readonly limit: TokenLimit | null;

  constructor(error: EngineError) {
    super(error.message);
    this.code = error.code;
    this.report = error.report;
    this.limit = error.limit;
  }
}

export interface AnalyzeInput {
  /** Which slot asks, in which lifetime and at which edit; the result echoes it (DESIGN.md section 6). */
  readonly slot: Omit<SlotRequestEnvelope, 'id'>;
  readonly model: ModelKey;
  readonly prompt: string;
  readonly continuationIds?: readonly number[];
  /** The parts switched off for this run; every part is on when left out (DESIGN.md section 14). */
  readonly switchedOff?: SwitchedOff;
  readonly segments: readonly Segment[];
  readonly topK?: number;
}

export interface RequestOptions {
  /**
   * Aborting drops the request if it is still waiting in the engine's queue, and the promise then rejects
   * with the code "cancelled"; a request that has started still returns its result.
   */
  readonly signal?: AbortSignal;
}

export interface PageToken extends AnalyzedToken {
  /** The token's range in the page's UTF-16 strings; null where the code-point range is null. */
  readonly utf16Start: number | null;
  readonly utf16End: number | null;
}

export interface PageAnalyzeResult extends Omit<AnalyzeResult, 'tokens'> {
  readonly tokens: readonly PageToken[];
}

/**
 * The UTF-16 index where each code point of the text starts, plus the text's UTF-16 length at the end.
 * The page converts code points to UTF-16 indices only through this table (DESIGN.md section 5).
 */
export function utf16Table(text: string): Uint32Array {
  const starts: number[] = [];
  let utf16Index = 0;
  for (const character of text) {
    starts.push(utf16Index);
    utf16Index += character.length;
  }
  starts.push(utf16Index);
  return Uint32Array.from(starts);
}

/** The result with each token's code-point range also given in UTF-16, from a table built from the same prompt. */
export function withUtf16Ranges(result: AnalyzeResult, prompt: string): PageAnalyzeResult {
  const table = utf16Table(prompt);
  const convert = (codePoint: number | null) => (codePoint === null ? null : (table[codePoint] ?? null));
  return { ...result, tokens: result.tokens.map((token) => ({ ...token, utf16Start: convert(token.start), utf16End: convert(token.end) })) };
}

interface PendingRequest {
  readonly resolve: (response: EngineResponse) => void;
  readonly reject: (error: Error) => void;
}

type StatusListener = (status: StatusMessage) => void;

/**
 * Sends requests to the engine worker and matches each response to its request ID. When the worker's GPU device is
 * lost, the client starts a new worker, fails the requests that were waiting with "device-lost" and tells its
 * device-lost listeners, which load the model again (DESIGN.md section 13).
 */
export class EngineClient {
  private worker: Worker;
  private readonly pending = new Map<number, PendingRequest>();
  private readonly statusListeners = new Set<StatusListener>();
  private readonly deviceLostListeners = new Set<() => void>();
  private nextRequestId = 1;
  /** The highest run number in the run IDs the engine has given, such as 12 for r_12. */
  private lastRunNumber = 0;

  constructor() {
    this.worker = this.startWorker();
  }

  private startWorker(): Worker {
    const worker = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module', name: 'context-lab-engine' });
    worker.addEventListener('message', (event: MessageEvent<EngineResponse>) => this.receive(event.data));
    worker.addEventListener('error', (event) => this.rejectAll(new Error(`the engine worker stopped: ${event.message}`)));
    return worker;
  }

  async load(model: ModelKey): Promise<LoadReport> {
    const response = await this.send({ type: 'load', request: { id: this.nextRequestId++ }, model });
    if (response.type !== 'loaded') throw new Error(`unexpected response ${response.type} to load`);
    return response.report;
  }

  async tokenize(text: string): Promise<TokenizeResult> {
    const response = await this.send({ type: 'tokenize', request: { id: this.nextRequestId++ }, text });
    if (response.type !== 'tokenized') throw new Error(`unexpected response ${response.type} to tokenize`);
    return response.result;
  }

  /** Runs a prompt and its generated tokens. */
  async analyze(input: AnalyzeInput, options: RequestOptions = {}): Promise<PageAnalyzeResult> {
    const response = await this.send(
      {
        type: 'analyze',
        request: { id: this.nextRequestId++, ...input.slot },
        model: input.model,
        prompt: input.prompt,
        continuationIds: input.continuationIds ?? [],
        switchedOff: input.switchedOff ?? EVERYTHING_ON,
        segments: input.segments,
        topK: input.topK ?? 10,
      },
      options.signal,
    );
    if (response.type !== 'analyzed') throw new Error(`unexpected response ${response.type} to analyze`);
    const runNumber = Number(/^r_(\d+)$/.exec(response.result.runId)?.[1]);
    if (Number.isInteger(runNumber)) this.lastRunNumber = Math.max(this.lastRunNumber, runNumber);
    return withUtf16Ranges(response.result, input.prompt);
  }

  /**
   * The next token for a run's sequence, picked from the run's final-position probabilities, with the whole
   * continuation decoded. The page appends the token ID and runs the new sequence (DESIGN.md section 7).
   */
  async generate(
    runId: string,
    slot: Omit<SlotRequestEnvelope, 'id'>,
    generation: GenerationMode,
    options: RequestOptions = {},
  ): Promise<GenerateResult> {
    const response = await this.send({ type: 'generate', request: { id: this.nextRequestId++, ...slot }, run: runId, ...generation }, options.signal);
    if (response.type !== 'generated') throw new Error(`unexpected response ${response.type} to generate`);
    return response.result;
  }

  /** The attention of the token at a position in one head, with each bucket's share. */
  async attentionRow(runId: string, position: number, selection: HeadSelection, options: RequestOptions = {}): Promise<AttentionRowResult> {
    const response = await this.send({ type: 'attentionRow', request: { id: this.nextRequestId++ }, run: runId, position, selection }, options.signal);
    if (response.type !== 'attentionRow') throw new Error(`unexpected response ${response.type} to attentionRow`);
    return response.result;
  }

  /** Every head's attention of the token at a position, in one array. */
  async attentionRows(runId: string, position: number, options: RequestOptions = {}): Promise<AttentionRowsResult> {
    const response = await this.send({ type: 'attentionRows', request: { id: this.nextRequestId++ }, run: runId, position }, options.signal);
    if (response.type !== 'attentionRows') throw new Error(`unexpected response ${response.type} to attentionRows`);
    return response.result;
  }

  /** One head's full attention matrix. */
  async attentionMatrix(runId: string, layer: number, head: number, options: RequestOptions = {}): Promise<AttentionMatrixResult> {
    const response = await this.send({ type: 'attentionMatrix', request: { id: this.nextRequestId++ }, run: runId, layer, head }, options.signal);
    if (response.type !== 'attentionMatrix') throw new Error(`unexpected response ${response.type} to attentionMatrix`);
    return response.result;
  }

  /** A small picture of every head's attention, for display only. */
  async attentionThumbs(runId: string, options: RequestOptions & { readonly size?: number } = {}): Promise<AttentionThumbsResult> {
    const response = await this.send({ type: 'attentionThumbs', request: { id: this.nextRequestId++ }, run: runId, size: options.size }, options.signal);
    if (response.type !== 'attentionThumbs') throw new Error(`unexpected response ${response.type} to attentionThumbs`);
    return response.result;
  }

  /** Probabilities at a run's final position for any token IDs. */
  async probs(runId: string, tokenIds: readonly number[], options: RequestOptions = {}): Promise<ProbabilitiesResult> {
    const response = await this.send({ type: 'probs', request: { id: this.nextRequestId++ }, run: runId, tokenIds }, options.signal);
    if (response.type !== 'probabilities') throw new Error(`unexpected response ${response.type} to probs`);
    return response.result;
  }

  /** The logit lens at one token of a run, with the chances of the given token IDs in every row (DESIGN.md section 11). */
  async lens(runId: string, position: number, tokenIds: readonly number[], options: RequestOptions = {}): Promise<LensResult> {
    const response = await this.send({ type: 'lens', request: { id: this.nextRequestId++ }, run: runId, position, tokenIds }, options.signal);
    if (response.type !== 'lens') throw new Error(`unexpected response ${response.type} to lens`);
    return response.result;
  }

  /** Calls the listener with every status message; returns a function that stops the calls. */
  onStatus(listener: StatusListener): () => void {
    this.statusListeners.add(listener);
    return () => this.statusListeners.delete(listener);
  }

  /** Calls the listener after the GPU device was lost and a new worker started, with no model loaded; returns a function that stops the calls. */
  onDeviceLost(listener: () => void): () => void {
    this.deviceLostListeners.add(listener);
    return () => this.deviceLostListeners.delete(listener);
  }

  /** For the browser tests: destroys the worker's GPU device, as a lost GPU would. */
  loseDevice(): void {
    const request: EngineRequest = { type: 'loseDevice', request: { id: this.nextRequestId++ } };
    this.worker.postMessage(request);
  }

  /** For the browser tests: makes the worker's next WebGPU self-test fail, as a broken WebGPU would. */
  failNextWebGpuSelfTest(): void {
    const request: EngineRequest = { type: 'failNextWebGpuSelfTest', request: { id: this.nextRequestId++ } };
    this.worker.postMessage(request);
  }

  private restart(reason: string): void {
    this.worker.terminate();
    this.worker = this.startWorker();
    const continueRuns: EngineRequest = { type: 'continueRunNumbers', request: { id: this.nextRequestId++ }, after: this.lastRunNumber };
    this.worker.postMessage(continueRuns);
    this.rejectAll(
      new EngineRequestError({ code: 'device-lost', message: `the GPU stopped working (${reason}), so the model is loading again`, report: null, limit: null }),
    );
    for (const listener of this.deviceLostListeners) listener();
  }

  private cancel(target: number): void {
    const request: EngineRequest = { type: 'cancel', request: { id: this.nextRequestId++ }, target };
    this.worker.postMessage(request);
  }

  /** Sends a request; a signal that is already aborted rejects it without sending it. */
  private send(request: EngineRequest, signal?: AbortSignal): Promise<EngineResponse> {
    if (signal?.aborted) {
      return Promise.reject(new EngineRequestError({ code: 'cancelled', message: 'cancelled before it was sent', report: null, limit: null }));
    }
    const id = request.request.id;
    const cancelThis = () => this.cancel(id);
    signal?.addEventListener('abort', cancelThis, { once: true });
    return new Promise<EngineResponse>((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.worker.postMessage(request);
    }).finally(() => signal?.removeEventListener('abort', cancelThis));
  }

  private receive(response: EngineResponse): void {
    if (response.type === 'status') {
      for (const listener of this.statusListeners) listener(response);
      return;
    }
    if (response.type === 'deviceLost') {
      this.restart(response.reason);
      return;
    }
    const pending = this.pending.get(response.request.id);
    if (pending === undefined) return;
    this.pending.delete(response.request.id);
    if (response.type === 'error') pending.reject(new EngineRequestError(response.error));
    else pending.resolve(response);
  }

  private rejectAll(error: Error): void {
    for (const pending of this.pending.values()) pending.reject(error);
    this.pending.clear();
  }
}

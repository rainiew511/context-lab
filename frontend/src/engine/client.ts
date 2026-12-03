import type { TokenLimit } from './limits';
import type {
  AnalyzedToken,
  AnalyzeResult,
  EngineError,
  EngineErrorCode,
  EngineRequest,
  EngineResponse,
  LoadReport,
  ProbabilitiesResult,
  SlotRequestEnvelope,
  StatusMessage,
  TokenizeResult,
} from './messages';
import type { ModelKey } from './models';
import type { Segment } from './ownership';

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
  readonly segments: readonly Segment[];
  readonly topK?: number;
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

/** Sends requests to the engine worker and matches each response to its request ID. */
export class EngineClient {
  private readonly worker: Worker;
  private readonly pending = new Map<number, PendingRequest>();
  private readonly statusListeners = new Set<StatusListener>();
  private nextRequestId = 1;

  constructor() {
    this.worker = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module', name: 'context-lab-engine' });
    this.worker.addEventListener('message', (event: MessageEvent<EngineResponse>) => this.receive(event.data));
    this.worker.addEventListener('error', (event) => this.rejectAll(new Error(`the engine worker stopped: ${event.message}`)));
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

  /**
   * Runs a prompt. Aborting the signal drops the request if it is still waiting in the engine's queue,
   * and the promise then rejects with the code "cancelled"; a request that has started still returns its result.
   */
  async analyze(input: AnalyzeInput, options: { readonly signal?: AbortSignal } = {}): Promise<PageAnalyzeResult> {
    const id = this.nextRequestId++;
    const response = this.send({
      type: 'analyze',
      request: { id, ...input.slot },
      model: input.model,
      prompt: input.prompt,
      continuationIds: input.continuationIds ?? [],
      segments: input.segments,
      topK: input.topK ?? 10,
    });
    options.signal?.addEventListener('abort', () => this.cancel(id), { once: true });
    const settled = await response;
    if (settled.type !== 'analyzed') throw new Error(`unexpected response ${settled.type} to analyze`);
    return withUtf16Ranges(settled.result, input.prompt);
  }

  /** Probabilities at a run's final position for any token IDs. */
  async probs(runId: string, tokenIds: readonly number[]): Promise<ProbabilitiesResult> {
    const response = await this.send({ type: 'probs', request: { id: this.nextRequestId++ }, run: runId, tokenIds });
    if (response.type !== 'probabilities') throw new Error(`unexpected response ${response.type} to probs`);
    return response.result;
  }

  /** Calls the listener with every status message; returns a function that stops the calls. */
  onStatus(listener: StatusListener): () => void {
    this.statusListeners.add(listener);
    return () => this.statusListeners.delete(listener);
  }

  private cancel(target: number): void {
    const request: EngineRequest = { type: 'cancel', request: { id: this.nextRequestId++ }, target };
    this.worker.postMessage(request);
  }

  private send(request: EngineRequest): Promise<EngineResponse> {
    return new Promise((resolve, reject) => {
      this.pending.set(request.request.id, { resolve, reject });
      this.worker.postMessage(request);
    });
  }

  private receive(response: EngineResponse): void {
    if (response.type === 'status') {
      for (const listener of this.statusListeners) listener(response);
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

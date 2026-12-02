import type {
  EngineError,
  EngineErrorCode,
  EngineRequest,
  EngineResponse,
  LoadReport,
  StatusMessage,
  TokenizeResult,
} from './messages';
import type { ModelKey } from './models';

export class EngineRequestError extends Error {
  override readonly name = 'EngineRequestError';
  readonly code: EngineErrorCode;
  readonly report: LoadReport | null;

  constructor(error: EngineError) {
    super(error.message);
    this.code = error.code;
    this.report = error.report;
  }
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

  /** Calls the listener with every status message; returns a function that stops the calls. */
  onStatus(listener: StatusListener): () => void {
    this.statusListeners.add(listener);
    return () => this.statusListeners.delete(listener);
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

import * as ort from 'onnxruntime-web/webgpu';
import packageJson from '../../package.json';
import type {
  EngineErrorCode,
  EngineRequest,
  EngineResponse,
  LoadReport,
  StatusMessage,
  TokenizeResult,
} from './messages';
import { DownloadError, describeError, readModelFile } from './modelFiles';
import { MODELS, fileUrl, type Backend, type ModelEntry, type ModelKey } from './models';
import { runSelfTest, type CheckReport } from './selfTest';
import { ModelTokenizer } from './tokenize';

interface WorkerScope {
  postMessage(message: EngineResponse): void;
  addEventListener(type: 'message', listener: (event: MessageEvent<EngineRequest>) => void): void;
}

interface LoadedModel {
  readonly model: ModelEntry;
  readonly backend: Backend;
  readonly session: ort.InferenceSession;
  readonly tokenizer: ModelTokenizer;
}

class EngineFailure extends Error {
  constructor(
    readonly code: EngineErrorCode,
    message: string,
    readonly report: LoadReport | null = null,
  ) {
    super(message);
  }
}

const workerScope = self as unknown as WorkerScope;

// One thread for the CPU backend: threads need cross-origin isolation headers, which GitHub Pages can't send.
ort.env.wasm.numThreads = 1;
ort.env.logLevel = 'warning';

let loaded: LoadedModel | null = null;
let queue: Promise<void> = Promise.resolve();

function postStatus(status: Partial<Omit<StatusMessage, 'type'>> & Pick<StatusMessage, 'state'>): void {
  workerScope.postMessage({
    type: 'status',
    state: status.state,
    model: status.model ?? null,
    backend: status.backend ?? null,
    receivedBytes: status.receivedBytes ?? null,
    totalBytes: status.totalBytes ?? null,
    message: status.message ?? null,
  });
}

async function fetchJson(url: string): Promise<unknown> {
  let response: Response;
  try {
    response = await fetch(url);
  } catch (error) {
    throw new DownloadError(`could not reach ${url} (${describeError(error)})`);
  }
  if (!response.ok) throw new DownloadError(`HTTP ${response.status} for ${url}`);
  try {
    return await response.json();
  } catch (error) {
    throw new DownloadError(`could not read ${url} (${describeError(error)})`);
  }
}

async function storageReport(): Promise<LoadReport['storage']> {
  try {
    const estimate = await navigator.storage.estimate();
    const persisted = await navigator.storage.persisted();
    return { usageBytes: estimate.usage ?? null, quotaBytes: estimate.quota ?? null, persisted };
  } catch {
    return { usageBytes: null, quotaBytes: null, persisted: null };
  }
}

/** Downloads or reads the model, creates its session and runs the self-test; one model is loaded at a time. */
async function loadModel(key: ModelKey): Promise<LoadReport> {
  const model = MODELS[key] as ModelEntry | undefined;
  if (model === undefined) throw new EngineFailure('unknown-model', `unknown model ${String(key)}`);
  const totalStart = performance.now();

  postStatus({ state: 'checking-webgpu', model: key });
  const adapter = 'gpu' in navigator ? await navigator.gpu.requestAdapter() : null;
  const backend: Backend | null = adapter !== null ? 'webgpu' : model.backends.includes('wasm') ? 'wasm' : null;
  if (backend === null) {
    postStatus({ state: 'unavailable', model: key, message: `${model.label} needs WebGPU` });
    throw new EngineFailure('needs-webgpu', `${model.label} needs WebGPU, which this browser doesn't offer`);
  }

  if (loaded !== null) {
    await loaded.session.release();
    loaded = null;
  }

  postStatus({ state: 'loading', model: key, backend });
  const [file, tokenizerJson, tokenizerConfig, checkReport] = await Promise.all([
    readModelFile(model, (receivedBytes, totalBytes) =>
      postStatus({ state: 'downloading', model: key, backend, receivedBytes, totalBytes }),
    ),
    fetchJson(fileUrl(model, 'tokenizer.json')),
    fetchJson(fileUrl(model, 'tokenizer_config.json')),
    fetchJson(fileUrl(model, 'check.json')),
  ]);

  postStatus({ state: 'loading', model: key, backend });
  let start = performance.now();
  const tokenizer = ModelTokenizer.fromFiles(model, tokenizerJson, tokenizerConfig);
  const tokenizerMilliseconds = performance.now() - start;

  start = performance.now();
  const sessionOptions: ort.InferenceSession.SessionOptions = { executionProviders: [backend] };
  if (model.disabledGraphOptimizers.length > 0) {
    // ONNX Runtime reads this setting as names separated by semicolons.
    sessionOptions.extra = { optimization: { disable_specified_optimizers: model.disabledGraphOptimizers.join(';') } };
  }
  const session = await ort.InferenceSession.create(file.bytes, sessionOptions);
  const sessionMilliseconds = performance.now() - start;

  start = performance.now();
  const selfTest = await runSelfTest(session, model, tokenizer, checkReport as CheckReport);
  const selfTestMilliseconds = performance.now() - start;

  const report: LoadReport = {
    model: key,
    backend,
    fileUrl: fileUrl(model, 'model.onnx'),
    fileSha256: model.fileSha256,
    source: file.source,
    cache: file.cache,
    storage: await storageReport(),
    adapter:
      adapter === null
        ? null
        : {
            vendor: adapter.info.vendor,
            architecture: adapter.info.architecture,
            device: adapter.info.device,
            description: adapter.info.description,
          },
    versions: {
      onnxruntimeWeb: ort.env.versions.web ?? 'unknown',
      tokenizers: packageJson.dependencies['@huggingface/tokenizers'],
    },
    crossOriginIsolated: self.crossOriginIsolated,
    wasmThreads: ort.env.wasm.numThreads ?? 1,
    timingsMilliseconds: {
      ...file.timingsMilliseconds,
      tokenizer: tokenizerMilliseconds,
      session: sessionMilliseconds,
      selfTest: selfTestMilliseconds,
      total: performance.now() - totalStart,
    },
    selfTest,
  };

  if (!selfTest.passed) {
    await session.release();
    postStatus({ state: 'failed', model: key, backend, message: 'self-test failed' });
    throw new EngineFailure('self-test-failed', `${model.label} failed its self-test: ${selfTest.failures.join('; ')}`, report);
  }

  loaded = { model, backend, session, tokenizer };
  postStatus({ state: 'ready', model: key, backend });
  return report;
}

function tokenize(text: string): TokenizeResult {
  if (loaded === null) throw new EngineFailure('model-not-ready', 'no model is loaded');
  return { ...loaded.tokenizer.encodePrompt(text), model: loaded.model.key, startTokenCount: loaded.model.startTokenIds.length };
}

async function handleRequest(request: EngineRequest): Promise<void> {
  try {
    switch (request.type) {
      case 'load':
        workerScope.postMessage({ type: 'loaded', request: request.request, report: await loadModel(request.model) });
        return;
      case 'tokenize':
        workerScope.postMessage({ type: 'tokenized', request: request.request, result: tokenize(request.text) });
        return;
      default:
        throw new EngineFailure('invalid-request', `unknown request type ${String((request as { type: unknown }).type)}`);
    }
  } catch (error) {
    const failure =
      error instanceof EngineFailure
        ? error
        : new EngineFailure(error instanceof DownloadError ? 'download-failed' : 'engine-failure', describeError(error));
    if (failure.code === 'download-failed' || failure.code === 'engine-failure') {
      postStatus({ state: 'failed', message: failure.message });
    }
    workerScope.postMessage({
      type: 'error',
      request: request.request,
      error: { code: failure.code, message: failure.message, report: failure.report },
    });
  }
}

workerScope.addEventListener('message', (event) => {
  const request = event.data;
  queue = queue.then(() => handleRequest(request));
});

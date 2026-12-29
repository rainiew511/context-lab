import * as ort from 'onnxruntime-web/webgpu';
import packageJson from '../../package.json';
import { analyzePrompt, continueRunNumbers, isEverythingOnTwin, nextTokensOf, runEverythingOn, runLens, runModel, type LoadedModel, type StoredRun } from './analyze';
import { allHeadRows, attentionMatrix, attentionRow, bucketShares, headThumbnails, selectionProblem, type HeadSelection } from './attention';
import { EngineFailure, isOutOfMemory } from './errors';
import { generationProblem, pickToken } from './generate';
import { lensProblem, lensResult, type LensResult } from './lens';
import { checkTokenLimits } from './limits';
import type {
  AttentionMatrixResult,
  AttentionRowResult,
  AttentionRowsResult,
  AttentionThumbsResult,
  EngineError,
  EngineRequest,
  EngineResponse,
  GenerateRequest,
  GenerateResult,
  LoadReport,
  NextTokens,
  ProbabilitiesResult,
  StatusMessage,
  TokenizeResult,
} from './messages';
import { CACHE_NAME, DOWNLOAD_IDLE_MILLISECONDS, DownloadError, describeError, fetchWithin, readBody, readModelFile } from './modelFiles';
import { MODELS, fileUrl, type Backend, type ModelEntry, type ModelKey } from './models';
import { logProbabilities } from './probabilities';
import { RunStore, type StoreChanges } from './runStore';
import { runSelfTest, type CheckReport } from './selfTest';
import { openChecked, openOnFirstWorking } from './session';
import { isEverythingOn } from './switches';
import { ModelTokenizer } from './tokenize';

interface WorkerScope {
  postMessage(message: EngineResponse, transfer?: Transferable[]): void;
  addEventListener(type: 'message', listener: (event: MessageEvent<EngineRequest>) => void): void;
}

interface QueuedRequest {
  readonly request: Exclude<EngineRequest, { readonly type: 'cancel' }>;
  readonly receivedAt: number;
}

const workerScope = self as unknown as WorkerScope;

// One thread for the CPU backend: threads need cross-origin isolation headers, which GitHub Pages can't send.
ort.env.wasm.numThreads = 1;
ort.env.logLevel = 'warning';

let loaded: LoadedModel | null = null;
/** Said with the ready status while the loaded model runs on the CPU because WebGPU failed; null otherwise. */
let fallbackNote: string | null = null;
/** The GPU device whose loss the worker reports: the one its WebGPU session uses. */
let watchedDevice: GPUDevice | null = null;
/** Set when the browser tests destroy the device, so that destroying it counts as losing it. */
let losingDeviceOnPurpose = false;
/** Set when the browser tests ask for the next WebGPU self-test to fail. */
let failingWebGpuSelfTestOnPurpose = false;
const tokenizers = new Map<ModelKey, ModelTokenizer>();
const runs = new RunStore<StoredRun>();
/** The latest logit lens: its run, its token and each row's log-probabilities, so another read there runs nothing. */
let latestLens: { readonly runId: string; readonly position: number; readonly rows: readonly Float32Array[] } | null = null;
const queue: QueuedRequest[] = [];
let working = false;

function postReady(): void {
  if (loaded !== null) postStatus({ state: 'ready', model: loaded.model.key, backend: loaded.backend, message: fallbackNote ?? undefined });
}

function postStatus(status: Partial<Omit<StatusMessage, 'type' | 'queueLength'>> & Pick<StatusMessage, 'state'>): void {
  workerScope.postMessage({
    type: 'status',
    state: status.state,
    model: status.model ?? null,
    backend: status.backend ?? null,
    receivedBytes: status.receivedBytes ?? null,
    totalBytes: status.totalBytes ?? null,
    message: status.message ?? null,
    queueLength: queue.length,
  });
}

/**
 * One of the model's side files as JSON. Its URL names a fixed commit, so a copy in Cache Storage never goes out of
 * date: the copy is read when present, else the file is downloaded and stored once it parses, so a cached model loads
 * without reaching Hugging Face (DESIGN.md section 10). A stored copy that doesn't parse is deleted and downloaded
 * again; a failed store is ignored, as for the model file.
 */
async function readSideFile(url: string, signal: AbortSignal): Promise<unknown> {
  const cache = await caches.open(CACHE_NAME).catch(() => null);
  const cached = cache === null ? undefined : await cache.match(url).catch(() => undefined);
  if (cached !== undefined) {
    try {
      return JSON.parse(await cached.text());
    } catch {
      await cache?.delete(url).catch(() => false);
    }
  }
  const response = await fetchWithin(url, signal, DOWNLOAD_IDLE_MILLISECONDS);
  if (!response.ok) throw new DownloadError(`HTTP ${response.status} for ${url}`);
  const bytes = await readBody(response, url, DOWNLOAD_IDLE_MILLISECONDS);
  let parsed: unknown;
  try {
    parsed = JSON.parse(new TextDecoder().decode(bytes));
  } catch (error) {
    throw new DownloadError(`could not read ${url} (${describeError(error)})`);
  }
  await cache?.put(url, new Response(bytes, { headers: { 'Content-Type': 'application/json' } })).catch(() => undefined);
  return parsed;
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

/**
 * Tells the page when the GPU device that the WebGPU backend uses is lost, so the page can start a new engine
 * (DESIGN.md section 13). ONNX Runtime destroys its device itself when it releases a model's session, which the
 * browser reports as "destroyed"; only a loss for another reason, or the tests' own destroying, counts.
 */
async function watchDevice(): Promise<void> {
  const device = await ort.env.webgpu.device;
  if (device === watchedDevice) return;
  watchedDevice = device;
  void device.lost.then((info) => {
    if (info.reason === 'destroyed' && !losingDeviceOnPurpose) return;
    workerScope.postMessage({ type: 'deviceLost', reason: info.reason, message: info.message });
  });
}

function sessionOptions(model: ModelEntry, backend: Backend): ort.InferenceSession.SessionOptions {
  const options: ort.InferenceSession.SessionOptions = { executionProviders: [backend] };
  if (model.disabledGraphOptimizers.length > 0) {
    // ONNX Runtime reads this setting as names separated by semicolons.
    options.extra = { optimization: { disable_specified_optimizers: model.disabledGraphOptimizers.join(';') } };
  }
  return options;
}

/** The model file and its side files, fetched together; when one fails, the others stop and send no more progress. */
async function fetchModelFiles(model: ModelEntry, backend: Backend) {
  const controller = new AbortController();
  try {
    return await Promise.all([
      readModelFile(
        model,
        (receivedBytes, totalBytes) => {
          if (!controller.signal.aborted) postStatus({ state: 'downloading', model: model.key, backend, receivedBytes, totalBytes });
        },
        controller.signal,
      ),
      // Every version of a model has the original's tokenizer, so its files come from the original's commit and stay cached once.
      readSideFile(fileUrl(MODELS[model.family], 'tokenizer.json'), controller.signal),
      readSideFile(fileUrl(MODELS[model.family], 'tokenizer_config.json'), controller.signal),
      readSideFile(fileUrl(model, model.checkFile), controller.signal),
    ]);
  } catch (error) {
    controller.abort();
    throw error;
  }
}

/**
 * Downloads or reads the model, creates its session and runs the self-test; one model is loaded at a time. A model
 * that can also run on the CPU goes there when its WebGPU session can't be created or misses its self-test (DESIGN.md section 10).
 */
async function loadModel(key: ModelKey): Promise<LoadReport> {
  const model = MODELS[key] as ModelEntry | undefined;
  if (model === undefined) throw new EngineFailure('unknown-model', `unknown model ${String(key)}`);
  const totalStart = performance.now();

  postStatus({ state: 'checking-webgpu', model: key });
  const adapter = 'gpu' in navigator ? await navigator.gpu.requestAdapter() : null;
  const backends = adapter !== null ? model.backends : model.backends.filter((backend) => backend !== 'webgpu');
  const [firstBackend] = backends;
  if (firstBackend === undefined) {
    postStatus({ state: 'unavailable', model: key, message: `${model.label} needs WebGPU` });
    throw new EngineFailure('needs-webgpu', `${model.label} needs WebGPU, which this browser doesn't offer`);
  }

  if (loaded !== null) {
    await loaded.session.release();
    loaded = null;
  }
  latestLens = null;
  fallbackNote = null;

  postStatus({ state: 'loading', model: key, backend: firstBackend });
  const [file, tokenizerJson, tokenizerConfig, checkReport] = await fetchModelFiles(model, firstBackend);

  postStatus({ state: 'loading', model: key, backend: firstBackend });
  const start = performance.now();
  const tokenizer = ModelTokenizer.fromFiles(model, tokenizerJson, tokenizerConfig);
  tokenizers.set(key, tokenizer);
  const tokenizerMilliseconds = performance.now() - start;

  const { backend, opened, fallback } = await openOnFirstWorking(backends, (candidate) => {
    postStatus({ state: 'loading', model: key, backend: candidate });
    return openChecked(
      () => ort.InferenceSession.create(file.bytes, sessionOptions(model, candidate)),
      async (session) => {
        if (candidate === 'webgpu') await watchDevice();
        const result = await runSelfTest(session, model, tokenizer, checkReport as CheckReport);
        if (candidate !== 'webgpu' || !failingWebGpuSelfTestOnPurpose) return result;
        failingWebGpuSelfTestOnPurpose = false;
        return { ...result, passed: false, failures: [...result.failures, 'made to fail by the browser tests'] };
      },
    );
  });
  const { selfTest } = opened;

  const adapterInfo =
    adapter === null
      ? null
      : {
          vendor: adapter.info.vendor,
          architecture: adapter.info.architecture,
          device: adapter.info.device,
          description: adapter.info.description,
        };
  const onnxruntimeWeb = ort.env.versions.web ?? 'unknown';
  const report: LoadReport = {
    model: key,
    backend,
    fileUrl: fileUrl(model, model.modelFile),
    fileSha256: model.fileSha256,
    source: file.source,
    cache: file.cache,
    storage: await storageReport(),
    adapter: adapterInfo,
    versions: { onnxruntimeWeb, tokenizers: packageJson.dependencies['@huggingface/tokenizers'] },
    crossOriginIsolated: self.crossOriginIsolated,
    wasmThreads: ort.env.wasm.numThreads ?? 1,
    timingsMilliseconds: {
      ...file.timingsMilliseconds,
      tokenizer: tokenizerMilliseconds,
      session: opened.sessionMilliseconds,
      selfTest: opened.selfTestMilliseconds,
      total: performance.now() - totalStart,
    },
    selfTest,
    fallback,
  };

  if (!opened.passed) {
    postStatus({ state: 'failed', model: key, backend, message: 'self-test failed' });
    throw new EngineFailure('self-test-failed', `${model.label} failed its self-test: ${selfTest.failures.join('; ')}`, report);
  }

  loaded = {
    model,
    backend,
    session: opened.session,
    tokenizer,
    adapter: adapterInfo === null ? null : { vendor: adapterInfo.vendor, architecture: adapterInfo.architecture },
    onnxruntimeWeb,
  };
  fallbackNote = fallback === null ? null : 'WebGPU failed here';
  postReady();
  return report;
}

function tokenize(text: string): TokenizeResult {
  if (loaded === null) throw new EngineFailure('model-not-ready', 'no model is loaded');
  return { ...loaded.tokenizer.encodePrompt(text), model: loaded.model.key, startTokenCount: loaded.model.startTokenIds.length };
}

/** The stored run, marked as just used. */
function runFor(runId: string): StoredRun {
  const run = runs.use(runId);
  if (run === 'dropped') throw new EngineFailure('run-dropped', `run ${runId} was dropped from the run store`);
  if (run === undefined) throw new EngineFailure('unknown-run', `there is no run ${runId}`);
  return run;
}

/**
 * The run's attention. When the run store dropped it, the same model file runs the run's token IDs again, and
 * the result is used only if its next-token probabilities match the stored ones within the model's tolerance (DESIGN.md section 9).
 */
async function attentionOf(run: StoredRun): Promise<{ readonly attention: readonly Float32Array[]; readonly recomputed: boolean }> {
  if (run.attention !== null) return { attention: run.attention, recomputed: false };
  const model = MODELS[run.identity.model];
  if (loaded === null || loaded.model.key !== model.key || loaded.model.fileSha256 !== run.identity.fileSha256) {
    throw new EngineFailure('model-not-ready', `${model.label} must be loaded to compute run ${run.runId}'s attention again`);
  }
  postStatus({ state: 'busy', model: loaded.model.key, backend: loaded.backend });
  const outputs = await runModel(
    loaded,
    run.tokens.map((token) => token.id),
    run.identity.switchedOff,
  );
  const again = logProbabilities(outputs.finalLogits);
  let largestDifference = 0;
  for (let id = 0; id < again.length; id++) {
    largestDifference = Math.max(largestDifference, Math.abs(Math.exp(again[id] as number) - Math.exp(run.finalLogProbabilities[id] as number)));
  }
  if (largestDifference > model.probabilityTolerance) {
    throw new EngineFailure(
      'engine-failure',
      `computing run ${run.runId} again gave next-token probabilities ${largestDifference.toExponential(2)} away from the stored ones, above ${model.probabilityTolerance}`,
    );
  }
  runs.restoreAttention(run, outputs.attention);
  return { attention: outputs.attention, recomputed: true };
}

/**
 * For a run with parts switched off, the same token IDs with every switch on: a run the store still holds, or a new
 * one, which keeps no attention (DESIGN.md section 11).
 */
async function everythingOnOf(run: StoredRun, topK: number): Promise<{ readonly everythingOn: { readonly runId: string; readonly next: NextTokens }; readonly changes: StoreChanges }> {
  if (loaded === null) throw new EngineFailure('model-not-ready', 'no model is loaded');
  let twin = runs.findNewest((candidate) => isEverythingOnTwin(candidate, run));
  let changes: StoreChanges = { droppedRunIds: [], attentionDroppedRunIds: [] };
  if (twin === undefined) {
    twin = await runEverythingOn(loaded, run);
    changes = runs.add(twin);
  }
  return { everythingOn: { runId: twin.runId, next: nextTokensOf(twin, topK, loaded.tokenizer, loaded.model.tokenCount) }, changes };
}

/**
 * The logit lens at one token of a run (DESIGN.md section 11): the latest lens when it is for the same run and token,
 * otherwise the run's token IDs again, with its switches, read back as the lens there. At the run's last token, the
 * last row must match the run's stored probabilities within the model's tolerance.
 */
async function lensOf(runId: string, position: number, tokenIds: readonly number[]): Promise<LensResult> {
  const run = runFor(runId);
  const model = MODELS[run.identity.model];
  const problem = lensProblem(position, tokenIds, run.tokens.length, model.tokenCount);
  if (problem !== null) throw new EngineFailure('invalid-request', problem);
  const tokenizer = tokenizers.get(model.key);
  if (tokenizer === undefined) throw new EngineFailure('model-not-ready', `${model.label}'s tokenizer is not loaded`);
  const reused = latestLens !== null && latestLens.runId === runId && latestLens.position === position;
  if (!reused) {
    if (loaded === null || loaded.model.key !== model.key || loaded.model.fileSha256 !== run.identity.fileSha256) {
      throw new EngineFailure('model-not-ready', `${model.label} must be loaded to read run ${runId}'s logit lens`);
    }
    postStatus({ state: 'busy', model: loaded.model.key, backend: loaded.backend });
    const rows = await runLens(
      loaded,
      run.tokens.map((token) => token.id),
      run.identity.switchedOff,
      position,
    );
    if (position === run.tokens.length - 1) {
      const last = rows.at(-1) as Float32Array;
      const tolerance = isEverythingOn(run.identity.switchedOff) ? model.probabilityTolerance : model.switchedOffProbabilityTolerance;
      let largestDifference = 0;
      for (let id = 0; id < last.length; id++) {
        largestDifference = Math.max(largestDifference, Math.abs(Math.exp(last[id] as number) - Math.exp(run.finalLogProbabilities[id] as number)));
      }
      if (largestDifference > tolerance) {
        throw new EngineFailure('engine-failure', `run ${runId}'s logit lens ends ${largestDifference.toExponential(2)} away from its stored probabilities, above ${tolerance}`);
      }
    }
    latestLens = { runId, position, rows };
  }
  const { rows } = latestLens as NonNullable<typeof latestLens>;
  return lensResult(runId, position, rows, tokenIds, (id) => tokenizer.piece(id), model.tokenCount, reused);
}

function lineageOfCards(run: StoredRun): Map<string, string> {
  return new Map(run.segments.flatMap((segment) => (segment.kind === 'card' && segment.cardId && segment.lineageId ? [[segment.cardId, segment.lineageId] as const] : [])));
}

/** The exact attention row of one head at a position, with each bucket's share (DESIGN.md section 9). */
async function attentionRowOf(runId: string, position: number, selection: HeadSelection): Promise<AttentionRowResult> {
  const run = runFor(runId);
  const model = MODELS[run.identity.model];
  const tokens = run.tokens.length;
  if (!Number.isInteger(position) || position < 0 || position >= tokens) throw new EngineFailure('invalid-request', `the position must be from 0 to ${tokens - 1}`);
  const problem = selectionProblem(selection, model.layers, model.heads);
  if (problem !== null) throw new EngineFailure('invalid-request', problem);
  const { attention, recomputed } = await attentionOf(run);
  const row = attentionRow(attention, tokens, selection, position);
  let sum = 0;
  for (const value of row) sum += value;
  return { run: runId, position, selection, row, shares: bucketShares(row, run.tokens, lineageOfCards(run)), sum, recomputed };
}

/** Every head's exact row at a position, in one array (DESIGN.md section 11). */
async function attentionRowsOf(runId: string, position: number): Promise<AttentionRowsResult> {
  const run = runFor(runId);
  const model = MODELS[run.identity.model];
  const tokens = run.tokens.length;
  if (!Number.isInteger(position) || position < 0 || position >= tokens) throw new EngineFailure('invalid-request', `the position must be from 0 to ${tokens - 1}`);
  const { attention, recomputed } = await attentionOf(run);
  return { run: runId, position, layers: model.layers, heads: model.heads, tokens, rows: allHeadRows(attention, model.heads, tokens, position), recomputed };
}

async function attentionMatrixOf(runId: string, layer: number, head: number): Promise<AttentionMatrixResult> {
  const run = runFor(runId);
  const model = MODELS[run.identity.model];
  const problem = selectionProblem({ layer, head }, model.layers, model.heads);
  if (problem !== null) throw new EngineFailure('invalid-request', problem);
  const { attention, recomputed } = await attentionOf(run);
  const tokens = run.tokens.length;
  return { run: runId, layer, head, tokens, values: attentionMatrix(attention, tokens, layer, head), recomputed };
}

async function attentionThumbsOf(runId: string, largest: number | undefined): Promise<AttentionThumbsResult> {
  if (largest !== undefined && !(Number.isInteger(largest) && largest >= 1)) throw new EngineFailure('invalid-request', 'the thumbnail size must be a whole number from 1');
  const run = runFor(runId);
  const model = MODELS[run.identity.model];
  const { attention, recomputed } = await attentionOf(run);
  const { size, data } = headThumbnails(attention, model.heads, run.tokens.length, largest);
  return { run: runId, layers: model.layers, heads: model.heads, size, data, recomputed };
}

/**
 * The next token for the run's sequence, picked from the run's stored next-token probabilities, which are the
 * forward pass over the same token IDs; and the whole continuation decoded (DESIGN.md section 7).
 */
function generate(request: GenerateRequest): GenerateResult {
  const run = runFor(request.run);
  const model = MODELS[run.identity.model];
  const tokenizer = tokenizers.get(model.key);
  if (tokenizer === undefined) throw new EngineFailure('model-not-ready', `${model.label}'s tokenizer is not loaded`);
  const problem = generationProblem(request);
  if (problem !== null) throw new EngineFailure('invalid-request', problem);
  const generated = run.identity.continuationIds;
  if (generated.at(-1) === model.endOfTextId) throw new EngineFailure('invalid-request', 'the continuation ends with end of text; remove that token to generate more');
  const startCount = run.identity.startTokenIds.length;
  const limits = checkTokenLimits(startCount, run.tokens.length - startCount - generated.length, generated.length + 1);
  if (!limits.ok) throw new EngineFailure('over-token-limit', limits.message, null, limits.limit);
  const { id, p } = pickToken(run.finalLogProbabilities, request, model.tokenCount);
  const continuationIds = [...generated, id];
  return {
    request: request.request,
    token: { id, piece: tokenizer.piece(id), isEndOfText: id === model.endOfTextId },
    p,
    continuationIds,
    decoded: tokenizer.decodeContinuation(continuationIds),
  };
}

/** Probabilities at a run's final position for any token IDs, from the run's stored log-probabilities (DESIGN.md section 9). */
function probabilities(runId: string, tokenIds: readonly number[]): ProbabilitiesResult {
  const run = runFor(runId);
  const logProbabilities = run.finalLogProbabilities;
  const tokenizer = tokenizers.get(run.identity.model);
  const items = tokenIds.map((id) => {
    if (!Number.isInteger(id) || id < 0 || id >= MODELS[run.identity.model].tokenCount) {
      throw new EngineFailure('invalid-request', `${String(id)} is not a token ID of ${MODELS[run.identity.model].label}`);
    }
    const logp = logProbabilities[id] as number;
    let higher = 0;
    for (const value of logProbabilities) if (value > logp) higher++;
    return { id, piece: tokenizer?.piece(id) ?? String(id), p: Math.exp(logp), logp, rank: higher + 1 };
  });
  return { run: runId, position: run.tokens.length - 1, items };
}

function errorFor(request: QueuedRequest['request'], error: unknown): EngineError {
  if (error instanceof EngineFailure) return { code: error.code, message: error.message, report: error.report, limit: error.limit };
  if (isOutOfMemory(error)) {
    const key = 'model' in request ? request.model : loaded?.model.key;
    const label = key === undefined ? 'The model' : MODELS[key].label;
    const suggestion = key !== undefined && key !== 'gpt2' ? '; GPT-2 needs less memory' : '';
    return { code: 'out-of-memory', message: `${label} ran out of memory${suggestion} (${describeError(error)})`, report: null, limit: null };
  }
  const code = error instanceof DownloadError ? 'download-failed' : 'engine-failure';
  return { code, message: describeError(error), report: null, limit: null };
}

async function handleRequest({ request, receivedAt }: QueuedRequest): Promise<void> {
  const queueMilliseconds = performance.now() - receivedAt;
  try {
    switch (request.type) {
      case 'load':
        workerScope.postMessage({ type: 'loaded', request: request.request, report: await loadModel(request.model) });
        return;
      case 'tokenize':
        workerScope.postMessage({ type: 'tokenized', request: request.request, result: tokenize(request.text) });
        return;
      case 'analyze': {
        if (loaded === null || loaded.model.key !== request.model) {
          throw new EngineFailure('model-not-ready', `${MODELS[request.model]?.label ?? String(request.model)} is not loaded`);
        }
        postStatus({ state: 'busy', model: loaded.model.key, backend: loaded.backend });
        const { run, result } = await analyzePrompt(loaded, request, queueMilliseconds);
        const changes = runs.add(run);
        const compared = isEverythingOn(run.identity.switchedOff) ? null : await everythingOnOf(run, request.topK);
        workerScope.postMessage({
          type: 'analyzed',
          request: request.request,
          result: {
            ...result,
            everythingOn: compared?.everythingOn ?? null,
            attention: { ...result.attention, retained: run.attention !== null },
            store: {
              runs: runs.size,
              retainedAttentionBytes: runs.retainedAttentionBytes(),
              droppedRunIds: [...changes.droppedRunIds, ...(compared?.changes.droppedRunIds ?? [])],
              attentionDroppedRunIds: [...changes.attentionDroppedRunIds, ...(compared?.changes.attentionDroppedRunIds ?? [])],
            },
          },
        });
        return;
      }
      case 'probs':
        workerScope.postMessage({ type: 'probabilities', request: request.request, result: probabilities(request.run, request.tokenIds) });
        return;
      case 'attentionRow': {
        const result = await attentionRowOf(request.run, request.position, request.selection);
        workerScope.postMessage({ type: 'attentionRow', request: request.request, result }, [result.row.buffer]);
        return;
      }
      case 'attentionRows': {
        const result = await attentionRowsOf(request.run, request.position);
        workerScope.postMessage({ type: 'attentionRows', request: request.request, result }, [result.rows.buffer]);
        return;
      }
      case 'attentionMatrix': {
        const result = await attentionMatrixOf(request.run, request.layer, request.head);
        workerScope.postMessage({ type: 'attentionMatrix', request: request.request, result }, [result.values.buffer]);
        return;
      }
      case 'attentionThumbs': {
        const result = await attentionThumbsOf(request.run, request.size);
        workerScope.postMessage({ type: 'attentionThumbs', request: request.request, result }, [result.data.buffer]);
        return;
      }
      case 'lens':
        workerScope.postMessage({ type: 'lens', request: request.request, result: await lensOf(request.run, request.position, request.tokenIds) });
        return;
      case 'generate':
        workerScope.postMessage({ type: 'generated', request: request.request, result: generate(request) });
        return;
      case 'loseDevice':
        if (loaded?.backend !== 'webgpu') throw new EngineFailure('invalid-request', 'the engine has no GPU device to lose');
        losingDeviceOnPurpose = true;
        (await ort.env.webgpu.device).destroy();
        return;
      case 'failNextWebGpuSelfTest':
        failingWebGpuSelfTestOnPurpose = true;
        return;
      default:
        throw new EngineFailure('invalid-request', `unknown request type ${String((request as { type: unknown }).type)}`);
    }
  } catch (error) {
    const engineError = errorFor(request, error);
    const failedLoad = request.type === 'load' && engineError.code === 'out-of-memory';
    if (engineError.code === 'download-failed' || engineError.code === 'engine-failure' || failedLoad) {
      postStatus({ state: 'failed', model: request.type === 'load' ? request.model : loaded?.model.key, message: engineError.message });
    }
    workerScope.postMessage({ type: 'error', request: request.request, error: engineError });
  }
}

/** Works through the queue one request at a time, which bounds peak memory (DESIGN.md section 10). */
async function work(): Promise<void> {
  if (working) return;
  working = true;
  for (let next = queue.shift(); next !== undefined; next = queue.shift()) await handleRequest(next);
  working = false;
  postReady();
}

/** Drops a request that is still waiting; one that has started finishes normally. */
function cancel(request: Extract<EngineRequest, { readonly type: 'cancel' }>): void {
  const index = queue.findIndex((queued) => queued.request.request.id === request.target);
  const [removed] = index >= 0 ? queue.splice(index, 1) : [];
  if (removed !== undefined) {
    workerScope.postMessage({
      type: 'error',
      request: removed.request.request,
      error: { code: 'cancelled', message: 'cancelled before it started', report: null, limit: null },
    });
  }
  workerScope.postMessage({ type: 'cancelled', request: request.request, found: removed !== undefined });
}

workerScope.addEventListener('message', (event) => {
  const request = event.data;
  if (request.type === 'cancel') {
    cancel(request);
    return;
  }
  if (request.type === 'continueRunNumbers') {
    continueRunNumbers(request.after);
    return;
  }
  queue.push({ request, receivedAt: performance.now() });
  if (working && loaded !== null) postStatus({ state: 'busy', model: loaded.model.key, backend: loaded.backend });
  void work();
});

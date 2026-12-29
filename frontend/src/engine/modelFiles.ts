import { fileUrl, type ModelEntry } from './models';

export const CACHE_NAME = 'context-lab-models-v1';
const PROGRESS_INTERVAL_MILLISECONDS = 200;
/** A download that receives nothing for this long fails, in milliseconds, so a stalled connection can't hold the engine. */
export const DOWNLOAD_IDLE_MILLISECONDS = 30_000;

export interface ModelFile {
  readonly bytes: Uint8Array<ArrayBuffer>;
  readonly source: 'network' | 'cache';
  readonly cache: { readonly stored: boolean; readonly detail: string };
  readonly timingsMilliseconds: Readonly<Record<string, number>>;
}

export type ProgressListener = (receivedBytes: number, totalBytes: number) => void;

export class DownloadError extends Error {
  override readonly name = 'DownloadError';
}

export function describeError(error: unknown): string {
  return error instanceof Error ? `${error.name}: ${error.message}` : String(error);
}

export async function sha256Hex(bytes: Uint8Array<ArrayBuffer>): Promise<string> {
  const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
  return Array.from(digest, (byte) => byte.toString(16).padStart(2, '0')).join('');
}

/**
 * Returns the model file from Cache Storage when a copy with the right SHA-256 is there. Otherwise, or when the copy
 * can't be read, downloads it, checks its size and SHA-256, and stores it; a failed store is reported, not thrown.
 * Aborting the signal stops the download.
 */
export async function readModelFile(
  model: ModelEntry,
  onProgress: ProgressListener,
  signal?: AbortSignal,
  idleMilliseconds: number = DOWNLOAD_IDLE_MILLISECONDS,
): Promise<ModelFile> {
  const url = fileUrl(model, model.modelFile);
  const timings: Record<string, number> = {};
  let cache: Cache | null = null;
  let cacheDetail = '';
  try {
    cache = await caches.open(CACHE_NAME);
  } catch (error) {
    cacheDetail = `Cache Storage unavailable (${describeError(error)}); `;
  }

  if (cache !== null) {
    try {
      const cached = await cache.match(url);
      if (cached !== undefined) {
        let start = performance.now();
        const bytes = new Uint8Array(await cached.arrayBuffer());
        timings.cacheRead = performance.now() - start;
        start = performance.now();
        const sha256 = bytes.byteLength === model.fileBytes ? await sha256Hex(bytes) : null;
        timings.hash = performance.now() - start;
        if (sha256 === model.fileSha256) {
          return { bytes, source: 'cache', cache: { stored: true, detail: 'read from Cache Storage' }, timingsMilliseconds: timings };
        }
        await cache.delete(url);
        cacheDetail = 'the cached copy did not match its SHA-256 and was deleted; ';
      }
    } catch (error) {
      cacheDetail = `the cached copy could not be read (${describeError(error)}); `;
    }
  }

  let start = performance.now();
  const bytes = await download(url, model.fileBytes, onProgress, signal, idleMilliseconds);
  timings.download = performance.now() - start;
  start = performance.now();
  const sha256 = await sha256Hex(bytes);
  timings.hash = performance.now() - start;
  if (sha256 !== model.fileSha256) {
    throw new DownloadError(`${model.label}: the downloaded file's SHA-256 is ${sha256}, expected ${model.fileSha256}`);
  }

  let stored = false;
  if (cache !== null) {
    start = performance.now();
    try {
      await cache.put(url, new Response(bytes, { headers: { 'Content-Type': 'application/octet-stream' } }));
      stored = true;
      cacheDetail += 'stored in Cache Storage';
    } catch (error) {
      cacheDetail += `not stored (${describeError(error)})`;
    }
    timings.cacheWrite = performance.now() - start;
  }
  return { bytes, source: 'network', cache: { stored, detail: cacheDetail }, timingsMilliseconds: timings };
}

/**
 * Deletes from Cache Storage the copies of the models' files from other commits than the ones the page loads, which
 * this page can't use (DESIGN.md section 10); returns how many it deleted.
 */
export async function deleteOtherCommits(models: readonly ModelEntry[]): Promise<number> {
  const cache = await caches.open(CACHE_NAME);
  let deleted = 0;
  for (const request of await cache.keys()) {
    // A repository holds every version of its model, each at the commit that added it.
    const sameRepository = models.filter((entry) => request.url.startsWith(`https://huggingface.co/${entry.repository}/resolve/`));
    if (sameRepository.length === 0 || sameRepository.some((entry) => request.url.startsWith(fileUrl(entry, '')))) continue;
    if (await cache.delete(request)) deleted++;
  }
  return deleted;
}

/**
 * The response to a request for the URL; when none arrives within the time, the request is aborted and a DownloadError
 * says so. Aborting the signal stops the request and the body's download.
 */
export async function fetchWithin(url: string, signal: AbortSignal | undefined, idleMilliseconds: number): Promise<Response> {
  const controller = new AbortController();
  const stop = () => controller.abort(signal?.reason);
  if (signal?.aborted === true) stop();
  else signal?.addEventListener('abort', stop, { once: true });
  let timedOut = false;
  const timer = setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, idleMilliseconds);
  try {
    return await fetch(url, { signal: controller.signal });
  } catch (error) {
    throw new DownloadError(timedOut ? `no response from ${url} for ${Math.round(idleMilliseconds / 1000)} s` : `could not reach ${url} (${describeError(error)})`);
  } finally {
    clearTimeout(timer);
  }
}

/** The response's whole body; when nothing arrives for the time, the download is cancelled and a DownloadError says so. */
export async function readBody(response: Response, url: string, idleMilliseconds: number): Promise<Uint8Array<ArrayBuffer>> {
  if (response.body === null) return new Uint8Array(0);
  const reader = response.body.getReader();
  const chunks: Uint8Array[] = [];
  let received = 0;
  for (;;) {
    let chunk: ReadableStreamReadResult<Uint8Array>;
    try {
      chunk = await nextChunk(reader, idleMilliseconds, () => `the download of ${url} stopped after ${received} bytes`);
    } catch (error) {
      if (error instanceof DownloadError) throw error;
      throw new DownloadError(`the download of ${url} stopped after ${received} bytes (${describeError(error)})`);
    }
    if (chunk.done) break;
    chunks.push(chunk.value);
    received += chunk.value.byteLength;
  }
  const bytes = new Uint8Array(received);
  let offset = 0;
  for (const chunk of chunks) {
    bytes.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return bytes;
}

/** The reader's next chunk; when none arrives within the time, the reader is cancelled and a DownloadError says so. */
async function nextChunk(
  reader: ReadableStreamDefaultReader<Uint8Array>,
  idleMilliseconds: number,
  describe: () => string,
): Promise<ReadableStreamReadResult<Uint8Array>> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  const idle = new Promise<never>((_, reject) => {
    timer = setTimeout(() => {
      reject(new DownloadError(`${describe()}: nothing arrived for ${Math.round(idleMilliseconds / 1000)} s`));
      void reader.cancel().catch(() => undefined);
    }, idleMilliseconds);
  });
  try {
    return await Promise.race([reader.read(), idle]);
  } finally {
    clearTimeout(timer);
  }
}

async function download(
  url: string,
  expectedBytes: number,
  onProgress: ProgressListener,
  signal: AbortSignal | undefined,
  idleMilliseconds: number,
): Promise<Uint8Array<ArrayBuffer>> {
  const response = await fetchWithin(url, signal, idleMilliseconds);
  if (!response.ok || response.body === null) throw new DownloadError(`HTTP ${response.status} for ${url}`);

  const bytes = new Uint8Array(expectedBytes);
  const reader = response.body.getReader();
  let received = 0;
  let lastProgress = 0;
  for (;;) {
    let chunk: ReadableStreamReadResult<Uint8Array>;
    try {
      chunk = await nextChunk(reader, idleMilliseconds, () => `the download of ${url} stopped after ${received} of ${expectedBytes} bytes`);
    } catch (error) {
      if (error instanceof DownloadError) throw error;
      throw new DownloadError(`the download of ${url} stopped after ${received} of ${expectedBytes} bytes (${describeError(error)})`);
    }
    const { done, value } = chunk;
    if (done) break;
    if (received + value.byteLength > expectedBytes) {
      await reader.cancel();
      throw new DownloadError(`${url} is larger than the expected ${expectedBytes} bytes`);
    }
    bytes.set(value, received);
    received += value.byteLength;
    const now = performance.now();
    if (now - lastProgress >= PROGRESS_INTERVAL_MILLISECONDS) {
      onProgress(received, expectedBytes);
      lastProgress = now;
    }
  }
  onProgress(received, expectedBytes);
  if (received !== expectedBytes) throw new DownloadError(`received ${received} bytes of ${url}, expected ${expectedBytes}`);
  return bytes;
}

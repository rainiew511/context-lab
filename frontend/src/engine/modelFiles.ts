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
  const url = fileUrl(model, 'model.onnx');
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
  let response: Response;
  try {
    response = await fetch(url, { signal });
  } catch (error) {
    throw new DownloadError(`could not reach ${url} (${describeError(error)})`);
  }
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

import { afterEach, describe, expect, it, vi } from 'vitest';
import { DownloadError, deleteOtherCommits, fetchWithin, readBody, readModelFile, sha256Hex } from './modelFiles';
import { MODELS, fileUrl, type ModelEntry } from './models';

const BYTES = Uint8Array.from({ length: 64 }, (_, index) => index);

/** GPT-2's entry with a 64-byte file in place of the real one. */
async function smallModel(): Promise<ModelEntry> {
  return { ...MODELS.gpt2, fileBytes: BYTES.byteLength, fileSha256: await sha256Hex(BYTES) };
}

/** A body that sends the first bytes and then nothing more, without ending; it errors when the signal aborts. */
function stalledBody(sentBytes: number, signal?: AbortSignal): ReadableStream<Uint8Array> {
  let sent = false;
  return new ReadableStream<Uint8Array>({
    pull(controller) {
      if (!sent) {
        sent = true;
        controller.enqueue(BYTES.slice(0, sentBytes));
        return;
      }
      return new Promise<void>((resolve) => {
        signal?.addEventListener('abort', () => {
          controller.error(new DOMException('The operation was aborted.', 'AbortError'));
          resolve();
        });
      });
    },
  });
}

/** Cache Storage whose open, match and put behave as given; put stores nothing. */
function stubCaches(match: () => Promise<Response | undefined>) {
  vi.stubGlobal('caches', { open: async () => ({ match, put: async () => undefined, delete: async () => true }) });
}

afterEach(() => {
  vi.unstubAllGlobals();
});

describe('readModelFile (DESIGN.md section 10)', () => {
  it('downloads the file when the cached copy cannot be read', async () => {
    stubCaches(() => Promise.reject(new DOMException('Unexpected internal error.', 'UnknownError')));
    const fetches: string[] = [];
    vi.stubGlobal('fetch', async (url: string) => {
      fetches.push(url);
      return new Response(BYTES.slice());
    });
    const file = await readModelFile(await smallModel(), () => undefined);
    expect(file.source).toBe('network');
    expect(Array.from(file.bytes)).toEqual(Array.from(BYTES));
    expect(file.cache.detail).toContain('the cached copy could not be read (UnknownError: Unexpected internal error.)');
    expect(fetches).toHaveLength(1);
  });

  it('fails a download that receives nothing for the idle time', async () => {
    stubCaches(async () => undefined);
    vi.stubGlobal('fetch', async () => new Response(stalledBody(16)));
    const reading = readModelFile(await smallModel(), () => undefined, undefined, 50);
    await expect(reading).rejects.toBeInstanceOf(DownloadError);
    await expect(reading).rejects.toThrow(/stopped after 16 of 64 bytes: nothing arrived for 0 s/);
  });

  it('stops the download when its signal aborts', async () => {
    stubCaches(async () => undefined);
    let seenSignal: AbortSignal | undefined;
    vi.stubGlobal('fetch', async (_url: string, init?: RequestInit) => {
      seenSignal = init?.signal ?? undefined;
      return new Response(stalledBody(16, seenSignal));
    });
    const controller = new AbortController();
    const reading = readModelFile(await smallModel(), () => undefined, controller.signal);
    await vi.waitFor(() => expect(seenSignal).toBeDefined());
    controller.abort();
    expect(seenSignal?.aborted).toBe(true);
    await expect(reading).rejects.toThrow(/stopped after 16 of 64 bytes \(AbortError/);
  });
});

/** A fetch that never answers; it rejects when its signal aborts, as a browser's does. */
async function silentFetch(_url: string, init?: RequestInit): Promise<Response> {
  return new Promise((_, reject) => {
    init?.signal?.addEventListener('abort', () => reject(new DOMException('The operation was aborted.', 'AbortError')));
  });
}

describe('fetchWithin and readBody (DESIGN.md section 13)', () => {
  it('fails a request that gets no response for the idle time', async () => {
    vi.stubGlobal('fetch', silentFetch);
    const request = fetchWithin('https://example.test/tokenizer.json', undefined, 50);
    await expect(request).rejects.toBeInstanceOf(DownloadError);
    await expect(request).rejects.toThrow('no response from https://example.test/tokenizer.json for 0 s');
  });

  it('stops a request when its signal aborts, before the idle time', async () => {
    vi.stubGlobal('fetch', silentFetch);
    const controller = new AbortController();
    const request = fetchWithin('https://example.test/tokenizer.json', controller.signal, 60_000);
    controller.abort();
    await expect(request).rejects.toThrow(/could not reach https:\/\/example\.test\/tokenizer\.json \(AbortError/);
  });

  it('reads a whole body, and fails one that receives nothing for the idle time', async () => {
    expect(Array.from(await readBody(new Response(BYTES.slice()), 'https://example.test/check.json', 50))).toEqual(Array.from(BYTES));
    const reading = readBody(new Response(stalledBody(16)), 'https://example.test/check.json', 50);
    await expect(reading).rejects.toBeInstanceOf(DownloadError);
    await expect(reading).rejects.toThrow('the download of https://example.test/check.json stopped after 16 bytes: nothing arrived for 0 s');
  });
});

describe('deleteOtherCommits (DESIGN.md section 10)', () => {
  it("deletes copies of the models' files from other commits, and keeps the current files and anything else", async () => {
    const older = (repository: string, file: string) => `https://huggingface.co/${repository}/resolve/an-older-commit/${file}`;
    const urls = [
      fileUrl(MODELS.gpt2, 'model.onnx'),
      fileUrl(MODELS.gpt2, 'check.json'),
      older(MODELS.gpt2.repository, 'model.onnx'),
      older(MODELS.gpt2.repository, 'tokenizer.json'),
      older(MODELS['qwen3-base'].repository, 'model.onnx'),
      fileUrl(MODELS['qwen3-base'], 'model.onnx'),
      fileUrl(MODELS['gpt2-4bit'], 'model-4bit.onnx'),
      fileUrl(MODELS['qwen3-base-8bit'], 'check-8bit.json'),
      'https://huggingface.co/another/model/resolve/an-older-commit/model.onnx',
    ];
    const deleted: string[] = [];
    vi.stubGlobal('caches', {
      open: async () => ({
        keys: async () => urls.map((url) => new Request(url)),
        delete: async (request: Request) => {
          deleted.push(request.url);
          return true;
        },
      }),
    });
    expect(await deleteOtherCommits(Object.values(MODELS))).toBe(3);
    expect(deleted).toEqual([urls[2], urls[3], urls[4]]);
  });
});

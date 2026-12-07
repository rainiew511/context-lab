import { afterEach, describe, expect, it, vi } from 'vitest';
import { DownloadError, readModelFile, sha256Hex } from './modelFiles';
import { MODELS, type ModelEntry } from './models';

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
    await vi.waitFor(() => expect(seenSignal).toBe(controller.signal));
    controller.abort();
    await expect(reading).rejects.toThrow(/stopped after 16 of 64 bytes \(AbortError/);
  });
});

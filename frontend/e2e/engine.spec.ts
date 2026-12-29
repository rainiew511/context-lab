import { chromium, expect, test, type Page, type TestInfo } from '@playwright/test';
import fixture from '../../tools/fixtures/tokenizer.json' with { type: 'json' };
import type { LoadReport } from '../src/engine/messages';
import { CACHE_NAME } from '../src/engine/modelFiles';
import { MODELS, fileUrl, outputNames, type Backend, type FamilyKey } from '../src/engine/models';
import { ORIGIN, loadModel, openEngine, openProfile, reportOf, sharedProfile, summarize, watchContext } from './helpers';

/** Checks everything about a load except the self-test's probability comparison. */
function expectFileAndOutputs(report: LoadReport, model: FamilyKey, backend: Backend, source?: 'network' | 'cache'): void {
  expect(report.backend).toBe(backend);
  if (source !== undefined) expect(report.source).toBe(source);
  expect(report.fileSha256).toBe(MODELS[model].fileSha256);
  expect(report.selfTest.outputCount).toBe(outputNames(MODELS[model]).length);
  expect(report.selfTest.attentionOutputs).toBe(MODELS[model].layers);
  expect(report.selfTest.topFive.map((token) => token.actualId)).toEqual(report.selfTest.topFive.map((token) => token.expectedId));
  expect(report.selfTest.switchedOff.topFive).toHaveLength(5);
  expect(report.selfTest.switchedOff.topFive.map((token) => token.actualId)).toEqual(report.selfTest.switchedOff.topFive.map((token) => token.expectedId));
  expect(report.selfTest.lens.topFive).toHaveLength(5);
  expect(report.selfTest.lens.topFive.map((token) => token.actualId)).toEqual(report.selfTest.lens.topFive.map((token) => token.expectedId));
  expect(report.selfTest.lens.lastRowDifference).toBeLessThanOrEqual(report.selfTest.lens.tolerance);
}

function expectSelfTestPassed(report: LoadReport): void {
  expect(report.selfTest.failures).toEqual([]);
  expect(report.selfTest.passed).toBe(true);
}

/** Tokenizes the fixture strings in the page's worker and compares IDs and offsets with Python's. */
async function expectFixtureTokens(page: Page, model: FamilyKey): Promise<void> {
  const entries = fixture[model].strings;
  const texts = entries.flatMap((entry) => (entry.normalizer_changes_text ? [entry.text, entry.text.normalize('NFC')] : [entry.text]));
  const results = await page.evaluate(async (inputs) => {
    const engine = window.contextLabEngine;
    if (engine === undefined) throw new Error('the page has no engine test hook');
    const output = [];
    for (const text of inputs) {
      const result = await engine.tokenize(text);
      output.push(
        result.ok
          ? { ok: true, tokens: result.tokens.slice(result.startTokenCount).map((token) => ({ id: token.id, start: token.start, end: token.end })) }
          : { ok: false, reason: result.reason },
      );
    }
    return output;
  }, texts);

  let index = 0;
  for (const entry of entries) {
    if (entry.normalizer_changes_text) {
      expect(results[index++], 'text that NFC changes is refused').toEqual({ ok: false, reason: 'changed-by-normalization' });
    }
    const result = results[index++];
    expect(result?.ok, JSON.stringify(entry.text)).toBe(true);
    expect(result?.tokens?.map((token) => token.id), JSON.stringify(entry.text)).toEqual(entry.ids);
    expect(result?.tokens?.map((token) => [token.start, token.end]), JSON.stringify(entry.text)).toEqual(entry.byte_offsets);
  }
}

/** Loads a model on WebGPU in a fresh page, tokenizes the fixture if the model passed, then reloads the page and loads it from the cache. */
async function checkWebGpuModel(model: FamilyKey, testInfo: TestInfo): Promise<void> {
  const context = await chromium.launchPersistentContext(sharedProfile(testInfo), { channel: 'chrome', headless: true });
  const watched = watchContext(context);
  try {
    const firstPage = await openEngine(context);
    // Another test may have cached this model in the shared profile; this test's first load must download it.
    await firstPage.evaluate(
      async ({ cacheName, url }) => (await caches.open(cacheName)).delete(url),
      { cacheName: CACHE_NAME, url: fileUrl(MODELS[model], 'model.onnx') },
    );
    const first = await loadModel(firstPage, model);
    await summarize(`${model}, WebGPU, first load`, first, testInfo);
    const firstReport = reportOf(first);
    expectFileAndOutputs(firstReport, model, 'webgpu', 'network');
    expect(firstReport.cache.stored, firstReport.cache.detail).toBe(true);
    expect(firstReport.adapter).not.toBeNull();
    if (first.ok) await expectFixtureTokens(firstPage, model);
    await firstPage.close();

    const secondPage = await openEngine(context);
    const downloadsBefore = watched.modelDownloads.length;
    const second = await loadModel(secondPage, model);
    await summarize(`${model}, WebGPU, after reload`, second, testInfo);
    const secondReport = reportOf(second);
    expectFileAndOutputs(secondReport, model, 'webgpu', 'cache');
    expect(watched.modelDownloads.length, 'no second download').toBe(downloadsBefore);
    expect(watched.problems).toEqual([]);

    expectSelfTestPassed(firstReport);
    expectSelfTestPassed(secondReport);
  } finally {
    await context.close();
  }
}

test('GPT-2 on WebGPU in a worker: download, self-test, tokenizer, then the cache', async ({}, testInfo) => {
  await checkWebGpuModel('gpt2', testInfo);
});

test('Qwen on WebGPU in a worker: download, self-test, tokenizer, then the cache', async ({}, testInfo) => {
  await checkWebGpuModel('qwen3-base', testInfo);
});

test('CPU without WebGPU: GPT-2 runs single-threaded and Qwen reports that it needs WebGPU', async ({}, testInfo) => {
  const context = await chromium.launchPersistentContext(sharedProfile(testInfo), {
    channel: 'chrome',
    headless: true,
    args: ['--disable-gpu'],
  });
  const watched = watchContext(context);
  try {
    const page = await openEngine(context);
    const gpt2 = await loadModel(page, 'gpt2');
    await summarize('gpt2, CPU', gpt2, testInfo);
    const report = reportOf(gpt2);
    expectFileAndOutputs(report, 'gpt2', 'wasm');
    expect(report.adapter).toBeNull();
    expect(report.crossOriginIsolated).toBe(false);
    expect(report.wasmThreads).toBe(1);
    expectSelfTestPassed(report);

    const qwen = await loadModel(page, 'qwen3-base');
    await summarize('qwen3-base, CPU', qwen, testInfo);
    expect(qwen.ok).toBe(false);
    if (!qwen.ok) expect(qwen.code).toBe('needs-webgpu');
    expect(watched.problems).toEqual([]);
  } finally {
    await context.close();
  }
});

test('WebGPU that fails its self-test: GPT-2 goes to the CPU, which passes the same self-test (DESIGN.md section 10)', async ({}, testInfo) => {
  const context = await chromium.launchPersistentContext(sharedProfile(testInfo), { channel: 'chrome', headless: true });
  const watched = watchContext(context);
  try {
    const page = await openEngine(context);
    await page.evaluate(() => window.contextLabEngine?.failNextWebGpuSelfTest());
    const outcome = await loadModel(page, 'gpt2');
    await summarize('gpt2, WebGPU self-test made to fail', outcome, testInfo);
    const report = reportOf(outcome);
    expectFileAndOutputs(report, 'gpt2', 'wasm');
    expect(report.adapter).not.toBeNull();
    expect(report.fallback).toEqual({ from: 'webgpu', to: 'wasm', reason: expect.stringContaining('made to fail by the browser tests') });
    expectSelfTestPassed(report);
    expect(watched.problems).toEqual([]);
  } finally {
    await context.close();
  }
});

test('Incognito-style profile: records the quota, and GPT-2 still loads when Cache Storage is full', async ({}, testInfo) => {
  const browser = await chromium.launch({ channel: 'chrome', headless: true });
  const context = await browser.newContext();
  const watched = watchContext(context);
  try {
    const page = await openEngine(context);
    const quotaBytes = await page.evaluate(async () => (await navigator.storage.estimate()).quota ?? null);
    console.log(`RESULT ${JSON.stringify({ label: 'incognito-style quota', quotaBytes })}`);

    const devtools = await context.newCDPSession(page);
    await devtools.send('Storage.overrideQuotaForOrigin', { origin: ORIGIN, quotaSize: 100_000_000 });
    const outcome = await loadModel(page, 'gpt2');
    await summarize('gpt2, WebGPU, 100 MB quota', outcome, testInfo);
    const report = reportOf(outcome);
    expectFileAndOutputs(report, 'gpt2', 'webgpu', 'network');
    expect(report.cache.stored, report.cache.detail).toBe(false);
    expectSelfTestPassed(report);
    expect(watched.problems).toEqual([]);
  } finally {
    await browser.close();
  }
});

test("Opening the page deletes copies of the model files from other commits, and keeps the current ones, each version's at its own commit (DESIGN.md section 10)", async ({}, testInfo) => {
  const context = await openProfile(testInfo);
  try {
    const page = await openEngine(context);
    const older = `https://huggingface.co/${MODELS.gpt2.repository}/resolve/an-older-commit/model.onnx`;
    const current = fileUrl(MODELS.gpt2, 'kept-by-the-browser-test.txt');
    const currentRounded = fileUrl(MODELS['gpt2-4bit'], 'kept-by-the-browser-test.txt');
    const cached = (url: string) => page.evaluate(async ({ cacheName, address }) => (await (await caches.open(cacheName)).match(address)) !== undefined, { cacheName: CACHE_NAME, address: url });
    await page.evaluate(
      async ({ cacheName, urls }) => {
        const cache = await caches.open(cacheName);
        for (const url of urls) await cache.put(url, new Response('a file the test stored'));
      },
      { cacheName: CACHE_NAME, urls: [older, current, currentRounded] },
    );
    expect(await cached(older)).toBe(true);
    await page.reload();
    await expect.poll(() => cached(older)).toBe(false);
    expect(await cached(current)).toBe(true);
    expect(await cached(currentRounded)).toBe(true);
    for (const url of [current, currentRounded]) await page.evaluate(async ({ cacheName, address }) => (await caches.open(cacheName)).delete(address), { cacheName: CACHE_NAME, address: url });
  } finally {
    await context.close();
  }
});

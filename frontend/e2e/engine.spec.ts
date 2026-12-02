import { chromium, expect, test, type BrowserContext, type Page, type TestInfo } from '@playwright/test';
import fixture from '../../tools/fixtures/tokenizer.json' with { type: 'json' };
import type { LoadReport } from '../src/engine/messages';
import { MODELS, type Backend, type ModelKey } from '../src/engine/models';

const ORIGIN = 'http://localhost:4173';
const PAGE_URL = `${ORIGIN}/context-lab/?engine-test`;

type LoadOutcome =
  | { readonly ok: true; readonly report: LoadReport }
  | { readonly ok: false; readonly code: string; readonly message: string; readonly report: LoadReport | null };

/** Watches a browser context: requests outside /context-lab/ on the site, failed requests and responses, model downloads and page errors. */
function watchContext(context: BrowserContext) {
  const problems: string[] = [];
  const modelDownloads: string[] = [];
  const report = (problem: string) => {
    problems.push(problem);
    console.log(`  problem: ${problem}`);
  };
  context.on('request', (request) => {
    const url = new URL(request.url());
    if (url.origin === ORIGIN && !url.pathname.startsWith('/context-lab/')) report(`request outside /context-lab/: ${url.pathname}`);
    if (url.pathname.endsWith('/model.onnx')) modelDownloads.push(url.pathname);
  });
  context.on('response', (response) => {
    if (response.status() >= 400) report(`HTTP ${response.status()} for ${response.url()}`);
  });
  context.on('requestfailed', (request) => {
    report(`request failed: ${request.url().split('?')[0]} (${request.failure()?.errorText ?? 'no error text'})`);
  });
  context.on('weberror', (error) => report(`page error: ${error.error().message}`));
  return { problems, modelDownloads };
}

async function openEngine(context: BrowserContext): Promise<Page> {
  const page = await context.newPage();
  page.on('console', (message) => {
    if (message.type() === 'error' && !message.text().includes('VerifyEachNodeIsAssignedToAnEp')) {
      console.log(`  browser console error: ${message.text()} (${message.location().url})`);
    }
  });
  await page.goto(PAGE_URL);
  await expect(page.getByText('Context Lab: engine check')).toBeVisible();
  return page;
}

async function loadModel(page: Page, model: ModelKey): Promise<LoadOutcome> {
  return page.evaluate(async (key) => {
    const engine = window.contextLabEngine;
    if (engine === undefined) throw new Error('the page has no engine test hook');
    try {
      return { ok: true as const, report: await engine.load(key) };
    } catch (error) {
      const failure = error as { code?: string; message?: string; report?: LoadReport | null };
      return { ok: false as const, code: failure.code ?? 'unknown', message: failure.message ?? String(error), report: failure.report ?? null };
    }
  }, model);
}

async function summarize(label: string, outcome: LoadOutcome, testInfo: TestInfo): Promise<void> {
  const report = outcome.report;
  const line = {
    label,
    outcome: outcome.ok ? 'loaded' : `${outcome.code}: ${outcome.message}`,
    backend: report?.backend,
    source: report?.source,
    cache: report?.cache.detail,
    quotaBytes: report?.storage.quotaBytes,
    usageBytes: report?.storage.usageBytes,
    adapter: report?.adapter === null || report === null ? null : `${report.adapter.vendor} ${report.adapter.architecture}`,
    threads: report?.wasmThreads,
    crossOriginIsolated: report?.crossOriginIsolated,
    logitsStorage: report?.selfTest.logitsStorage,
    largestProbabilityDifference: report?.selfTest.largestProbabilityDifference,
    tolerance: report?.selfTest.tolerance,
    timingsMilliseconds:
      report === null ? null : Object.fromEntries(Object.entries(report.timingsMilliseconds).map(([name, value]) => [name, Math.round(value)])),
    selfTestRunMilliseconds: report === null ? null : Math.round(report.selfTest.runMilliseconds),
  };
  console.log(`RESULT ${JSON.stringify(line)}`);
  await testInfo.attach(label, { body: JSON.stringify(outcome, null, 2), contentType: 'application/json' });
}

/** The load report, also when the model loaded but its self-test blocked it. */
function reportOf(outcome: LoadOutcome): LoadReport {
  if (outcome.ok) return outcome.report;
  if (outcome.report === null) throw new Error(`${outcome.code}: ${outcome.message}`);
  return outcome.report;
}

/** Checks everything about a load except the self-test's probability comparison. */
function expectFileAndOutputs(report: LoadReport, model: ModelKey, backend: Backend, source?: 'network' | 'cache'): void {
  expect(report.backend).toBe(backend);
  if (source !== undefined) expect(report.source).toBe(source);
  expect(report.fileSha256).toBe(MODELS[model].fileSha256);
  expect(report.selfTest.outputCount).toBe(1 + MODELS[model].layers + MODELS[model].layers + 1);
  expect(report.selfTest.attentionOutputs).toBe(MODELS[model].layers);
  expect(report.selfTest.topFive.map((token) => token.actualId)).toEqual(report.selfTest.topFive.map((token) => token.expectedId));
}

function expectSelfTestPassed(report: LoadReport): void {
  expect(report.selfTest.failures).toEqual([]);
  expect(report.selfTest.passed).toBe(true);
}

/** Tokenizes the fixture strings in the page's worker and compares IDs and offsets with Python's. */
async function expectFixtureTokens(page: Page, model: ModelKey): Promise<void> {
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
async function checkWebGpuModel(model: ModelKey, testInfo: TestInfo): Promise<void> {
  const context = await chromium.launchPersistentContext(`${testInfo.project.outputDir}/profile`, { channel: 'chrome', headless: true });
  const watched = watchContext(context);
  try {
    const firstPage = await openEngine(context);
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
  const context = await chromium.launchPersistentContext(`${testInfo.project.outputDir}/profile`, {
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

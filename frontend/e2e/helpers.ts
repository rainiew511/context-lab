import { resolve } from 'node:path';
import { chromium, expect, type BrowserContext, type Page, type TestInfo } from '@playwright/test';
import type { AnalyzeInput } from '../src/engine/client';
import type { GenerationMode } from '../src/engine/generate';
import type { LensResult } from '../src/engine/lens';
import type { TokenLimit } from '../src/engine/limits';
import type { AnalyzeResult, GenerateResult, LoadReport, ProbabilitiesResult } from '../src/engine/messages';
import type { ModelKey } from '../src/engine/models';

export const ORIGIN = 'http://localhost:4173';
export const PAGE_URL = `${ORIGIN}/context-lab/?engine-test`;
/** The page itself, without the engine test hook, with empty prompts instead of the opening example. */
export const APP_URL = `${ORIGIN}/context-lab/?blank&manual`;
/** Long enough to download a model the profile doesn't have yet. */
export const DOWNLOAD_TIMEOUT = 12 * 60_000;

export type LoadOutcome =
  | { readonly ok: true; readonly report: LoadReport }
  | { readonly ok: false; readonly code: string; readonly message: string; readonly report: LoadReport | null };

export type AnalyzeOutcome =
  | { readonly ok: true; readonly result: AnalyzeResult }
  | { readonly ok: false; readonly code: string; readonly message: string; readonly limit: TokenLimit | null };

export type GenerateOutcome =
  | { readonly ok: true; readonly result: GenerateResult }
  | { readonly ok: false; readonly code: string; readonly message: string; readonly limit: TokenLimit | null };

/**
 * The Chrome profile the tests share, outside the test output folder, which Playwright empties at the start of every
 * run: the models it caches stay for later runs.
 */
export function sharedProfile(testInfo: TestInfo): string {
  return resolve(testInfo.project.testDir, '..', '.e2e-profile');
}

/** Opens the shared Chrome profile, so the tests share its model cache. */
export async function openProfile(testInfo: TestInfo, args: string[] = []): Promise<BrowserContext> {
  const context = await chromium.launchPersistentContext(sharedProfile(testInfo), { channel: 'chrome', headless: true, args, reducedMotion: 'reduce' });
  // A step that can't finish fails after this long, instead of waiting for the test's own timeout.
  context.setDefaultTimeout(DOWNLOAD_TIMEOUT);
  return context;
}

let revision = 0;

/** An analyze input for slot A whose whole prompt is the question. */
export function wholePrompt(model: ModelKey, prompt: string, extra: Partial<AnalyzeInput> = {}): AnalyzeInput {
  const length = [...prompt].length;
  return {
    slot: { slot: 'A', lifecycle: 'browser-test', revision: ++revision },
    model,
    prompt,
    segments: length === 0 ? [] : [{ kind: 'question', start: 0, end: length }],
    ...extra,
  };
}

export function resultOf<Result>(outcome: { readonly ok: true; readonly result: Result } | { readonly ok: false; readonly code: string; readonly message: string }): Result {
  if (!outcome.ok) throw new Error(`the request failed with ${outcome.code}: ${outcome.message}`);
  return outcome.result;
}

/** Watches a browser context: requests outside /context-lab/ on the site, failed requests and responses, model downloads and page errors. */
export function watchContext(context: BrowserContext) {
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

/** Waits until the runs A and B show are both in one state: none, current, outdated, recorded or past (DESIGN.md section 6). */
export async function expectBothRuns(page: Page, state: 'none' | 'current' | 'outdated' | 'recorded' | 'past'): Promise<void> {
  await expect(page.getByTestId('run-state-A')).toHaveAttribute('data-state', state);
  await expect(page.getByTestId('run-state-B')).toHaveAttribute('data-state', state);
}

/**
 * Waits until the chosen model is ready. When this profile doesn't have the model yet, the page waits for a visitor's
 * click before downloading it, so this clicks "Run it live in your browser" first (DESIGN.md section 10).
 */
export async function waitUntilReady(page: Page, backend: 'WebGPU' | 'CPU'): Promise<void> {
  const runLive = page.getByRole('button', { name: /^Run it live in your browser/ });
  // A Run button is enabled once the chosen model is loaded; right after a model change, the status still shows the last model's.
  const runnable = page.getByRole('button', { name: 'Run', exact: true, disabled: false }).first();
  await expect(runnable.or(runLive)).toBeVisible({ timeout: DOWNLOAD_TIMEOUT });
  if (await runLive.isVisible()) await runLive.click();
  await expect(runnable).toBeVisible({ timeout: DOWNLOAD_TIMEOUT });
  await expect(page.getByTestId('engine-status')).toHaveText(`Ready · ${backend}`);
}

/** Opens the results below the chance bars with the model's Look inside button, on the Attention tab, unless they are open (DESIGN.md section 3). */
export async function openInside(page: Page): Promise<void> {
  const button = page.locator('#look-inside');
  if ((await button.getAttribute('aria-expanded')) !== 'true') await button.click();
  await expect(page.getByRole('tablist', { name: 'What to inspect' })).toBeVisible();
}

/** Opens one of the results tabs, opening the results first when they are hidden (DESIGN.md section 3). */
export async function showTab(page: Page, name: 'Tokens' | 'Next word' | 'Attention'): Promise<void> {
  await openInside(page);
  await page.getByRole('tablist', { name: 'What to inspect' }).getByRole('tab', { name, exact: true }).click();
}

/**
 * Every candidate's probability and rank in one prompt, as the chance bars name them, by plain word:
 * "London" → { value: '8.1%', rank: 1 } (DESIGN.md section 3).
 */
export async function chanceSlices(page: Page, which: 'a' | 'b'): Promise<Map<string, { readonly value: string; readonly rank: number }>> {
  const labels = await page.locator(`.chance-bar[data-which="${which}"] .chance-slice`).evaluateAll((slices) => slices.map((slice) => slice.getAttribute('aria-label') ?? ''));
  const entries = labels.flatMap((label) => {
    const match = /^(.*) ([<\d.]+%) · #(\d+), in prompt [AB]$/.exec(label);
    return match === null ? [] : [[match[1] ?? '', { value: match[2] ?? '', rank: Number(match[3]) }] as const];
  });
  return new Map(entries);
}

/** Opens the page and waits until GPT-2 is ready, downloading it first when this profile doesn't have it yet. */
export async function openReadyApp(context: BrowserContext, backend: 'WebGPU' | 'CPU'): Promise<Page> {
  const page = await context.newPage();
  page.on('console', (message) => {
    if (message.type() === 'error' && !message.text().includes('VerifyEachNodeIsAssignedToAnEp')) {
      console.log(`  browser console error: ${message.text()} (${message.location().url})`);
    }
  });
  await page.goto(APP_URL);
  await expect(page.getByRole('heading', { name: 'Context Lab' })).toBeVisible();
  await waitUntilReady(page, backend);
  return page;
}

export async function openEngine(context: BrowserContext): Promise<Page> {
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

export async function loadModel(page: Page, model: ModelKey): Promise<LoadOutcome> {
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

export async function analyzeInPage(page: Page, input: AnalyzeInput): Promise<AnalyzeOutcome> {
  return page.evaluate(async (request) => {
    const engine = window.contextLabEngine;
    if (engine === undefined) throw new Error('the page has no engine test hook');
    try {
      return { ok: true as const, result: await engine.analyze(request) };
    } catch (error) {
      const failure = error as { code?: string; message?: string; limit?: TokenLimit | null };
      return { ok: false as const, code: failure.code ?? 'unknown', message: failure.message ?? String(error), limit: failure.limit ?? null };
    }
  }, input);
}

export type LensOutcome =
  | { readonly ok: true; readonly result: LensResult; readonly milliseconds: number }
  | { readonly ok: false; readonly code: string; readonly message: string };

/** The engine's logit lens at a token of a run, with how long the read took in the page. */
export async function lensInPage(page: Page, runId: string, position: number, tokenIds: readonly number[]): Promise<LensOutcome> {
  return page.evaluate(
    async ({ run, at, ids }) => {
      const engine = window.contextLabEngine;
      if (engine === undefined) throw new Error('the page has no engine test hook');
      const start = performance.now();
      try {
        const result = await engine.lens(run, at, ids);
        return { ok: true as const, result, milliseconds: performance.now() - start };
      } catch (error) {
        const failure = error as { code?: string; message?: string };
        return { ok: false as const, code: failure.code ?? 'unknown', message: failure.message ?? String(error) };
      }
    },
    { run: runId, at: position, ids: tokenIds },
  );
}

export async function loadOrThrow(page: Page, model: ModelKey): Promise<void> {
  const outcome = await loadModel(page, model);
  if (!outcome.ok) throw new Error(`loading ${model} failed with ${outcome.code}: ${outcome.message}`);
}

export async function generateInPage(page: Page, runId: string, generation: GenerationMode): Promise<GenerateOutcome> {
  return page.evaluate(
    async ({ run, mode }) => {
      const engine = window.contextLabEngine;
      if (engine === undefined) throw new Error('the page has no engine test hook');
      try {
        return { ok: true as const, result: await engine.generate(run, { slot: 'A', lifecycle: 'browser-test', revision: 0 }, mode) };
      } catch (error) {
        const failure = error as { code?: string; message?: string; limit?: TokenLimit | null };
        return { ok: false as const, code: failure.code ?? 'unknown', message: failure.message ?? String(error), limit: failure.limit ?? null };
      }
    },
    { run: runId, mode: generation },
  );
}

export async function probsInPage(page: Page, runId: string, tokenIds: readonly number[]): Promise<ProbabilitiesResult> {
  return page.evaluate(
    async ({ run, ids }) => {
      const engine = window.contextLabEngine;
      if (engine === undefined) throw new Error('the page has no engine test hook');
      return engine.probs(run, ids);
    },
    { run: runId, ids: tokenIds },
  );
}

/** Prints a measured result as one line and attaches it to the test report. */
export async function record(label: string, data: unknown, testInfo: TestInfo): Promise<void> {
  console.log(`RESULT ${JSON.stringify({ label, ...(data as object) })}`);
  await testInfo.attach(label, { body: JSON.stringify(data, null, 2), contentType: 'application/json' });
}

export async function summarize(label: string, outcome: LoadOutcome, testInfo: TestInfo): Promise<void> {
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
    lensLastRowDifference: report?.selfTest.lens.lastRowDifference,
    lensLargestProbabilityDifference: report?.selfTest.lens.largestProbabilityDifference,
    timingsMilliseconds:
      report === null ? null : Object.fromEntries(Object.entries(report.timingsMilliseconds).map(([name, value]) => [name, Math.round(value)])),
    selfTestRunMilliseconds: report === null ? null : Math.round(report.selfTest.runMilliseconds),
  };
  console.log(`RESULT ${JSON.stringify(line)}`);
  await testInfo.attach(label, { body: JSON.stringify(outcome, null, 2), contentType: 'application/json' });
}

/** The load report, also when the model loaded but its self-test blocked it. */
export function reportOf(outcome: LoadOutcome): LoadReport {
  if (outcome.ok) return outcome.report;
  if (outcome.report === null) throw new Error(`${outcome.code}: ${outcome.message}`);
  return outcome.report;
}

import { chromium, expect, test, type BrowserContext, type Page, type TestInfo } from '@playwright/test';
import nextTokenFixture from '../../tools/fixtures/next_token.json' with { type: 'json' };
import type { AnalyzeInput } from '../src/engine/client';
import { ATTENTION_BUDGET_BYTES } from '../src/engine/runStore';
import { MODELS, type ModelKey } from '../src/engine/models';
import type { Segment } from '../src/engine/ownership';
import { analyzeInPage, loadModel, openEngine, probsInPage, record, watchContext, type AnalyzeOutcome } from './helpers';

/** Largest allowed difference in entropy from PyTorch float32, in bits. */
const ENTROPY_TOLERANCE_BITS = 1e-4;

let revision = 0;

function wholePrompt(model: ModelKey, prompt: string, extra: Partial<AnalyzeInput> = {}): AnalyzeInput {
  const length = [...prompt].length;
  return {
    slot: { slot: 'A', lifecycle: 'browser-test', revision: ++revision },
    model,
    prompt,
    segments: length === 0 ? [] : [{ kind: 'question', start: 0, end: length }],
    ...extra,
  };
}

function resultOf(outcome: AnalyzeOutcome) {
  if (!outcome.ok) throw new Error(`analyze failed with ${outcome.code}: ${outcome.message}`);
  return outcome.result;
}

async function openProfile(testInfo: TestInfo, args: string[] = []): Promise<BrowserContext> {
  return chromium.launchPersistentContext(`${testInfo.project.outputDir}/profile`, { channel: 'chrome', headless: true, args });
}

async function loadOrThrow(page: Page, model: ModelKey): Promise<void> {
  const outcome = await loadModel(page, model);
  if (!outcome.ok) throw new Error(`loading ${model} failed with ${outcome.code}: ${outcome.message}`);
}

/**
 * Runs the 16 check prompts and compares each with PyTorch float32: the token IDs, the top 10 in order,
 * the probabilities of PyTorch's top 50 (through probs) and the entropy.
 */
async function checkPrompts(page: Page, model: ModelKey, label: string, testInfo: TestInfo): Promise<void> {
  let largestProbabilityDifference = 0;
  let largestAt: { readonly prompt: string; readonly id: number; readonly pytorch: number; readonly browser: number } | null = null;
  let largestEntropyDifference = 0;
  const forwardMilliseconds: number[] = [];
  for (const entry of nextTokenFixture[model].prompts) {
    const name = JSON.stringify([...entry.prompt].slice(0, 30).join(''));
    const result = resultOf(await analyzeInPage(page, wholePrompt(model, entry.prompt)));
    forwardMilliseconds.push(result.timingMilliseconds.forward);
    expect(result.tokens.map((token) => token.id), `token IDs of ${name}`).toEqual(entry.input_ids);
    expect(result.next.top.map((token) => token.id), `top 10 of ${name}`).toEqual(entry.top.slice(0, 10).map((token) => token.id));

    const probabilities = await probsInPage(page, result.runId, entry.top.map((token) => token.id));
    expect(probabilities.items.slice(0, 10).map((item) => item.rank), `ranks of ${name}`).toEqual([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
    entry.top.forEach((reference, index) => {
      const browser = probabilities.items[index]?.p ?? Infinity;
      const difference = Math.abs(browser - reference.probability);
      if (difference > largestProbabilityDifference) {
        largestProbabilityDifference = difference;
        largestAt = { prompt: [...entry.prompt].slice(0, 30).join(''), id: reference.id, pytorch: reference.probability, browser };
      }
    });
    largestEntropyDifference = Math.max(largestEntropyDifference, Math.abs(result.next.entropyBits - entry.entropy_bits));
  }
  await record(
    label,
    {
      prompts: forwardMilliseconds.length,
      largestProbabilityDifference,
      largestAt,
      probabilityTolerance: MODELS[model].probabilityTolerance,
      largestEntropyDifference,
      forwardMilliseconds: { fastest: Math.round(Math.min(...forwardMilliseconds)), slowest: Math.round(Math.max(...forwardMilliseconds)) },
    },
    testInfo,
  );
  expect(largestProbabilityDifference).toBeLessThanOrEqual(MODELS[model].probabilityTolerance);
  expect(largestEntropyDifference).toBeLessThanOrEqual(ENTROPY_TOLERANCE_BITS);
}

test('WebGPU: analyze matches PyTorch on the 16 prompts, for both models', async ({}, testInfo) => {
  const context = await openProfile(testInfo);
  const watched = watchContext(context);
  try {
    const page = await openEngine(context);
    for (const model of ['gpt2', 'qwen3-base'] as const) {
      await loadOrThrow(page, model);
      await checkPrompts(page, model, `${model}, WebGPU, 16 prompts`, testInfo);
    }
    expect(watched.problems).toEqual([]);
  } finally {
    await context.close();
  }
});

test('CPU without WebGPU: GPT-2 analyze matches PyTorch on the 16 prompts', async ({}, testInfo) => {
  const context = await openProfile(testInfo, ['--disable-gpu']);
  const watched = watchContext(context);
  try {
    const page = await openEngine(context);
    await loadOrThrow(page, 'gpt2');
    await checkPrompts(page, 'gpt2', 'gpt2, CPU, 16 prompts', testInfo);
    expect(watched.problems).toEqual([]);
  } finally {
    await context.close();
  }
});

test('Limits, generated tokens, buckets, one-token prompts, cancelling and errors', async ({}, testInfo) => {
  const context = await openProfile(testInfo);
  const watched = watchContext(context);
  try {
    const page = await openEngine(context);
    await loadOrThrow(page, 'gpt2');

    const startOnly = resultOf(await analyzeInPage(page, wholePrompt('gpt2', '')));
    expect(startOnly.tokens.map((token) => [token.piece, token.bucket])).toEqual([['<|endoftext|>', 'special']]);
    expect(startOnly.next.top).toHaveLength(10);

    const longest = resultOf(await analyzeInPage(page, wholePrompt('gpt2', ' a'.repeat(254))));
    expect(longest.limit).toEqual({ maxTokens: 256, used: 255 });
    const tooLong = await analyzeInPage(page, wholePrompt('gpt2', ' a'.repeat(255)));
    expect(tooLong).toEqual({
      ok: false,
      code: 'over-token-limit',
      message: '256 tokens; the limit is 255, including the start token',
      limit: { maxTokens: 255, used: 256 },
    });

    const nextId = longest.next.top[0]?.id ?? 0;
    const withGenerated = resultOf(await analyzeInPage(page, wholePrompt('gpt2', ' a'.repeat(254), { continuationIds: [nextId] })));
    expect(withGenerated.limit).toEqual({ maxTokens: 256, used: 256 });
    expect(withGenerated.tokens.at(-1)).toMatchObject({ id: nextId, bucket: 'generated', start: null, end: null });
    await record('gpt2, WebGPU, 256 tokens', { forwardMilliseconds: Math.round(withGenerated.timingMilliseconds.forward) }, testInfo);
    const overGenerated = await analyzeInPage(page, wholePrompt('gpt2', ' a'.repeat(254), { continuationIds: [nextId, nextId] }));
    expect(overGenerated).toMatchObject({ ok: false, code: 'over-token-limit', limit: { maxTokens: 256, used: 257 } });

    const cards = 'First card.\n\nSecond card.\n\nQuestion?';
    const segments: Segment[] = [
      { kind: 'card', cardId: 'c1', lineageId: 'l1', start: 0, end: 11 },
      { kind: 'joiner', start: 11, end: 13 },
      { kind: 'card', cardId: 'c2', lineageId: 'l2', start: 13, end: 25 },
      { kind: 'question-joiner', start: 25, end: 27 },
      { kind: 'question', start: 27, end: 36 },
    ];
    const bucketed = resultOf(await analyzeInPage(page, wholePrompt('gpt2', cards, { segments })));
    const expectedBucket = (start: number | null, end: number | null) => {
      if (start === null || end === null) return 'special';
      const inside = segments.filter((segment) => segment.start < end && start < segment.end);
      if (inside.length !== 1) return 'boundary';
      const [segment] = inside;
      return segment?.kind === 'card' ? `card:${segment.cardId}` : segment?.kind === 'question' ? 'question' : 'spacing';
    };
    expect(bucketed.tokens.map((token) => token.bucket)).toEqual(bucketed.tokens.map((token) => expectedBucket(token.start, token.end)));
    expect(new Set(bucketed.tokens.map((token) => token.bucket))).toEqual(new Set(['special', 'card:c1', 'spacing', 'card:c2', 'question']));

    const typed = resultOf(await analyzeInPage(page, wholePrompt('gpt2', 'Text with <|endoftext|> inside')));
    expect(typed.tokens.find((token) => token.start === 10)).toMatchObject({
      id: 50_256,
      special: true,
      typedAsText: true,
      end: 23,
      bucket: 'question',
    });

    expect(await analyzeInPage(page, wholePrompt('gpt2', 'No segments', { segments: [] }))).toMatchObject({
      ok: false,
      code: 'invalid-request',
      message: 'the segments cover 0 code points; the prompt has 11',
    });
    expect(await analyzeInPage(page, wholePrompt('qwen3-base', 'Wrong model'))).toMatchObject({ ok: false, code: 'model-not-ready' });
    const unknownRun = await page.evaluate(() =>
      window.contextLabEngine?.probs('r_unknown', [1]).then(
        () => 'resolved',
        (error: { code?: string }) => error.code,
      ),
    );
    expect(unknownRun).toBe('unknown-run');

    const cancelling = await page.evaluate(async (inputs) => {
      const engine = window.contextLabEngine;
      if (engine === undefined) throw new Error('the page has no engine test hook');
      const controller = new AbortController();
      const first = engine.analyze(inputs.first);
      const second = engine.analyze(inputs.second, { signal: controller.signal });
      controller.abort();
      const [firstOutcome, secondOutcome] = await Promise.allSettled([first, second]);
      const codeOf = (outcome: PromiseSettledResult<unknown>) =>
        outcome.status === 'fulfilled' ? 'fulfilled' : ((outcome.reason as { code?: string }).code ?? 'no code');
      return { first: codeOf(firstOutcome), second: codeOf(secondOutcome) };
    }, { first: wholePrompt('gpt2', ' a'.repeat(254)), second: wholePrompt('gpt2', 'Waiting behind the first') });
    expect(cancelling).toEqual({ first: 'fulfilled', second: 'cancelled' });

    await loadOrThrow(page, 'qwen3-base');
    const oneToken = resultOf(await analyzeInPage(page, wholePrompt('qwen3-base', 'The')));
    expect(oneToken.tokens.map((token) => token.id)).toEqual([785]);
    expect(oneToken.next.top).toHaveLength(10);
    expect(await analyzeInPage(page, wholePrompt('qwen3-base', ''))).toMatchObject({
      ok: false,
      code: 'invalid-request',
      message: 'the prompt is empty',
    });
    expect(await analyzeInPage(page, wholePrompt('qwen3-base', 'Café'))).toMatchObject({ ok: false, code: 'changed-by-normalization' });
    expect(watched.problems).toEqual([]);
  } finally {
    await context.close();
  }
});

test('Qwen at 256 tokens: time per run, and the attention budget drops the oldest run first', async ({}, testInfo) => {
  const context = await openProfile(testInfo);
  const watched = watchContext(context);
  try {
    const page = await openEngine(context);
    await loadOrThrow(page, 'qwen3-base');
    const prompt = ' a'.repeat(255);
    const first = resultOf(await analyzeInPage(page, wholePrompt('qwen3-base', prompt)));
    expect(first.limit.used).toBe(255);
    const generatedId = first.next.top[0]?.id ?? 0;

    const results = [];
    for (let run = 0; run < 3; run++) {
      results.push(resultOf(await analyzeInPage(page, wholePrompt('qwen3-base', prompt, { continuationIds: [generatedId] }))));
    }
    const [runOne, runTwo, runThree] = results;
    if (runOne === undefined || runTwo === undefined || runThree === undefined) throw new Error('three runs expected');
    expect(runThree.limit.used).toBe(256);
    await record(
      'qwen3-base, WebGPU, 256 tokens',
      {
        forwardMilliseconds: results.map((result) => Math.round(result.timingMilliseconds.forward)),
        attentionBytesPerRun: 28 * 16 * 256 * 256 * 4,
        store: runThree.store,
      },
      testInfo,
    );

    expect(runTwo.store.attentionDroppedRunIds).toEqual([first.runId]);
    expect(runThree.store.attentionDroppedRunIds).toEqual([runOne.runId]);
    expect(runThree.store.retainedAttentionBytes).toBeLessThanOrEqual(ATTENTION_BUDGET_BYTES);
    expect(runThree.attention.retained).toBe(true);

    const topOfRunOne = runOne.next.top[0];
    const probabilities = await probsInPage(page, runOne.runId, [topOfRunOne?.id ?? 0]);
    expect(probabilities.items[0]?.p).toBeCloseTo(topOfRunOne?.p ?? Infinity, 6);
    expect(watched.problems).toEqual([]);
  } finally {
    await context.close();
  }
});

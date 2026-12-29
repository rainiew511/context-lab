import { expect, test, type Page, type TestInfo } from '@playwright/test';
import nextTokenFixture from '../../tools/fixtures/next_token.json' with { type: 'json' };
import lensFixture from '../../tools/fixtures/lens.json' with { type: 'json' };
import switchedOffFixture from '../../tools/fixtures/switched_off.json' with { type: 'json' };
import roundedFixture from '../../tools/fixtures/next_token_rounded.json' with { type: 'json' };
import { MAX_LENS_TOKEN_IDS, type LensResult } from '../src/engine/lens';
import { ATTENTION_BUDGET_BYTES } from '../src/engine/runStore';
import { MODELS, type FamilyKey, type ModelKey } from '../src/engine/models';
import type { Segment } from '../src/engine/ownership';
import { isEverythingOn, type SwitchedOff } from '../src/engine/switches';
import { analyzeInPage, lensInPage, loadModel, loadOrThrow, openEngine, openProfile, probsInPage, record, reportOf, resultOf, watchContext, wholePrompt } from './helpers';

/** Largest allowed difference in entropy from PyTorch float32, in bits. */
const ENTROPY_TOLERANCE_BITS = 1e-4;
/** The same, for runs with parts switched off (DESIGN.md section 16). */
const SWITCHED_OFF_ENTROPY_TOLERANCE_BITS = 3e-4;
/** The same, for the 8-bit and 4-bit files (DESIGN.md section 16). */
const ROUNDED_ENTROPY_TOLERANCE_BITS = 3e-4;
/** Two tokens whose chances are closer than this may swap places in a row of the lens (DESIGN.md section 16). */
const NEAR_TIE_MARGIN = 1e-5;

/** The 8-bit and 4-bit files (DESIGN.md section 14). */
const ROUNDED = ['gpt2-8bit', 'gpt2-4bit', 'qwen3-base-8bit', 'qwen3-base-4bit'] as const;

/** PyTorch's references for the 16 check prompts: the original model's, or for a rounded file PyTorch running its rounded weights. */
function nextTokenReference(model: ModelKey) {
  return (model === 'gpt2' || model === 'qwen3-base' ? nextTokenFixture[model] : roundedFixture[model]).prompts;
}

/**
 * Runs the 16 check prompts and compares each with PyTorch float32, which runs a rounded file's rounded weights: the
 * token IDs, the top 10 in order, the probabilities of PyTorch's top 50 (through probs) and the entropy.
 */
async function checkPrompts(page: Page, model: ModelKey, label: string, testInfo: TestInfo): Promise<void> {
  let largestProbabilityDifference = 0;
  let largestAt: { readonly prompt: string; readonly id: number; readonly pytorch: number; readonly browser: number } | null = null;
  let largestEntropyDifference = 0;
  const forwardMilliseconds: number[] = [];
  for (const entry of nextTokenReference(model)) {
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
  const entropyTolerance = MODELS[model].bits <= 8 ? ROUNDED_ENTROPY_TOLERANCE_BITS : ENTROPY_TOLERANCE_BITS;
  await record(
    label,
    {
      prompts: forwardMilliseconds.length,
      largestProbabilityDifference,
      largestAt,
      probabilityTolerance: MODELS[model].probabilityTolerance,
      largestEntropyDifference,
      entropyTolerance,
      forwardMilliseconds: { fastest: Math.round(Math.min(...forwardMilliseconds)), slowest: Math.round(Math.max(...forwardMilliseconds)) },
    },
    testInfo,
  );
  expect(largestProbabilityDifference).toBeLessThanOrEqual(MODELS[model].probabilityTolerance);
  expect(largestEntropyDifference).toBeLessThanOrEqual(entropyTolerance);
}

/** The parts switched off, in words: "L10H7, layer 11". */
function describeSwitchedOff(switchedOff: SwitchedOff): string {
  return [...switchedOff.heads.map(({ layer, head }) => `L${layer}H${head}`), ...switchedOff.layers.map((layer) => `layer ${layer}`)].join(', ');
}

/**
 * Runs the switched-off fixture's cases and compares each with PyTorch computing the same parts another way: the token
 * IDs, the top 10 in order, the probabilities of PyTorch's top 20 (through probs) and the entropy. Each run with parts
 * off comes with the same token IDs run with every switch on, which must match PyTorch too and is reused for the
 * prompt's next case (DESIGN.md section 11). Then each prompt runs again with every switch on, which must give exactly
 * the same probabilities as before any part was switched off.
 */
async function checkSwitchedOff(page: Page, model: FamilyKey, label: string, testInfo: TestInfo): Promise<void> {
  let largestProbabilityDifference = 0;
  let largestAt: { readonly case: string; readonly id: number; readonly pytorch: number; readonly browser: number } | null = null;
  let largestEntropyDifference = 0;
  let largestEntropyAt: string | null = null;
  let largestEverythingOnDifference = 0;
  const everythingOnRuns = new Map<string, string>();
  for (const entry of switchedOffFixture[model].cases) {
    const name = `${describeSwitchedOff(entry.switched_off)}: ${JSON.stringify([...entry.prompt].slice(0, 24).join(''))}`;
    const result = resultOf(await analyzeInPage(page, wholePrompt(model, entry.prompt, { switchedOff: entry.switched_off })));
    expect(result.tokens.map((token) => token.id), `token IDs of ${name}`).toEqual(entry.input_ids);
    expect(result.identity.switchedOff, `the identity of ${name}`).toEqual(entry.switched_off);
    expect(result.next.top.map((token) => token.id), `top 10 of ${name}`).toEqual(entry.top.slice(0, 10).map((token) => token.id));
    const probabilities = await probsInPage(page, result.runId, entry.top.map((token) => token.id));
    entry.top.forEach((reference, index) => {
      const browser = probabilities.items[index]?.p ?? Infinity;
      const difference = Math.abs(browser - reference.probability);
      if (difference > largestProbabilityDifference) {
        largestProbabilityDifference = difference;
        largestAt = { case: name, id: reference.id, pytorch: reference.probability, browser };
      }
    });
    const entropyDifference = Math.abs(result.next.entropyBits - entry.entropy_bits);
    if (entropyDifference > largestEntropyDifference) {
      largestEntropyDifference = entropyDifference;
      largestEntropyAt = name;
    }

    const everythingOn = result.everythingOn;
    const unswitched = nextTokenFixture[model].prompts.find((prompt) => prompt.prompt === entry.prompt);
    if (everythingOn === null || unswitched === undefined) throw new Error(`${name}: expected the run with every switch on, and its reference`);
    expect(everythingOn.next.top.map((token) => token.id), `top 10 with every switch on, ${name}`).toEqual(unswitched.top.slice(0, 10).map((token) => token.id));
    const everythingOnProbabilities = await probsInPage(page, everythingOn.runId, unswitched.top.map((token) => token.id));
    unswitched.top.forEach((reference, index) => {
      largestEverythingOnDifference = Math.max(largestEverythingOnDifference, Math.abs((everythingOnProbabilities.items[index]?.p ?? Infinity) - reference.probability));
    });
    const earlier = everythingOnRuns.get(entry.prompt);
    if (earlier !== undefined) expect(everythingOn.runId, `the run with every switch on is reused, ${name}`).toBe(earlier);
    everythingOnRuns.set(entry.prompt, everythingOn.runId);
  }
  for (const [prompt, runId] of everythingOnRuns) {
    const again = resultOf(await analyzeInPage(page, wholePrompt(model, prompt)));
    const ids = (nextTokenFixture[model].prompts.find((entry) => entry.prompt === prompt)?.top ?? []).map((token) => token.id);
    const before = await probsInPage(page, runId, ids);
    const after = await probsInPage(page, again.runId, ids);
    expect(after.items.map((item) => item.p), `every part back on gives the first numbers again: ${JSON.stringify(prompt.slice(0, 24))}`).toEqual(before.items.map((item) => item.p));
  }
  await record(
    label,
    {
      cases: switchedOffFixture[model].cases.length,
      largestProbabilityDifference,
      largestAt,
      switchedOffProbabilityTolerance: MODELS[model].switchedOffProbabilityTolerance,
      largestEntropyDifference,
      largestEntropyAt,
      switchedOffEntropyToleranceBits: SWITCHED_OFF_ENTROPY_TOLERANCE_BITS,
      largestEverythingOnDifference,
    },
    testInfo,
  );
  expect(largestProbabilityDifference).toBeLessThanOrEqual(MODELS[model].switchedOffProbabilityTolerance);
  expect(largestEntropyDifference).toBeLessThanOrEqual(SWITCHED_OFF_ENTROPY_TOLERANCE_BITS);
  expect(largestEverythingOnDifference).toBeLessThanOrEqual(MODELS[model].probabilityTolerance);
}

/** A lens read that must succeed, with how long it took in the page. */
async function readLens(page: Page, runId: string, position: number, tokenIds: readonly number[]): Promise<{ readonly result: LensResult; readonly milliseconds: number }> {
  const outcome = await lensInPage(page, runId, position, tokenIds);
  if (!outcome.ok) throw new Error(`the lens read failed with ${outcome.code}: ${outcome.message}`);
  return outcome;
}

/**
 * Reads the lens fixture's cases and compares each with PyTorch computing the lens the same way: the token IDs, the
 * chance of every token in PyTorch's top 10s in every row, and every row's top 10 in order, where a different token at
 * a rank is a near tie only if the two tokens' chances in the browser are within the near-tie margin. A second read at
 * the same token, for fewer token IDs, reuses the first (DESIGN.md sections 11 and 16). Every case is recorded before
 * any is judged.
 */
async function checkLens(page: Page, model: FamilyKey, label: string, testInfo: TestInfo): Promise<void> {
  const cases = [];
  for (const entry of lensFixture[model].cases) {
    const tolerance = isEverythingOn(entry.switched_off) ? MODELS[model].probabilityTolerance : MODELS[model].switchedOffProbabilityTolerance;
    const parts = isEverythingOn(entry.switched_off) ? 'everything on' : `${describeSwitchedOff(entry.switched_off)} off`;
    const name = `${parts}, ${JSON.stringify([...entry.prompt].slice(0, 24).join(''))} at token ${entry.position}`;
    const result = resultOf(await analyzeInPage(page, wholePrompt(model, entry.prompt, { switchedOff: entry.switched_off })));
    expect(result.tokens.map((token) => token.id), `token IDs of ${name}`).toEqual(entry.input_ids);
    const ids = [...new Set(entry.rows.flatMap((row) => row.map((token) => token.id)))];
    const lens = await readLens(page, result.runId, entry.position, ids);
    expect(lens.result, name).toMatchObject({ run: result.runId, position: entry.position, reused: false });
    expect(lens.result.rows, name).toHaveLength(entry.rows.length);
    let largestProbabilityDifference = 0;
    let largestAt: { readonly row: number; readonly id: number; readonly pytorch: number; readonly browser: number } | null = null;
    let nearTies = 0;
    let largestNearTieGap = 0;
    entry.rows.forEach((reference, row) => {
      reference.forEach((token, rank) => {
        const browser = lens.result.tokens.find((asked) => asked.id === token.id)?.p[row] ?? Infinity;
        const difference = Math.abs(browser - token.probability);
        if (difference > largestProbabilityDifference) {
          largestProbabilityDifference = difference;
          largestAt = { row, id: token.id, pytorch: token.probability, browser };
        }
        const shown = lens.result.rows[row]?.top[rank];
        if (shown?.id !== token.id) {
          nearTies++;
          largestNearTieGap = Math.max(largestNearTieGap, Math.abs((shown?.p ?? Infinity) - browser));
        }
      });
    });
    const again = await readLens(page, result.runId, entry.position, ids.slice(0, 3));
    expect(again.result.reused, `a second read of ${name} reuses the first`).toBe(true);
    expect(again.result.tokens, `a second read of ${name} gives the same chances`).toEqual(lens.result.tokens.slice(0, 3));
    cases.push({ name, largestProbabilityDifference, largestAt, tolerance, nearTies, largestNearTieGap, milliseconds: Math.round(lens.milliseconds) });
  }
  await record(label, { cases }, testInfo);
  for (const entry of cases) {
    expect.soft(entry.largestProbabilityDifference, entry.name).toBeLessThanOrEqual(entry.tolerance);
    expect.soft(entry.largestNearTieGap, `near ties of ${entry.name}`).toBeLessThanOrEqual(NEAR_TIE_MARGIN);
  }
}

/**
 * The lens of a 256-token run: the first read at the last token and at the first token, then a read that reuses the
 * latest lens. Returns the run's ID.
 */
/** Three runs at 256 tokens, the page's limit, and their times. */
async function timeAt256Tokens(page: Page, model: ModelKey, label: string, testInfo: TestInfo): Promise<void> {
  const prompt = ' a'.repeat(255 - MODELS[model].startTokenIds.length);
  const shorter = resultOf(await analyzeInPage(page, wholePrompt(model, prompt)));
  const forwardMilliseconds: number[] = [];
  for (let run = 0; run < 3; run++) {
    const result = resultOf(await analyzeInPage(page, wholePrompt(model, prompt, { continuationIds: [shorter.next.top[0]?.id ?? 0] })));
    expect(result.limit.used).toBe(256);
    forwardMilliseconds.push(Math.round(result.timingMilliseconds.forward));
  }
  await record(label, { forwardMilliseconds }, testInfo);
}

async function lensAt256Tokens(page: Page, model: ModelKey, label: string, testInfo: TestInfo): Promise<string> {
  const prompt = ' a'.repeat(255 - MODELS[model].startTokenIds.length);
  const shorter = resultOf(await analyzeInPage(page, wholePrompt(model, prompt)));
  const result = resultOf(await analyzeInPage(page, wholePrompt(model, prompt, { continuationIds: [shorter.next.top[0]?.id ?? 0] })));
  expect(result.limit.used).toBe(256);
  const ids = result.next.top.map((token) => token.id);
  const lastToken = await readLens(page, result.runId, 255, ids);
  const firstToken = await readLens(page, result.runId, 0, ids);
  const reused = await readLens(page, result.runId, 0, ids.slice(0, 1));
  await record(
    label,
    {
      forwardMilliseconds: Math.round(result.timingMilliseconds.forward),
      lensMilliseconds: { lastToken: Math.round(lastToken.milliseconds), firstToken: Math.round(firstToken.milliseconds), reused: Math.round(reused.milliseconds) },
      readBackBytesByArithmetic: (MODELS[model].layers + 1) * MODELS[model].vocabularySize * 4,
    },
    testInfo,
  );
  expect([lastToken.result.reused, firstToken.result.reused, reused.result.reused]).toEqual([false, false, true]);
  expect(lastToken.result.rows.at(-1)?.top[0]?.id).toBe(result.next.top[0]?.id);
  return result.runId;
}

test('WebGPU: the logit lens matches PyTorch for both models, with its time at 256 tokens', async ({}, testInfo) => {
  const context = await openProfile(testInfo);
  const watched = watchContext(context);
  try {
    const page = await openEngine(context);
    let runId = '';
    for (const model of ['gpt2', 'qwen3-base'] as const) {
      await loadOrThrow(page, model);
      await checkLens(page, model, `${model}, WebGPU, logit lens`, testInfo);
      runId = await lensAt256Tokens(page, model, `${model}, WebGPU, logit lens at 256 tokens`, testInfo);
    }
    expect(await lensInPage(page, runId, 256, [1])).toMatchObject({ ok: false, code: 'invalid-request', message: 'the position must be from 0 to 255' });
    expect(await lensInPage(page, runId, 0, Array.from({ length: MAX_LENS_TOKEN_IDS + 1 }, () => 1))).toMatchObject({ ok: false, code: 'invalid-request' });
    expect(await lensInPage(page, 'r_unknown', 0, [1])).toMatchObject({ ok: false, code: 'unknown-run' });
    expect(watched.problems).toEqual([]);
  } finally {
    await context.close();
  }
});

test("CPU without WebGPU: GPT-2's logit lens matches PyTorch, with its time at 256 tokens", async ({}, testInfo) => {
  const context = await openProfile(testInfo, ['--disable-gpu']);
  const watched = watchContext(context);
  try {
    const page = await openEngine(context);
    await loadOrThrow(page, 'gpt2');
    await checkLens(page, 'gpt2', 'gpt2, CPU, logit lens', testInfo);
    await lensAt256Tokens(page, 'gpt2', 'gpt2, CPU, logit lens at 256 tokens', testInfo);
    expect(watched.problems).toEqual([]);
  } finally {
    await context.close();
  }
});

test('WebGPU: analyze matches PyTorch on the 16 prompts and with parts switched off, for both models', async ({}, testInfo) => {
  const context = await openProfile(testInfo);
  const watched = watchContext(context);
  try {
    const page = await openEngine(context);
    for (const model of ['gpt2', 'qwen3-base'] as const) {
      await loadOrThrow(page, model);
      await checkPrompts(page, model, `${model}, WebGPU, 16 prompts`, testInfo);
      await checkSwitchedOff(page, model, `${model}, WebGPU, parts switched off`, testInfo);
    }
    expect(watched.problems).toEqual([]);
  } finally {
    await context.close();
  }
});

test('CPU without WebGPU: GPT-2 analyze matches PyTorch on the 16 prompts and with parts switched off', async ({}, testInfo) => {
  const context = await openProfile(testInfo, ['--disable-gpu']);
  const watched = watchContext(context);
  try {
    const page = await openEngine(context);
    await loadOrThrow(page, 'gpt2');
    await checkPrompts(page, 'gpt2', 'gpt2, CPU, 16 prompts', testInfo);
    await checkSwitchedOff(page, 'gpt2', 'gpt2, CPU, parts switched off', testInfo);
    expect(watched.problems).toEqual([]);
  } finally {
    await context.close();
  }
});

test('WebGPU: the 8-bit and 4-bit files match PyTorch running their rounded weights on the 16 prompts, and the originals stay cached', async ({}, testInfo) => {
  const context = await openProfile(testInfo);
  const watched = watchContext(context);
  try {
    const page = await openEngine(context);
    for (const model of ROUNDED) {
      await loadOrThrow(page, model);
      await checkPrompts(page, model, `${model}, WebGPU, 16 prompts`, testInfo);
      await timeAt256Tokens(page, model, `${model}, WebGPU, 256 tokens`, testInfo);
    }
    // The page opened with every version cached; the originals load from Cache Storage, not from the network.
    for (const model of ['gpt2', 'qwen3-base'] as const) expect(reportOf(await loadModel(page, model)).source, `${model} after its rounded versions`).toBe('cache');
    expect(watched.problems).toEqual([]);
  } finally {
    await context.close();
  }
});

test("CPU without WebGPU: GPT-2's 8-bit and 4-bit files match PyTorch running their rounded weights on the 16 prompts", async ({}, testInfo) => {
  const context = await openProfile(testInfo, ['--disable-gpu']);
  const watched = watchContext(context);
  try {
    const page = await openEngine(context);
    for (const model of ['gpt2-8bit', 'gpt2-4bit'] as const) {
      await loadOrThrow(page, model);
      await checkPrompts(page, model, `${model}, CPU, 16 prompts`, testInfo);
      await timeAt256Tokens(page, model, `${model}, CPU, 256 tokens`, testInfo);
    }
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

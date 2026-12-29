import { expect, test, type Page, type TestInfo } from '@playwright/test';
import greedyFixture from '../../tools/fixtures/greedy.json' with { type: 'json' };
import { MAX_SEED, type GenerationMode } from '../src/engine/generate';
import { MODELS, type FamilyKey } from '../src/engine/models';
import { analyzeInPage, generateInPage, loadOrThrow, openEngine, openProfile, probsInPage, record, resultOf, watchContext, wholePrompt } from './helpers';

/** A step whose PyTorch top two probabilities are closer than this is a near tie (DESIGN.md sections 7 and 16). */
const NEAR_TIE_MARGIN = 1e-5;

interface NearTie {
  readonly prompt: string;
  readonly step: number;
  readonly pytorchId: number;
  readonly browserId: number;
  readonly gap: number;
}

/**
 * Generates greedily from each fixture prompt, one token at a time as the page does: run the prompt with the
 * tokens so far, generate from that run, append the ID. Compares every step with PyTorch's greedy steps.
 */
async function checkGreedy(page: Page, model: FamilyKey, testInfo: TestInfo): Promise<void> {
  let matchedSteps = 0;
  let largestProbabilityDifference = 0;
  let smallestTopTwoGap = Number.POSITIVE_INFINITY;
  const nearTies: NearTie[] = [];
  for (const entry of greedyFixture[model].prompts) {
    const name = JSON.stringify(entry.prompt);
    let continuationIds: number[] = [];
    let decoded = { text: '', pendingBytes: '' };
    for (const [index, step] of entry.steps.entries()) {
      const where = `${name}, step ${index + 1}`;
      const run = resultOf(await analyzeInPage(page, wholePrompt(model, entry.prompt, { continuationIds })));
      if (index === 0) expect(run.tokens.map((token) => token.id), `input IDs of ${name}`).toEqual(entry.input_ids);
      expect(run.continuation, `the run's decoded continuation before ${where}`).toEqual(decoded);
      const generated = resultOf(await generateInPage(page, run.runId, { mode: 'greedy' }));
      const gap = step.probability - step.runner_up_probability;
      smallestTopTwoGap = Math.min(smallestTopTwoGap, gap);
      if (generated.token.id !== step.id) {
        expect(gap, `${where}: the page chose ${generated.token.id}, PyTorch ${step.id}`).toBeLessThan(NEAR_TIE_MARGIN);
        expect(generated.token.id, `${where}: a near tie picks PyTorch's runner-up`).toBe(step.runner_up_id);
        nearTies.push({ prompt: entry.prompt, step: index + 1, pytorchId: step.id, browserId: generated.token.id, gap });
        continuationIds = [...continuationIds, step.id];
        decoded = { text: step.text, pendingBytes: step.pending_bytes };
        continue;
      }
      matchedSteps++;
      largestProbabilityDifference = Math.max(largestProbabilityDifference, Math.abs(generated.p - step.probability));
      expect(generated.token.isEndOfText, where).toBe(step.is_end_of_text);
      expect(generated.continuationIds, where).toEqual([...continuationIds, step.id]);
      expect(generated.decoded, `decoded after ${where}`).toEqual({ text: step.text, pendingBytes: step.pending_bytes });
      continuationIds = [...generated.continuationIds];
      decoded = generated.decoded;
    }
    if (entry.steps.at(-1)?.is_end_of_text === true) {
      const ended = resultOf(await analyzeInPage(page, wholePrompt(model, entry.prompt, { continuationIds })));
      expect(ended.continuation).toEqual(decoded);
      expect(await generateInPage(page, ended.runId, { mode: 'greedy' }), `generating after end of text, ${name}`).toMatchObject({
        ok: false,
        code: 'invalid-request',
      });
    }
  }
  const tolerance = MODELS[model].probabilityTolerance;
  await record(
    `${model}, WebGPU, greedy generation`,
    { matchedSteps, nearTies, smallestTopTwoGap, largestProbabilityDifference, probabilityTolerance: tolerance },
    testInfo,
  );
  expect(largestProbabilityDifference).toBeLessThanOrEqual(tolerance);
}

test('WebGPU: greedy generation gives PyTorch greedy tokens and decoded text, for both models', async ({}, testInfo) => {
  const context = await openProfile(testInfo);
  const watched = watchContext(context);
  try {
    const page = await openEngine(context);
    for (const model of ['gpt2', 'qwen3-base'] as const) {
      await loadOrThrow(page, model);
      await checkGreedy(page, model, testInfo);
    }
    expect(watched.problems).toEqual([]);
  } finally {
    await context.close();
  }
});

test('Seeded sampling repeats; generate refuses bad settings and the token limit', async ({}, testInfo) => {
  const context = await openProfile(testInfo);
  const watched = watchContext(context);
  try {
    const page = await openEngine(context);
    await loadOrThrow(page, 'gpt2');
    const run = resultOf(await analyzeInPage(page, wholePrompt('gpt2', 'Party emojis: 🎉')));

    const sample: GenerationMode = { mode: 'sample', temperature: 0.8, seed: 7 };
    const first = resultOf(await generateInPage(page, run.runId, sample));
    const again = resultOf(await generateInPage(page, run.runId, sample));
    expect({ ...again, request: null }).toEqual({ ...first, request: null });
    const probability = await probsInPage(page, run.runId, [first.token.id]);
    expect(first.p).toBe(probability.items[0]?.p);

    const drawn: number[] = [];
    for (let seed = 1; seed <= 20; seed++) {
      drawn.push(resultOf(await generateInPage(page, run.runId, { mode: 'sample', temperature: 0.8, seed })).token.id);
    }
    await record('gpt2, WebGPU, 20 seeds at temperature 0.8', { distinctTokens: new Set(drawn).size, drawn }, testInfo);

    const refused = async (generation: GenerationMode) => {
      const outcome = await generateInPage(page, run.runId, generation);
      return outcome.ok ? 'generated' : outcome.code;
    };
    expect(await refused({ mode: 'sample', temperature: 0, seed: 1 })).toBe('invalid-request');
    expect(await refused({ mode: 'sample', temperature: 1, seed: -1 })).toBe('invalid-request');
    expect(await refused({ mode: 'sample', temperature: 1, seed: MAX_SEED + 1 })).toBe('invalid-request');

    const longest = resultOf(await analyzeInPage(page, wholePrompt('gpt2', ' a'.repeat(254))));
    const nextId = resultOf(await generateInPage(page, longest.runId, { mode: 'greedy' })).token.id;
    const full = resultOf(await analyzeInPage(page, wholePrompt('gpt2', ' a'.repeat(254), { continuationIds: [nextId] })));
    expect(full.limit).toEqual({ maxTokens: 256, used: 256 });
    expect(await generateInPage(page, full.runId, { mode: 'greedy' })).toMatchObject({
      ok: false,
      code: 'over-token-limit',
      limit: { maxTokens: 256, used: 257 },
    });
    expect(watched.problems).toEqual([]);
  } finally {
    await context.close();
  }
});

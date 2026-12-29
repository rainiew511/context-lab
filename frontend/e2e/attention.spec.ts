import { expect, test, type Page, type TestInfo } from '@playwright/test';
import attentionFixture from '../../tools/fixtures/attention.json' with { type: 'json' };
import type { BucketShare, HeadSelection } from '../src/engine/attention';
import type { AnalyzeResult } from '../src/engine/messages';
import { MODELS, type FamilyKey } from '../src/engine/models';
import type { Segment } from '../src/engine/ownership';
import { analyzeInPage, loadOrThrow, openEngine, openProfile, record, resultOf, watchContext, wholePrompt } from './helpers';

/** Largest allowed difference in attention from PyTorch float32, for both models (DESIGN.md section 16). */
const ATTENTION_TOLERANCE = 1e-4;

/** The check prompt as in DESIGN.md section 11's example: a card, a paragraph break and the question. */
const SEGMENTS: Segment[] = [
  { kind: 'card', cardId: 'c1', lineageId: 'l1', start: 0, end: 28 },
  { kind: 'question-joiner', start: 28, end: 30 },
  { kind: 'question', start: 30, end: 64 },
];

/** Heads whose bucket shares are compared: DESIGN.md section 11's example head, and the model's starting head. */
function shareSelections(model: FamilyKey): readonly HeadSelection[] {
  return [{ layer: 8, head: 5 }, MODELS[model].startingHead];
}

interface AttentionCheck {
  readonly largestRowDifference: number;
  readonly largestRowAt: string;
  readonly largestMatrixDifference: number;
  readonly largestRowSumError: number;
  readonly thumbnails: { readonly size: number; readonly bytes: number; readonly mismatchedCells: number };
  readonly recomputedResponses: number;
  readonly shares: ReadonlyArray<readonly BucketShare[]>;
}

/**
 * Compares the run's attention with PyTorch's, in the page: every head's row at the final position, one head's
 * full matrix, and that head's thumbnail against its matrix.
 */
async function checkAttention(page: Page, runId: string, model: FamilyKey): Promise<AttentionCheck> {
  const fixture = attentionFixture[model];
  return page.evaluate(
    async ({ run, finalRows, matrix, heads, shareSelections }) => {
      const engine = window.contextLabEngine;
      if (engine === undefined) throw new Error('the page has no engine test hook');
      const tokens = finalRows[0]?.[0]?.length ?? 0;
      const position = tokens - 1;
      let recomputedResponses = 0;
      const count = <Result extends { readonly recomputed: boolean }>(result: Result) => {
        if (result.recomputed) recomputedResponses++;
        return result;
      };
      const largestDifference = (values: Float32Array, expected: readonly number[]) => {
        if (values.length !== expected.length) throw new Error(`${values.length} values, PyTorch has ${expected.length}`);
        return values.reduce((largest, value, index) => Math.max(largest, Math.abs(value - (expected[index] as number))), 0);
      };
      let largestRowDifference = 0;
      let largestRowAt = '';
      let largestRowSumError = 0;
      for (const [layer, layerRows] of finalRows.entries()) {
        for (const [head, expected] of layerRows.entries()) {
          const result = count(await engine.attentionRow(run, position, { layer, head }));
          const difference = largestDifference(result.row, expected);
          if (difference > largestRowDifference) [largestRowDifference, largestRowAt] = [difference, `layer ${layer}, head ${head}`];
          largestRowSumError = Math.max(largestRowSumError, Math.abs(result.sum - 1));
        }
      }

      const allRows = count(await engine.attentionRows(run, position));
      if (allRows.rows.length !== finalRows.length * heads * tokens) throw new Error(`attentionRows gave ${allRows.rows.length} values`);
      for (const [layer, layerRows] of finalRows.entries()) {
        for (const [head, expected] of layerRows.entries()) {
          const start = (layer * heads + head) * tokens;
          const difference = largestDifference(allRows.rows.slice(start, start + tokens), expected);
          if (difference > largestRowDifference) [largestRowDifference, largestRowAt] = [difference, `layer ${layer}, head ${head}, from attentionRows`];
        }
      }

      const matrixResult = count(await engine.attentionMatrix(run, matrix.layer, matrix.head));
      const largestMatrixDifference = largestDifference(matrixResult.values, matrix.values.flat());
      const thumbnails = count(await engine.attentionThumbs(run));
      const offset = (matrix.layer * heads + matrix.head) * thumbnails.size * thumbnails.size;
      let mismatchedCells = 0;
      matrixResult.values.forEach((value, index) => {
        if (thumbnails.data[offset + index] !== Math.round(255 * Math.sqrt(value))) mismatchedCells++;
      });

      const shares = [];
      for (const selection of shareSelections) shares.push(count(await engine.attentionRow(run, position, selection)).shares);
      return {
        largestRowDifference,
        largestRowAt,
        largestMatrixDifference,
        largestRowSumError,
        thumbnails: { size: thumbnails.size, bytes: thumbnails.data.length, mismatchedCells },
        recomputedResponses,
        shares,
      };
    },
    { run: runId, finalRows: fixture.final_rows, matrix: fixture.matrix, heads: MODELS[model].heads, shareSelections: shareSelections(model) },
  );
}

/** PyTorch's row for the head at the final position. */
function pytorchRow(model: FamilyKey, selection: HeadSelection): readonly number[] {
  return attentionFixture[model].final_rows[selection.layer]?.[selection.head] ?? [];
}

/** The largest difference between the page's bucket shares and shares added up from PyTorch's rows, with the same buckets. */
function largestShareDifference(model: FamilyKey, tokens: AnalyzeResult['tokens'], shares: ReadonlyArray<readonly BucketShare[]>): number {
  let largest = 0;
  shareSelections(model).forEach((selection, index) => {
    const row = pytorchRow(model, selection);
    const expected = new Map<string, number>();
    tokens.forEach((token, position) => expected.set(token.bucket, (expected.get(token.bucket) ?? 0) + (row[position] as number)));
    const shown = shares[index] ?? [];
    expect(shown.map((share) => share.bucket)).toEqual([...expected.keys()]);
    expect(shown.find((share) => share.bucket === 'card:c1')?.lineageId).toBe('l1');
    for (const share of shown) largest = Math.max(largest, Math.abs(share.share - (expected.get(share.bucket) ?? Number.NaN)));
  });
  return largest;
}

/** Runs the check prompt with the example's segments, compares its attention with PyTorch's and returns the run. */
async function checkModel(page: Page, model: FamilyKey, label: string, testInfo: TestInfo): Promise<AnalyzeResult> {
  const fixture = attentionFixture[model];
  const run = resultOf(await analyzeInPage(page, wholePrompt(model, fixture.prompt, { segments: SEGMENTS })));
  expect(run.tokens.map((token) => token.id)).toEqual(fixture.input_ids);
  const check = await checkAttention(page, run.runId, model);
  const largestShare = largestShareDifference(model, run.tokens, check.shares);
  const { shares, ...measured } = check;
  await record(
    label,
    {
      ...measured,
      largestShareDifference: largestShare,
      shares: shares.map((selectionShares) => selectionShares.map((share) => `${share.bucket} ${share.share.toFixed(3)}`).join(', ')),
    },
    testInfo,
  );
  for (const difference of [check.largestRowDifference, check.largestMatrixDifference, largestShare]) {
    expect(difference).toBeLessThanOrEqual(ATTENTION_TOLERANCE);
  }
  expect(check.largestRowSumError).toBeLessThan(1e-5);
  const tokens = run.tokens.length;
  expect(check.thumbnails).toEqual({ size: tokens, bytes: MODELS[model].layers * MODELS[model].heads * tokens * tokens, mismatchedCells: 0 });
  expect(check.recomputedResponses).toBe(0);
  return run;
}

test('WebGPU: attention matches PyTorch for both models, and dropped attention is computed again', async ({}, testInfo) => {
  const context = await openProfile(testInfo);
  const watched = watchContext(context);
  try {
    const page = await openEngine(context);
    await loadOrThrow(page, 'qwen3-base');
    const checkRun = await checkModel(page, 'qwen3-base', 'qwen3-base, WebGPU, attention', testInfo);

    const longRuns: AnalyzeResult[] = [];
    for (let index = 0; index < 3; index++) longRuns.push(resultOf(await analyzeInPage(page, wholePrompt('qwen3-base', ' a'.repeat(255)))));
    const [firstLong, , lastLong] = longRuns;
    if (firstLong === undefined || lastLong === undefined) throw new Error('three long runs expected');
    expect(lastLong.store.attentionDroppedRunIds).toEqual([checkRun.runId, firstLong.runId]);
    const again = await checkAttention(page, checkRun.runId, 'qwen3-base');
    const { shares: _shares, ...measured } = again;
    await record('qwen3-base, WebGPU, attention computed again after it was dropped', measured, testInfo);
    expect(again.recomputedResponses).toBe(1);
    for (const difference of [again.largestRowDifference, again.largestMatrixDifference]) {
      expect(difference).toBeLessThanOrEqual(ATTENTION_TOLERANCE);
    }

    const errors = await page.evaluate(async (run) => {
      const engine = window.contextLabEngine;
      if (engine === undefined) throw new Error('the page has no engine test hook');
      const codeOf = (request: Promise<unknown>) => request.then(() => 'resolved', (error: { code?: string }) => error.code ?? 'no code');
      const firstHead = { layer: 0, head: 0 };
      return {
        position: await codeOf(engine.attentionRow(run, 99, firstHead)),
        layer: await codeOf(engine.attentionRow(run, 0, { layer: 99, head: 0 })),
        head: await codeOf(engine.attentionMatrix(run, 0, 99)),
        layerAverage: await codeOf(engine.attentionRow(run, 0, { layer: 0 } as unknown as typeof firstHead)),
        everyHead: await codeOf(engine.attentionRow(run, 0, 'all' as unknown as typeof firstHead)),
        unknownRun: await codeOf(engine.attentionThumbs('r_unknown')),
        alreadyAborted: await codeOf(engine.attentionRow(run, 0, firstHead, { signal: AbortSignal.abort() })),
      };
    }, checkRun.runId);
    expect(errors).toEqual({
      position: 'invalid-request',
      layer: 'invalid-request',
      head: 'invalid-request',
      layerAverage: 'invalid-request',
      everyHead: 'invalid-request',
      unknownRun: 'unknown-run',
      alreadyAborted: 'cancelled',
    });

    await loadOrThrow(page, 'gpt2');
    await checkModel(page, 'gpt2', 'gpt2, WebGPU, attention', testInfo);
    const afterSwitch = await page.evaluate(
      async ({ dropped, kept }) => {
        const engine = window.contextLabEngine;
        if (engine === undefined) throw new Error('the page has no engine test hook');
        const outcome = (request: Promise<{ readonly recomputed: boolean }>) =>
          request.then(
            (result) => (result.recomputed ? 'recomputed' : 'stored'),
            (error: { code?: string }) => error.code ?? 'no code',
          );
        const firstHead = { layer: 0, head: 0 };
        return { dropped: await outcome(engine.attentionRow(dropped, 0, firstHead)), kept: await outcome(engine.attentionRow(kept, 0, firstHead)) };
      },
      { dropped: firstLong.runId, kept: lastLong.runId },
    );
    expect(afterSwitch).toEqual({ dropped: 'model-not-ready', kept: 'stored' });
    expect(watched.problems).toEqual([]);
  } finally {
    await context.close();
  }
});

test('CPU without WebGPU: GPT-2 attention matches PyTorch', async ({}, testInfo) => {
  const context = await openProfile(testInfo, ['--disable-gpu']);
  const watched = watchContext(context);
  try {
    const page = await openEngine(context);
    await loadOrThrow(page, 'gpt2');
    await checkModel(page, 'gpt2', 'gpt2, CPU, attention', testInfo);
    expect(watched.problems).toEqual([]);
  } finally {
    await context.close();
  }
});

import { mkdirSync, writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { test } from '@playwright/test';
import { MODELS } from '../src/engine/models';
import { EXAMPLES, exampleContext } from '../src/examples/examples';
import { recordingPath, type RecordedRun, type Recording } from '../src/examples/recording';
import { DEFAULT_JOINER, assemble } from '../src/prompt/text';
import { candidateUnion } from '../src/state/compare';
import { loadOrThrow, openEngine, openProfile } from './helpers';

/** The most cells a recorded head picture has on each side. */
const THUMBNAIL_CELLS = 16;
/** Decimal places kept for recorded attention values. */
const DECIMALS = 7;

test.skip(process.env.RECORD_EXAMPLES !== '1', 'records only through npm run record-examples');

const rounded = (values: readonly number[]) => values.map((value) => Number(value.toFixed(DECIMALS)));

test("Record every example on both models, with this page's own engine on WebGPU (DESIGN.md section 13)", async ({}, testInfo) => {
  test.setTimeout(30 * 60_000);
  const context = await openProfile(testInfo);
  const page = await openEngine(context);
  const recordedOn = new Date().toISOString().slice(0, 10);
  try {
    for (const model of ['gpt2', 'qwen3-base'] as const) {
      await loadOrThrow(page, model);
      for (const example of EXAMPLES) {
        const runs: Partial<Record<'A' | 'B', RecordedRun>> = {};
        for (const key of ['A', 'B'] as const) {
          const prompt = assemble({
            context: exampleContext(example, key),
            questionJoiner: DEFAULT_JOINER,
            question: key === 'A' ? example.a.question : example.b.question,
          });
          const recordedRun = await page.evaluate(
            async ({ chosen, text, segments, startingHead, layers, heads, cells }) => {
              const engine = window.contextLabEngine;
              if (engine === undefined) throw new Error('the page has no engine test hook');
              const analyzed = await engine.analyze({ slot: { slot: 'A', lifecycle: 'recording', revision: 0 }, model: chosen, prompt: text, segments });
              const position = analyzed.tokens.length - 1;
              const rows: number[][][] = [];
              for (let layer = 0; layer < layers; layer++) {
                const layerRows: number[][] = [];
                for (let head = 0; head < heads; head++) layerRows.push(Array.from((await engine.attentionRow(analyzed.runId, position, { layer, head })).row));
                rows.push(layerRows);
              }
              const matrix = await engine.attentionMatrix(analyzed.runId, startingHead.layer, startingHead.head);
              const thumbs = await engine.attentionThumbs(analyzed.runId, { size: cells });
              let binary = '';
              for (let start = 0; start < thumbs.data.length; start += 8192) binary += String.fromCharCode(...thumbs.data.subarray(start, start + 8192));
              const result = { ...analyzed, tokens: analyzed.tokens.map(({ utf16Start: _start, utf16End: _end, ...token }) => token) };
              return {
                result,
                segments,
                position,
                rows,
                matrix: { layer: startingHead.layer, head: startingHead.head, values: Array.from(matrix.values) },
                thumbs: { layers: thumbs.layers, heads: thumbs.heads, size: thumbs.size, data: btoa(binary) },
              };
            },
            {
              chosen: model,
              text: prompt.text,
              segments: prompt.segments,
              startingHead: MODELS[model].startingHead,
              layers: MODELS[model].layers,
              heads: MODELS[model].heads,
              cells: THUMBNAIL_CELLS,
            },
          );
          runs[key] = {
            ...recordedRun,
            rows: recordedRun.rows.map((layerRows) => layerRows.map(rounded)),
            matrix: { ...recordedRun.matrix, values: rounded(recordedRun.matrix.values) },
          };
        }
        const { A, B } = runs;
        if (A === undefined || B === undefined) throw new Error('both runs expected');
        const ids = candidateUnion(A.result.next.top, B.result.next.top);
        const { union, lens } = await page.evaluate(
          async ({ a, b, positions, tokenIds }) => {
            const engine = window.contextLabEngine;
            if (engine === undefined) throw new Error('the page has no engine test hook');
            return {
              union: { A: await engine.probs(a, tokenIds), B: await engine.probs(b, tokenIds) },
              lens: { A: await engine.lens(a, positions.A, tokenIds), B: await engine.lens(b, positions.B, tokenIds) },
            };
          },
          { a: A.result.runId, b: B.result.runId, positions: { A: A.position, B: B.position }, tokenIds: ids },
        );
        const recording: Recording = { example: example.id, model, fileSha256: MODELS[model].fileSha256, recordedOn, runs: { A, B }, union: { ids, ...union }, lens };
        const path = resolve(testInfo.project.testDir, '..', 'public', recordingPath(model, example.id));
        mkdirSync(dirname(path), { recursive: true });
        const json = JSON.stringify(recording);
        writeFileSync(path, json);
        const top = (run: RecordedRun) => `${JSON.stringify(run.result.next.top[0]?.piece)} ${((run.result.next.top[0]?.p ?? 0) * 100).toFixed(1)}%`;
        console.log(`RECORDED ${model} ${example.id}: ${json.length} bytes; A's top ${top(A)}, B's top ${top(B)}`);
      }
    }
  } finally {
    await context.close();
  }
});

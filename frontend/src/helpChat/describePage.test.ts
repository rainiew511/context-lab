import { describe, expect, it } from 'vitest';
import { MODELS, type ModelKey } from '../engine/models';
import { exampleById } from '../examples/examples';
import type { Recording } from '../examples/recording';
import type { PageEnvironment } from '../state/environment';
import { createPageStore, everythingOnOf, probabilitiesKey, shownRun, type PageEngine, type PageStore } from '../state/store';
import { selectionLabel } from '../viz/format';
import { describePage, MAX_PAGE_DESCRIPTION_CHARACTERS, MAX_PROMPT_CHARACTERS_DESCRIBED } from './describePage';

const RECORDINGS = Object.values(import.meta.glob<Recording>('../../public/examples/*/*.json', { eager: true, import: 'default' }));
const FAKE_NEWS = exampleById('fake-news');
const recordingOf = (model: ModelKey) => RECORDINGS.find((recording) => recording.model === model && recording.example === 'fake-news');

const unavailable = () => Promise.reject(new Error('this test has no engine'));

/** An engine that never finishes loading, so the page shows the example's recording. */
const idleEngine: PageEngine = {
  load: () => new Promise(() => undefined),
  analyze: unavailable,
  attentionRow: unavailable,
  attentionMatrix: unavailable,
  attentionThumbs: unavailable,
  generate: unavailable,
  probs: unavailable,
  lens: unavailable,
  onStatus: () => () => undefined,
  onDeviceLost: () => () => undefined,
};

/** A browser with or without WebGPU that hasn't downloaded any model and serves the recordings. */
function browser(webGpu: boolean): PageEnvironment {
  return {
    webGpuAvailable: async () => webGpu,
    modelCached: async () => false,
    loadRecording: async (model, example) => RECORDINGS.find((recording) => recording.model === model && recording.example === example) ?? null,
  };
}

/** Lets the recording's runs, chances and attention reach the store. */
async function settle() {
  for (let round = 0; round < 10; round += 1) await new Promise((resolve) => setTimeout(resolve, 0));
}

async function openPage(options: { readonly webGpu?: boolean; readonly opening?: 'fake-news' | null } = {}): Promise<PageStore> {
  const store = createPageStore(idleEngine, browser(options.webGpu ?? true), 'gpt2', {
    openingExample: options.opening === undefined ? 'fake-news' : options.opening,
    autoRunMilliseconds: null,
  });
  await store.getState().start();
  await settle();
  return store;
}

const lines = (text: string) => text.split('\n');

describe('the page description', () => {
  it('describes the opening Fake news recording: the model, the result sentence, both prompts and their next tokens', async () => {
    const store = await openPage();
    const text = describePage(store.getState(), { resultsOpen: false });
    const recording = recordingOf('gpt2');
    expect(lines(text).slice(0, 7)).toEqual([
      'Model: GPT-2 small, 12 layers with 12 attention heads each.',
      'Bits per weight: 32, the original weights. The bits switch in the model, dimmed until the model runs live, loads 8 or 4 bits per weight.',
      'Running: not yet. The model isn\'t downloaded in this browser; the page waits for the visitor to click "Run it live in your browser (498 MB, once)".',
      'Showing: A vs B.',
      'Example: Fake news, as loaded.',
      '',
      'Result sentence: The chance of Apple rises from 0.8% in A to 19.4% in B. A’s top guess is Nvidia, 16.5%.',
    ]);
    expect(text).toContain(`Prompt A (the real plan):\n- Card 1, only in A: ${JSON.stringify(FAKE_NEWS.a.cards[0])}\n- Sentence to finish: ${JSON.stringify(FAKE_NEWS.a.question)}`);
    expect(text).toContain(`Prompt B (with the fake news):\n- Card 1, only in B: ${JSON.stringify(FAKE_NEWS.b.cards[0])}`);
    expect(text).toContain(`- Result: a recording made on ${recording?.recordedOn}, shown with dotted answer boxes.`);
    expect(text).toMatch(/- The 5 likeliest next tokens: Nvidia 16\.5%, (.+ \d+\.\d%, ){3}.+ \d+\.\d%\./);
    expect(lines(text).at(-1)).toBe('Results below the chance bars: closed; the model\'s "Look inside: attention" button opens them.');
  });

  it('says which parts are switched off, and each next token’s chance with everything on (DESIGN.md section 14)', async () => {
    const store = await openPage();
    const switchedOff = { heads: [{ layer: 10, head: 7 }], layers: [11] };
    const opened = store.getState();
    const runs = { ...opened.runs };
    for (const key of ['A', 'B'] as const) {
      const runId = opened.slots[key]?.runId ?? null;
      const run = runId === null ? undefined : runs[runId];
      if (runId === null || run === undefined) throw new Error('expected the recorded runs');
      const { recorded: _recorded, ...live } = run;
      const everythingOn = { runId: `${runId}:everything-on`, next: { ...run.result.next, top: [{ id: 1, piece: ' Former', p: 0.5 }, ...run.result.next.top] } };
      runs[runId] = { ...live, identity: { ...run.identity, switchedOff }, result: { ...run.result, identity: { ...run.result.identity, switchedOff }, everythingOn } };
    }
    store.setState({ runs, switchedOff });
    const state = store.getState();
    const probabilities = { ...state.fetched.probabilities };
    for (const key of ['A', 'B'] as const) {
      const run = shownRun(state, key);
      const twin = everythingOnOf(state, key);
      if (run === null || twin === null) throw new Error('expected a run with parts off');
      // With everything on, each candidate had half its chance now; the former top guess has 0.1% now.
      const items = twin.ids.map((id) => ({ id, piece: '', p: (run.result.next.top.find((token) => token.id === id)?.p ?? 0) / 2, logp: 0, rank: 0 }));
      probabilities[probabilitiesKey(twin.runId, twin.ids)] = { status: 'ready', result: { run: twin.runId, position: 0, items } };
      probabilities[probabilitiesKey(run.runId, [1])] = { status: 'ready', result: { run: run.runId, position: 0, items: [{ id: 1, piece: ' Former', p: 0.001, logp: 0, rank: 50 }] } };
    }
    store.setState({ fetched: { ...state.fetched, probabilities } });

    const text = describePage(store.getState(), { resultsOpen: false });
    expect(lines(text)[2]).toBe('Switched off: layer 11 (the whole layer); layer 10, head 7. Both prompts run with these parts off.');
    expect(text).toContain('- Result: live, with 1 head and 1 layer switched off.');
    expect(text).toContain('- The 5 likeliest next tokens: Apple 19.4% (9.7% with everything on), ');
    expect(text).toContain('- With everything on, the top guess was Former, 50.0%, and 0.1% now.');
  });

  it("says a rounded version's bits, and what the bits switch loads (DESIGN.md section 14)", async () => {
    const store = await openPage();
    store.setState((state) => ({ model: 'gpt2-4bit', engine: { ...state.engine, loadedModel: 'gpt2-4bit', waitingForClick: null } }));
    const text = describePage(store.getState(), { resultsOpen: false });
    expect(lines(text).slice(0, 3)).toEqual([
      'Model: GPT-2 small, 12 layers with 12 attention heads each.',
      "Bits per weight: 4, the original's 32-bit weights rounded in groups of 32 numbers that share one scale, with nothing trained again. The bits switch in the model loads 32 or 8 bits per weight.",
      'Running: live in this browser, on WebGPU.',
    ]);
  });

  it('describes the open Attention tab: the head, each prompt’s focus token and where its attention goes', async () => {
    const store = await openPage();
    store.getState().showTab('attention');
    await settle();
    const text = describePage(store.getState(), { resultsOpen: true });
    expect(text).toContain(
      `Results below the chance bars: open, on the Attention tab.\nHead: ${selectionLabel(MODELS.gpt2.startingHead)}, one of 144.\nIn A vs B, the page shows this attention as lines in each prompt's reading view, without share bars.`,
    );
    for (const key of ['A', 'B']) {
      expect(text).toMatch(new RegExp(`Prompt ${key}'s focus token: ".+" at position \\d+, the last prompt token\\.`));
      expect(text).toMatch(new RegExp(`Prompt ${key}'s attention from the focus token, by part of the prompt: (start token|card 1|question|joiners and spacing) \\d+\\.\\d%`));
    }
  });

  it("describes the logit lens beside the head pictures: each layer's top guess and the chart's word (DESIGN.md section 14)", async () => {
    const store = await openPage();
    store.getState().showTab('attention');
    await settle();
    const text = describePage(store.getState(), { resultsOpen: true });
    expect(text).toContain("Prompt B's logit lens at \" by\", the top guess if the model stopped there: before any layer \" corrid\" 64.2%; after layer 0");
    expect(text).toContain('after layer 9 " Microsoft" 29.8%; after layer 10 " Apple" 90.2%; after layer 11 " Apple" 19.4%.');
    expect(text).toMatch(/The lens chart's word " Apple" in prompt B: before any layer [^\n]*after layer 10 90\.2%, after layer 11 19\.4%\./);
    expect(text).toContain("Prompt A's logit lens at \" by\"");
  });

  it('lists 10 next tokens while the Next word tab is open, and the token counts on the Tokens tab', async () => {
    const store = await openPage();
    store.getState().showTab('next');
    expect(describePage(store.getState(), { resultsOpen: true })).toContain('- The 10 likeliest next tokens: Nvidia 16.5%');
    store.getState().showTab('tokens');
    expect(describePage(store.getState(), { resultsOpen: true })).toMatch(/Prompt A's tokens by part: card 1 \d+, question \d+, joiners and spacing 2, start token 1\./);
  });

  it('says when a result is faded because its prompt changed', async () => {
    const store = await openPage();
    store.getState().setQuestion('B', 'Next year, its language model will run on');
    const text = describePage(store.getState(), { resultsOpen: false });
    expect(text).toContain('Example: none now; the prompts started as the Fake news example and were edited.');
    expect(text).toContain('Result sentence, faded because a prompt changed after its run: The chance of Apple');
    expect(text).toContain('- Sentence to finish: "Next year, its language model will run on"');
    expect(text).toMatch(/Prompt B:\n(.+\n)+- Result: a recording made on [\d-]+, shown with dotted answer boxes; faded, because the prompt changed after this run\./);
  });

  it('says why Qwen shows a read-only recording in a browser without WebGPU', async () => {
    const store = await openPage({ webGpu: false });
    await store.getState().selectModel('qwen3-base');
    await settle();
    const text = describePage(store.getState(), { resultsOpen: false });
    expect(lines(text).slice(0, 3)).toEqual([
      'Model: Qwen3-0.6B-Base, 28 layers with 16 attention heads each.',
      'Bits per weight: 16, the original weights. The bits switch in the model, dimmed until the model runs live, loads 8 or 4 bits per weight.',
      "Running: no. Qwen3-0.6B-Base needs WebGPU, which this browser doesn't offer, so the page shows recorded results.",
    ]);
    expect(text).toContain("- Read-only: this browser can't run the model, so the recorded example can't be edited.");
    expect(text).toContain('Result sentence: The chance of Apple rises from <0.1% in A to 28.4% in B. A’s top guess is Nvidia, 74.2%.');
  });

  it('describes a page without an example or prompt B', async () => {
    const store = await openPage({ opening: null });
    const text = describePage(store.getState(), { resultsOpen: false });
    expect(text).toContain('Showing: prompt A; there is no prompt B.');
    expect(text).toContain('Example: none; the visitor wrote these prompts.');
    expect(text).toContain('Prompt A:\n- No cards.\n- Sentence to finish: ""\n- Result: none yet.');
    expect(text).toContain('Prompt B: none.');
  });

  it('cuts very long prompts, so the description stays within the Worker’s limit', async () => {
    const store = await openPage();
    for (const key of ['A', 'B'] as const) {
      const card = store.getState().slots[key]?.context.cards[0];
      if (card === undefined) throw new Error(`prompt ${key} has no card`);
      store.getState().setCardText(key, card.id, 'Breaking news, again and again. '.repeat(400));
      store.getState().setQuestion(key, 'And next year the answer is '.repeat(20));
    }
    const text = describePage(store.getState(), { resultsOpen: false });
    expect([...text].length).toBeLessThanOrEqual(MAX_PAGE_DESCRIPTION_CHARACTERS);
    expect(text.split('- The rest of this prompt is left out of this description.')).toHaveLength(3);
    const promptA = text.slice(text.indexOf('Prompt A:'), text.indexOf('- The rest of this prompt'));
    expect([...promptA].length).toBeLessThanOrEqual(MAX_PROMPT_CHARACTERS_DESCRIBED + 'Prompt A:\n'.length);
  });
});

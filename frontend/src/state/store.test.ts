import { afterEach, beforeAll, describe, expect, it, vi } from 'vitest';
import type { LensResult } from '../engine/lens';
import type { AnalyzeInput, PageAnalyzeResult } from '../engine/client';
import type { GenerationMode } from '../engine/generate';
import type { GenerateResult, LoadReport, ProbabilitiesResult, SlotRequestEnvelope } from '../engine/messages';
import { MODELS, type ModelKey } from '../engine/models';
import type { Bucket } from '../engine/ownership';
import { EVERYTHING_ON } from '../engine/switches';
import { exampleById, exampleContext, type ExampleId } from '../examples/examples';
import { promptSha256, type Recording } from '../examples/recording';
import { DEFAULT_JOINER, serialize } from '../prompt/text';
import type { PageEnvironment } from './environment';
import {
  AUTO_RUN_MILLISECONDS,
  MAX_UNDO,
  canSwitch,
  canSwitchBits,
  UNDO_BURST_MILLISECONDS,
  continuationEnded,
  correspondence,
  createPageStore,
  decodedContinuation,
  exampleCaption,
  heldExample,
  isReadOnly,
  focusOf,
  generateBlocker,
  isShownRunOutdated,
  lensRead,
  lensWord,
  promptOf,
  runShares,
  selectionKey,
  shownAttentionRow,
  shownLens,
  shownMatrix,
  shownRun,
  shownSelection,
  type PageEngine,
  type PageStore,
} from './store';

/** An attention request the test answers; cancelling it works only while it is waiting, as in the engine's queue. */
interface AttentionCall {
  readonly kind: 'row' | 'matrix' | 'thumbs';
  readonly runId: string;
  /** The position and selection of a row, the layer and head of a matrix. */
  readonly detail: string;
  waiting: boolean;
  cancelled: boolean;
  readonly answer: (result: object) => void;
  readonly fail: (error: unknown) => void;
}

/** An engine whose answers the test releases one by one, in any order. */
function controlledEngine() {
  const calls: Array<{ readonly input: AnalyzeInput; answer: (result?: object) => void; fail: (error: unknown) => void }> = [];
  const attentionCalls: AttentionCall[] = [];
  const probabilityCalls: Array<{
    readonly runId: string;
    readonly tokenIds: readonly number[];
    readonly answer: (result: object) => void;
    readonly fail: (error: unknown) => void;
  }> = [];
  const lensCalls: Array<{
    readonly runId: string;
    readonly position: number;
    readonly tokenIds: readonly number[];
    readonly answer: (result: object) => void;
    readonly fail: (error: unknown) => void;
  }> = [];
  const generateCalls: Array<{
    readonly runId: string;
    readonly slot: Omit<SlotRequestEnvelope, 'id'>;
    readonly generation: GenerationMode;
    readonly answer: (result: object) => void;
    readonly fail: (error: unknown) => void;
  }> = [];
  const loads: ModelKey[] = [];
  let runCount = 0;
  const deviceLostListeners: Array<() => void> = [];
  const attentionCall = <Result>(kind: AttentionCall['kind'], runId: string, detail: string, signal?: AbortSignal) =>
    new Promise<Result>((resolve, reject) => {
      const call: AttentionCall = { kind, runId, detail, waiting: true, cancelled: false, answer: (result) => resolve(result as Result), fail: reject };
      signal?.addEventListener('abort', () => {
        if (!call.waiting) return;
        call.cancelled = true;
        reject({ code: 'cancelled', message: 'cancelled before it started' });
      });
      attentionCalls.push(call);
    });
  const engine: PageEngine = {
    load: async (model) => {
      loads.push(model);
      return {} as LoadReport;
    },
    onStatus: () => () => undefined,
    onDeviceLost: (listener) => {
      deviceLostListeners.push(listener);
      return () => undefined;
    },
    analyze: (input) =>
      new Promise<PageAnalyzeResult>((resolve, reject) => {
        const runId = `r_${++runCount}`;
        calls.push({
          input,
          answer: (result = {}) =>
            resolve({
              runId,
              request: { id: 0, ...input.slot },
              tokens: [],
              limit: { maxTokens: 256, used: 1 },
              continuation: { text: '', pendingBytes: '' },
              next: { position: 0, top: [], entropyBits: 0 },
              ...result,
            } as unknown as PageAnalyzeResult),
          fail: reject,
        });
      }),
    attentionRow: (runId, position, selection, options) => attentionCall('row', runId, `${position} ${selectionKey(selection)}`, options?.signal),
    attentionMatrix: (runId, layer, head, options) => attentionCall('matrix', runId, `${layer}.${head}`, options?.signal),
    attentionThumbs: (runId, options) => attentionCall('thumbs', runId, '', options?.signal),
    probs: (runId, tokenIds) =>
      new Promise<ProbabilitiesResult>((resolve, reject) => {
        probabilityCalls.push({ runId, tokenIds, answer: (result) => resolve(result as ProbabilitiesResult), fail: reject });
      }),
    lens: (runId, position, tokenIds) =>
      new Promise<LensResult>((resolve, reject) => {
        lensCalls.push({ runId, position, tokenIds, answer: (result) => resolve(result as LensResult), fail: reject });
      }),
    generate: (runId, slot, generation) =>
      new Promise<GenerateResult>((resolve, reject) => {
        generateCalls.push({ runId, slot, generation, answer: (result) => resolve(result as GenerateResult), fail: reject });
      }),
  };
  return { engine, calls, attentionCalls, generateCalls, probabilityCalls, lensCalls, loads, deviceLostListeners };
}

/** Tokens of a fake run, one per bucket. */
function tokensOf(...buckets: Bucket[]) {
  return buckets.map((bucket, index) => ({ index, id: index, piece: `t${index}`, special: false, typedAsText: false, start: null, end: null, bucket }));
}

/** A browser for the store: whether it offers WebGPU, the recordings it serves, and which models it has downloaded (all by default). */
function environment(webGpu: boolean, recordings: readonly Recording[] = [], cached: (model: ModelKey) => boolean | Promise<boolean> = () => true): PageEnvironment {
  return {
    webGpuAvailable: async () => webGpu,
    modelCached: async (model) => cached(model),
    loadRecording: async (model, example) => recordings.find((recording) => recording.model === model && recording.example === example) ?? null,
  };
}

/** Lets resolved engine answers reach the store. */
const settle = () => new Promise((resolve) => setTimeout(resolve, 0));

/** A store with GPT-2 loaded, as after the page started. */
async function setup() {
  const { engine, calls, attentionCalls, generateCalls, probabilityCalls, lensCalls } = controlledEngine();
  const store = createPageStore(engine, environment(true));
  await store.getState().start();
  return { store, calls, attentionCalls, generateCalls, probabilityCalls, lensCalls, actions: store.getState() };
}

describe('editing a prompt (DESIGN.md sections 4 and 6)', () => {
  it('parses the text view into cards and keeps card IDs when a paragraph is edited', async () => {
    const { store, actions } = await setup();
    actions.setContextText('A', 'First card.\n\nSecond card.');
    const before = store.getState().slots.A.context.cards.map((card) => card.id);
    actions.setContextText('A', 'First card, edited.\n\nSecond card.');
    expect(store.getState().slots.A.context.cards.map((card) => card.id)).toEqual(before);
    expect(serialize(store.getState().slots.A.context)).toBe('First card, edited.\n\nSecond card.');
  });

  it('splits a card at a typed paragraph break when editing ends, without changing the prompt', async () => {
    const { store, actions } = await setup();
    actions.setContextText('A', 'One card.');
    const cardId = store.getState().slots.A.context.cards[0]?.id ?? '';
    actions.setCardText('A', cardId, 'One card.\n\nAnother card.');
    const typed = promptOf(store.getState().slots.A).text;
    actions.finishCardEdit('A', cardId);
    expect(store.getState().slots.A.context.cards.map((card) => card.text)).toEqual(['One card.', 'Another card.']);
    expect(promptOf(store.getState().slots.A).text).toBe(typed);
  });

  it('maps the shown run onto the new cards when a split keeps the text, and back after undo (DESIGN.md section 6)', async () => {
    const { store, actions, calls } = await setup();
    actions.setContextText('A', 'One.');
    const cardId = store.getState().slots.A.context.cards[0]?.id ?? '';
    actions.setCardText('A', cardId, 'One.\n\nTwo.');
    void actions.run('A');
    const token = (index: number, piece: string, start: number | null, end: number | null, bucket: Bucket) => ({ index, id: index, piece, special: start === null, typedAsText: false, start, end, bucket });
    const inCard = `card:${cardId}` as const;
    calls[0]?.answer({
      tokens: [token(0, '<|endoftext|>', null, null, 'special'), token(1, 'One', 0, 3, inCard), token(2, '.', 3, 4, inCard), token(3, '\n\n', 4, 6, inCard), token(4, 'Two', 6, 9, inCard), token(5, '.', 9, 10, inCard)],
    });
    await settle();
    const runId = store.getState().slots.A.runId;

    actions.finishCardEdit('A', cardId);
    const state = store.getState();
    const [first, second] = state.slots.A.context.cards;
    const run = shownRun(state, 'A');
    if (run === null || first === undefined || second === undefined) throw new Error('expected a run and two cards');
    expect(run.runId).toBe(runId);
    expect(isShownRunOutdated(state, 'A')).toBe(false);
    expect(run.result.tokens.map((each) => each.bucket)).toEqual(['special', `card:${first.id}`, `card:${first.id}`, 'spacing', `card:${second.id}`, `card:${second.id}`]);
    expect(runShares([0.5, 0.125, 0.125, 0.0625, 0.125, 0.0625], run)).toEqual([
      { bucket: 'special', share: 0.5 },
      { bucket: `card:${first.id}`, lineageId: first.lineageId, share: 0.25 },
      { bucket: 'spacing', share: 0.0625 },
      { bucket: `card:${second.id}`, lineageId: second.lineageId, share: 0.1875 },
    ]);

    actions.undo('A');
    expect(shownRun(store.getState(), 'A')?.result.tokens.map((each) => each.bucket)).toEqual(['special', inCard, inCard, inCard, inCard, inCard]);
  });

  it('adds 1 to the revision for each edit, but not for an edit that changes nothing or for switching views', async () => {
    const { store, actions } = await setup();
    actions.setQuestion('A', 'Why?');
    actions.setQuestion('A', 'Why?');
    actions.setView('A', 'text');
    expect(store.getState().slots.A.revision).toBe(1);
  });

  it('undoes up to 50 edits per prompt', async () => {
    const { store, actions } = await setup();
    let time = 0;
    vi.spyOn(Date, 'now').mockImplementation(() => (time += UNDO_BURST_MILLISECONDS + 1));
    for (let edit = 1; edit <= MAX_UNDO + 5; edit++) actions.setQuestion('A', `Question ${edit}`);
    expect(store.getState().slots.A.undo).toHaveLength(MAX_UNDO);
    actions.undo('A');
    expect(store.getState().slots.A.question).toBe(`Question ${MAX_UNDO + 4}`);
  });
});

describe('card edits and undo steps (DESIGN.md section 4.4)', () => {
  afterEach(() => vi.restoreAllMocks());

  it('makes a burst of typing in one field one undo step, and starts a new step after a pause or in another field', async () => {
    const { store, actions } = await setup();
    let time = 0;
    vi.spyOn(Date, 'now').mockImplementation(() => time);
    for (const typed of ['W', 'Wh', 'Why']) {
      actions.setQuestion('A', typed);
      time += 200;
    }
    time += UNDO_BURST_MILLISECONDS + 1;
    actions.setQuestion('A', 'Why?');
    actions.setQuestionJoiner('A', '\n');
    expect(store.getState().slots.A.undo).toHaveLength(3);
    actions.undo('A');
    actions.undo('A');
    expect(store.getState().slots.A.question).toBe('Why');
    actions.undo('A');
    expect(store.getState().slots.A.question).toBe('');
  });

  it('leaves no undo step for a burst of typing that ends where it started', async () => {
    const { store, actions } = await setup();
    let time = 0;
    vi.spyOn(Date, 'now').mockImplementation(() => time);
    actions.setQuestion('A', 'Where');
    time += UNDO_BURST_MILLISECONDS + 1;
    actions.setQuestion('A', 'Where?');
    time += 200;
    actions.setQuestion('A', 'Where');
    expect(store.getState().slots.A.undo.map((content) => content.question)).toEqual(['']);
    time += 200;
    actions.setQuestion('A', 'Where!');
    actions.undo('A');
    expect(store.getState().slots.A.question).toBe('Where');
  });

  it('removes a card that holds only a paragraph break when it loses focus, and the prompt stays as it is', async () => {
    const { store, actions } = await setup();
    actions.setContextText('A', 'One.\n\nTwo.');
    const second = store.getState().slots.A.context.cards[1]?.id ?? '';
    actions.setCardText('A', second, '\n\n');
    const typed = promptOf(store.getState().slots.A).text;
    actions.finishCardEdit('A', second);
    expect(store.getState().slots.A.context.cards.map((card) => card.text)).toEqual(['One.']);
    expect(promptOf(store.getState().slots.A).text).toBe(typed);
  });

  it('normalizes to NFC and tidies whitespace as one undo step each (DESIGN.md section 4.1)', async () => {
    const { store, actions } = await setup();
    actions.setContextText('A', 'Cafe\u0301 au lait. ');
    actions.setQuestion('A', 'Un cafe\u0301 ');
    actions.normalizeToNfc('A');
    expect(promptOf(store.getState().slots.A).text).toBe('Café au lait. \n\nUn café ');
    actions.tidyWhitespace('A');
    expect(promptOf(store.getState().slots.A).text).toBe('Café au lait.\n\nUn café');
    actions.undo('A');
    expect(promptOf(store.getState().slots.A).text).toBe('Café au lait. \n\nUn café ');
    actions.undo('A');
    expect(promptOf(store.getState().slots.A).text).toBe('Cafe\u0301 au lait. \n\nUn cafe\u0301 ');
  });

  it('inserts a card with a blank line before it, and removes a card emptied by typing when it loses focus', async () => {
    const { store, actions } = await setup();
    actions.setContextText('A', 'One.');
    const id = actions.insertCard('A', 1, 'Two.');
    expect(serialize(store.getState().slots.A.context)).toBe('One.\n\nTwo.');
    actions.setCardText('A', id, '');
    actions.finishCardEdit('A', id);
    expect(serialize(store.getState().slots.A.context)).toBe('One.');
    expect(store.getState().slots.A.context.cards.map((card) => card.text)).toEqual(['One.']);
  });
});

describe('results arriving in any order (DESIGN.md sections 6 and 16)', () => {
  it('shows a result as current when nothing changed while it ran', async () => {
    const { store, actions, calls } = await setup();
    actions.setQuestion('A', 'The capital of France is');
    const running = actions.run('A');
    calls[0]?.answer();
    await running;
    expect(shownRun(store.getState(), 'A')?.runId).toBe('r_1');
    expect(isShownRunOutdated(store.getState(), 'A')).toBe(false);
    expect(calls[0]?.input).toMatchObject({ prompt: 'The capital of France is', segments: [{ kind: 'question', start: 0, end: 24 }] });
  });

  it('shows a result that arrives after an edit as outdated, and current again after undoing the edit', async () => {
    const { store, actions, calls } = await setup();
    actions.setQuestion('A', 'The capital of France is');
    const running = actions.run('A');
    actions.setQuestion('A', 'The capital of Italy is');
    calls[0]?.answer();
    await running;
    expect(shownRun(store.getState(), 'A')?.runId).toBe('r_1');
    expect(isShownRunOutdated(store.getState(), 'A')).toBe(true);
    actions.undo('A');
    expect(isShownRunOutdated(store.getState(), 'A')).toBe(false);
  });

  it("keeps an older request's result in history when it arrives after a newer one", async () => {
    const { store, actions, calls } = await setup();
    actions.setQuestion('A', 'First');
    const first = actions.run('A');
    actions.setQuestion('A', 'Second');
    const second = actions.run('A');
    calls[1]?.answer();
    await second;
    calls[0]?.answer();
    await first;
    const slot = store.getState().slots.A;
    expect(slot.runId).toBe('r_2');
    expect(slot.history).toEqual(['r_1']);
    expect(isShownRunOutdated(store.getState(), 'A')).toBe(false);
  });

  it('makes results outdated when the model changes, including mid-run', async () => {
    const { store, actions, calls } = await setup();
    actions.setQuestion('A', 'The capital of France is');
    const running = actions.run('A');
    actions.setModel('qwen3-base');
    calls[0]?.answer();
    await running;
    expect(shownRun(store.getState(), 'A')?.runId).toBe('r_1');
    expect(isShownRunOutdated(store.getState(), 'A')).toBe(true);
    actions.setModel('gpt2');
    expect(isShownRunOutdated(store.getState(), 'A')).toBe(false);
  });

  it('discards results for a B that was removed and re-created while they ran', async () => {
    const { store, actions, calls } = await setup();
    actions.createSlot('B');
    actions.setQuestion('B', 'Prompt B');
    const running = actions.run('B');
    actions.removeSlot('B');
    actions.createSlot('B');
    calls[0]?.answer();
    await running;
    expect(store.getState().slots.B?.runId).toBeNull();
    expect(store.getState().runs).toEqual({});
  });

  it("shows the latest request's error in its prompt, and nothing for a cancelled request", async () => {
    const { store, actions, calls } = await setup();
    actions.setQuestion('A', 'Too long');
    const failing = actions.run('A');
    calls[0]?.fail({ code: 'over-token-limit', message: '262 tokens; the limit is 255, including the start token', limit: { maxTokens: 255, used: 262 } });
    await failing;
    expect(store.getState().slots.A.error).toEqual({
      code: 'over-token-limit',
      message: '262 tokens; the limit is 255, including the start token',
      limit: { maxTokens: 255, used: 262 },
    });
    const cancelled = actions.run('A');
    calls[1]?.fail({ code: 'cancelled', message: 'cancelled before it started' });
    await cancelled;
    await settle();
    expect(store.getState().slots.A.error).toBeNull();
  });
});

describe('loading the model (DESIGN.md sections 10 and 13)', () => {
  it('loads the chosen model when the page starts, and the newly chosen one when the model changes', async () => {
    const { engine, loads } = controlledEngine();
    const store = createPageStore(engine, environment(true));
    await store.getState().start();
    await store.getState().selectModel('qwen3-base');
    expect(loads).toEqual(['gpt2', 'qwen3-base']);
    expect(store.getState().engine.loadedModel).toBe('qwen3-base');
  });

  it('does not load Qwen without WebGPU', async () => {
    const { engine, loads } = controlledEngine();
    const store = createPageStore(engine, environment(false));
    await store.getState().start();
    await store.getState().selectModel('qwen3-base');
    expect(loads).toEqual(['gpt2']);
    expect(store.getState().engine.webGpu).toBe(false);
  });

  it('refuses to run while the chosen model is not loaded', async () => {
    const { engine, calls } = controlledEngine();
    const store = createPageStore(engine, environment(false));
    await store.getState().start();
    await store.getState().selectModel('qwen3-base');
    store.getState().setQuestion('A', 'Hello');
    await store.getState().run('A');
    expect(calls).toHaveLength(0);
    expect(store.getState().slots.A.error).toMatchObject({ code: 'model-not-ready', message: 'Qwen3-0.6B-Base is not loaded yet' });
  });
});

describe('attention in the inspector (DESIGN.md sections 8, 9 and 16)', () => {
  /** A store showing run r_1 for prompt A: a start token and three question tokens. */
  async function shownRunSetup() {
    const context = await setup();
    context.actions.setQuestion('A', 'Where is it?');
    void context.actions.run('A');
    context.calls[0]?.answer({ tokens: tokensOf('special', 'question', 'question', 'question') });
    await settle();
    const requests = (kind: AttentionCall['kind']) => context.attentionCalls.filter((call) => call.kind === kind).map((call) => `${call.runId} ${call.detail}`.trim());
    const find = (kind: AttentionCall['kind'], detail: string) => {
      const call = context.attentionCalls.find((candidate) => candidate.kind === kind && candidate.detail === detail);
      if (call === undefined) throw new Error(`no ${kind} request for ${detail}`);
      return call;
    };
    return { ...context, requests, find };
  }

  it("fetches nothing until the attention tab opens, then the starting head's row at the last prompt token, its pattern, and the thumbnails", async () => {
    const { store, actions, attentionCalls, requests, find } = await shownRunSetup();
    expect(attentionCalls).toEqual([]);
    actions.showTab('attention');
    expect(attentionCalls.map((call) => call.kind)).toEqual(['row', 'matrix', 'thumbs']);
    expect(requests('row')).toEqual(['r_1 3 10.7']);
    expect(requests('matrix')).toEqual(['r_1 10.7']);
    expect(shownAttentionRow(store.getState(), 'A')).toEqual({ status: 'loading' });
    const row = { run: 'r_1', position: 3, selection: { layer: 10, head: 7 }, shares: [] };
    find('row', '3 10.7').answer(row);
    await settle();
    expect(shownAttentionRow(store.getState(), 'A')).toEqual({ status: 'ready', result: row });
  });

  it('reads the logit lens at the chosen focus or the last prompt token, for the run\'s candidates, but not for a preview (DESIGN.md section 14)', async () => {
    const { store, actions, calls, lensCalls } = await setup();
    actions.setQuestion('A', 'Where is it?');
    void actions.run('A');
    calls[0]?.answer({ tokens: tokensOf('special', 'question', 'question', 'question'), next: { position: 3, top: [{ id: 7, piece: ' Paris', p: 0.6 }], entropyBits: 1 } });
    await settle();
    expect(lensCalls).toEqual([]);
    actions.showTab('attention');
    expect(lensCalls.map((call) => [call.runId, call.position, call.tokenIds])).toEqual([['r_1', 3, [7]]]);
    actions.previewFocus('A', 1);
    actions.setFocus('A', 2);
    await settle();
    expect(lensCalls.map((call) => [call.runId, call.position])).toEqual([
      ['r_1', 3],
      ['r_1', 2],
    ]);
    const lens = { run: 'r_1', position: 2, rows: [], tokens: [], reused: false };
    lensCalls[1]?.answer(lens);
    await settle();
    expect(shownLens(store.getState(), 'A')).toEqual({ status: 'ready', result: lens });
  });

  it('reads the lens of the run with every switch on too, at the same token, while parts are switched off (DESIGN.md section 14)', async () => {
    const { actions, calls, lensCalls } = await setup();
    actions.setQuestion('A', 'The Eiffel Tower is in');
    void actions.run('A');
    calls[0]?.answer({ tokens: tokensOf('question', 'question') });
    await settle();
    actions.setSwitchedOff({ heads: [], layers: [11] });
    calls[1]?.answer({
      tokens: tokensOf('question', 'question'),
      next: { position: 1, top: [{ id: 7, piece: ' Paris', p: 0.6 }], entropyBits: 1 },
      everythingOn: { runId: 'r_on', next: { position: 1, top: [{ id: 9, piece: ' Lyon', p: 0.5 }], entropyBits: 2 } },
    });
    await settle();
    actions.showTab('attention');
    expect(lensCalls.map((call) => [call.runId, call.position, call.tokenIds])).toEqual([
      ['r_2', 1, [7]],
      ['r_on', 1, [7]],
    ]);
  });

  it('shows the latest selection when heads are selected quickly, and cancels the requests still waiting', async () => {
    const { store, actions, attentionCalls, requests, find } = await shownRunSetup();
    actions.showTab('attention');
    find('row', '3 10.7').waiting = false;
    actions.selectHeads({ layer: 0, head: 1 });
    actions.selectHeads({ layer: 0, head: 2 });
    actions.selectHeads({ layer: 0, head: 3 });
    await settle();
    expect(requests('row')).toEqual(['r_1 3 10.7', 'r_1 3 0.1', 'r_1 3 0.2', 'r_1 3 0.3']);
    expect(requests('matrix')).toEqual(['r_1 10.7', 'r_1 0.1', 'r_1 0.2', 'r_1 0.3']);
    expect(attentionCalls.filter((call) => call.cancelled).map((call) => `${call.kind} ${call.detail}`)).toEqual([
      'matrix 10.7',
      'row 3 0.1',
      'matrix 0.1',
      'row 3 0.2',
      'matrix 0.2',
    ]);

    const latest = { run: 'r_1', position: 3, selection: { layer: 0, head: 3 } };
    find('row', '3 0.3').answer(latest);
    find('row', '3 10.7').answer({ run: 'r_1', position: 3, selection: { layer: 10, head: 7 } });
    await settle();
    expect(shownAttentionRow(store.getState(), 'A')).toEqual({ status: 'ready', result: latest });
    expect(shownMatrix(store.getState(), 'A')).toEqual({ status: 'loading' });
    expect(Object.keys(store.getState().fetched.rows).sort()).toEqual(['r_1|3|0.3', 'r_1|3|10.7']);
  });

  it('uses a chosen focus in its run only; a new run goes back to its last prompt token, before generated tokens', async () => {
    const { store, actions, calls, requests } = await shownRunSetup();
    actions.showTab('attention');
    actions.setFocus('A', 1);
    expect(focusOf(store.getState(), 'A')).toEqual({ position: 1, chosen: true, previewing: false });
    expect(requests('row')).toEqual(['r_1 3 10.7', 'r_1 1 10.7']);
    actions.setFocus('A', 9);
    expect(focusOf(store.getState(), 'A')).toEqual({ position: 1, chosen: true, previewing: false });

    void actions.run('A');
    calls[1]?.answer({ tokens: tokensOf('special', 'question', 'question', 'generated', 'generated') });
    await settle();
    expect(shownRun(store.getState(), 'A')?.runId).toBe('r_2');
    expect(focusOf(store.getState(), 'A')).toEqual({ position: 2, chosen: false, previewing: false });
    expect(requests('row').at(-1)).toBe('r_2 2 10.7');
    expect(Object.keys(store.getState().fetched.rows).every((key) => key.startsWith('r_2|'))).toBe(true);
  });

  it('previews the head under the pointer, cancelling previews still waiting, and goes back to the selected head', async () => {
    const { store, actions, attentionCalls, requests } = await shownRunSetup();
    actions.showTab('attention');
    actions.previewHeads({ layer: 1, head: 1 });
    actions.previewHeads({ layer: 1, head: 2 });
    expect(shownSelection(store.getState())).toEqual({ layer: 1, head: 2 });
    expect(requests('row')).toEqual(['r_1 3 10.7', 'r_1 3 1.1', 'r_1 3 1.2']);
    expect(attentionCalls.filter((call) => call.cancelled).map((call) => `${call.kind} ${call.detail}`)).toEqual([
      'row 3 10.7',
      'matrix 10.7',
      'row 3 1.1',
      'matrix 1.1',
    ]);
    actions.previewHeads(null);
    expect(shownSelection(store.getState())).toEqual({ layer: 10, head: 7 });
    await settle();
    expect(requests('row')).toEqual(['r_1 3 10.7', 'r_1 3 1.1', 'r_1 3 1.2', 'r_1 3 10.7']);
    expect(store.getState().inspector.selection).toEqual({ layer: 10, head: 7 });
  });

  it('previews the token under the pointer as the focus, and keeps the chosen focus when the pointer leaves', async () => {
    const { store, actions, requests } = await shownRunSetup();
    actions.showTab('attention');
    actions.setFocus('A', 1);
    actions.previewFocus('A', 2);
    expect(focusOf(store.getState(), 'A')).toEqual({ position: 2, chosen: true, previewing: true });
    expect(requests('row')).toEqual(['r_1 3 10.7', 'r_1 1 10.7', 'r_1 2 10.7']);
    actions.previewFocus('A', null);
    expect(focusOf(store.getState(), 'A')).toEqual({ position: 1, chosen: true, previewing: false });
  });

  it('doesn’t call pointing at the focus token itself a preview, chosen or not', async () => {
    const { store, actions } = await shownRunSetup();
    actions.showTab('attention');
    actions.previewFocus('A', 3);
    expect(focusOf(store.getState(), 'A')).toEqual({ position: 3, chosen: false, previewing: false });
    actions.setFocus('A', 1);
    actions.previewFocus('A', 1);
    expect(focusOf(store.getState(), 'A')).toEqual({ position: 1, chosen: true, previewing: false });
  });

  it("keeps an attention error for its request and doesn't ask again for the same selection", async () => {
    const { store, actions, requests, find } = await shownRunSetup();
    actions.showTab('attention');
    find('row', '3 10.7').fail({ code: 'run-dropped', message: 'run r_1 was dropped from the run store' });
    await settle();
    expect(shownAttentionRow(store.getState(), 'A')).toEqual({ status: 'failed', code: 'run-dropped', message: 'run r_1 was dropped from the run store' });
    actions.showTab('next');
    actions.showTab('attention');
    expect(requests('row')).toEqual(['r_1 3 10.7']);
  });

  it("opens on the model's starting head, and any model change goes to the new model's starting head", async () => {
    const { store, actions } = await setup();
    expect(store.getState().inspector.selection).toEqual({ layer: 10, head: 7 });
    actions.selectHeads({ layer: 3, head: 3 });
    actions.setModel('qwen3-base');
    expect(store.getState().inspector.selection).toEqual({ layer: 11, head: 10 });
    actions.selectHeads({ layer: 3, head: 3 });
    actions.setModel('gpt2');
    expect(store.getState().inspector.selection).toEqual({ layer: 10, head: 7 });
  });
});

describe('generating tokens (DESIGN.md sections 6, 7 and 16)', () => {
  /** A token the engine picked, as generate returns it. */
  const picked = (continuationIds: number[], text: string, pendingBytes = '') => ({
    token: { id: continuationIds.at(-1), piece: text, isEndOfText: false },
    p: 0.5,
    continuationIds,
    decoded: { text, pendingBytes },
  });

  /** A store showing current run r_1 for prompt A: a start token and three question tokens. */
  async function currentRunSetup() {
    const context = await setup();
    context.actions.setQuestion('A', 'Where is it?');
    void context.actions.run('A');
    context.calls[0]?.answer({ tokens: tokensOf('special', 'question', 'question', 'question'), limit: { maxTokens: 256, used: 4 } });
    await settle();
    return context;
  }

  it('picks the next token from the current run, appends its ID and runs the longer sequence', async () => {
    const { store, actions, calls, generateCalls } = await currentRunSetup();
    expect(generateBlocker(store.getState(), 'A')).toBeNull();
    void actions.generate('A');
    expect(store.getState().slots.A.generating).toBe(true);
    expect(generateCalls[0]).toMatchObject({ runId: 'r_1', generation: { mode: 'greedy' }, slot: { slot: 'A', revision: 1 } });
    generateCalls[0]?.answer(picked([7], ' Paris'));
    await settle();
    expect(store.getState().slots.A).toMatchObject({ continuation: { ids: [7], sourceRunId: 'r_1' }, generating: false, revision: 2 });
    expect(decodedContinuation(store.getState(), 'A')).toMatchObject({ text: ' Paris', pendingBytes: '' });
    expect(calls[1]?.input.continuationIds).toEqual([7]);
  });

  it('drops a token picked while the prompt was edited, and runs nothing', async () => {
    const { store, actions, calls, generateCalls } = await currentRunSetup();
    void actions.generate('A');
    actions.setQuestion('A', 'Where is it now?');
    generateCalls[0]?.answer(picked([7], ' Paris'));
    await settle();
    expect(store.getState().slots.A.continuation).toBeNull();
    expect(calls).toHaveLength(1);
  });

  it('refuses a token from an outdated run, after end of text, and at the token limit', async () => {
    const { store, actions, calls, generateCalls } = await currentRunSetup();
    actions.setQuestion('A', 'Where is it now?');
    await actions.generate('A');
    expect(generateCalls).toHaveLength(0);
    expect(store.getState().slots.A.error?.message).toBe('Run the prompt first: it changed after the last run');

    void actions.run('A');
    calls[1]?.answer({ tokens: tokensOf('special', 'question'), limit: { maxTokens: 256, used: 2 } });
    await settle();
    void actions.appendToken('A', 50_256);
    calls[2]?.answer({ tokens: tokensOf('special', 'question', 'generated'), limit: { maxTokens: 256, used: 3 } });
    await settle();
    expect(generateBlocker(store.getState(), 'A')).toBe('The model ended the text; remove that token to go on');

    void actions.removeLastToken('A');
    calls[3]?.answer({ tokens: tokensOf('special', 'question'), limit: { maxTokens: 256, used: 256 } });
    await settle();
    expect(generateBlocker(store.getState(), 'A')).toBe('The sequence has 256 of 256 tokens, the limit');
  });

  it('appends a clicked candidate, removes the last token, clears them, and undo brings tokens back', async () => {
    const { store, actions, calls } = await currentRunSetup();
    void actions.appendToken('A', 9);
    expect(store.getState().slots.A.continuation).toEqual({ ids: [9], sourceRunId: 'r_1' });
    expect(calls[1]?.input.continuationIds).toEqual([9]);
    calls[1]?.answer({ tokens: tokensOf('special', 'question', 'generated'), limit: { maxTokens: 256, used: 3 } });
    await settle();
    void actions.appendToken('A', 10);
    void actions.removeLastToken('A');
    expect(store.getState().slots.A.continuation?.ids).toEqual([9]);
    void actions.clearContinuation('A');
    expect(store.getState().slots.A.continuation).toBeNull();
    actions.undo('A');
    expect(store.getState().slots.A.continuation?.ids).toEqual([9]);
    actions.undo('A');
    expect(store.getState().slots.A.continuation?.ids).toEqual([9, 10]);
  });

  it('moves the decoded text into the question and clears the tokens, but not while bytes are pending', async () => {
    const { store, actions, generateCalls } = await currentRunSetup();
    void actions.generate('A');
    generateCalls[0]?.answer(picked([7, 8], ' 1', 'E6 97'));
    await settle();
    actions.editContinuationAsText('A');
    expect(store.getState().slots.A.error?.message).toBe('The last character isn’t finished yet; remove the last token or generate one more.');
    expect(store.getState().slots.A.question).toBe('Where is it?');

    void actions.removeLastToken('A');
    void actions.generate('A');
    expect(generateCalls).toHaveLength(1);
    store.setState((state) => ({ slots: { ...state.slots, A: { ...state.slots.A, decoded: { ids: [7], text: ' Paris', pendingBytes: '' } } } }));
    actions.editContinuationAsText('A');
    expect(store.getState().slots.A).toMatchObject({ question: 'Where is it? Paris', continuation: null });
  });

  it('puts the decoded text right after the context when the question is empty, so the prompt is the text that ran', async () => {
    const { store, actions, calls, generateCalls } = await setup();
    actions.setContextText('A', 'The capital of France is');
    void actions.run('A');
    calls[0]?.answer({ tokens: tokensOf('special', 'spacing'), limit: { maxTokens: 256, used: 2 } });
    await settle();
    void actions.generate('A');
    generateCalls[0]?.answer(picked([7], ' Paris'));
    await settle();
    actions.editContinuationAsText('A');
    expect(store.getState().slots.A.question).toBe(' Paris');
    expect(promptOf(store.getState().slots.A).text).toBe('The capital of France is Paris');
  });

  it("marks end of text with the ID of the model that generated it, also after another model is chosen", async () => {
    const { store, actions, generateCalls } = await currentRunSetup();
    void actions.generate('A');
    generateCalls[0]?.answer(picked([MODELS.gpt2.endOfTextId], ''));
    await settle();
    expect(continuationEnded(store.getState(), 'A')).toBe(true);
    actions.setModel('qwen3-base');
    expect(continuationEnded(store.getState(), 'A')).toBe(true);
  });

  it('raises the seed by 1 after each sampled token', async () => {
    const { store, actions, generateCalls } = await currentRunSetup();
    actions.setGeneration({ mode: 'sample', temperature: 0.8, seed: 41 });
    void actions.generate('A');
    expect(generateCalls[0]?.generation).toEqual({ mode: 'sample', temperature: 0.8, seed: 41 });
    generateCalls[0]?.answer(picked([7], ' Paris'));
    await settle();
    expect(store.getState().generation).toEqual({ mode: 'sample', temperature: 0.8, seed: 42 });
  });

  it("refuses to run tokens that another model generated", async () => {
    const { store, actions, generateCalls } = await currentRunSetup();
    void actions.generate('A');
    generateCalls[0]?.answer(picked([7], ' Paris'));
    await settle();
    actions.setModel('qwen3-base');
    await actions.loadModel('qwen3-base');
    await actions.run('A');
    expect(store.getState().slots.A.error?.message).toBe('The generated tokens came from GPT-2 small; clear them to run Qwen3-0.6B-Base.');
  });
});

describe('prompt B and matching cards (DESIGN.md section 8)', () => {
  /** A store whose prompt A has three cards and a question. */
  async function threeCardSetup() {
    const context = await setup();
    context.actions.setContextText('A', 'First.\n\nSecond.\n\nThird.');
    context.actions.setQuestion('A', 'Which?');
    return context;
  }
  const labels = (state: ReturnType<Awaited<ReturnType<typeof setup>>['store']['getState']>, key: 'A' | 'B') => {
    const matches = correspondence(state.slots);
    return (state.slots[key]?.context.cards ?? []).map((card) => `${card.text} ${matches.get(card.id) ?? 'none'}`);
  };

  it("Try without this card makes B a copy of A without that card, keeping the other lineages, and runs both (DESIGN.md section 8)", async () => {
    const { store, actions, calls } = await threeCardSetup();
    const [first, second, third] = store.getState().slots.A.context.cards;
    actions.tryWithoutCard(second?.id ?? '');
    const state = store.getState();
    const b = state.slots.B;
    expect(b?.context.cards.map((card) => [card.text, card.lineageId])).toEqual([
      [first?.text, first?.lineageId],
      [third?.text, third?.lineageId],
    ]);
    expect(b?.context.cards.some((card) => card.id === first?.id || card.id === third?.id)).toBe(false);
    expect(promptOf(b ?? state.slots.A).text).toBe('First.\n\nThird.\n\nWhich?');
    expect(labels(state, 'A')).toEqual(['First. matched', 'Second. only-in-a', 'Third. matched']);
    expect(state.inspector.show).toBe('compare');
    expect(calls.map((call) => [call.input.slot.slot, call.input.prompt])).toEqual([
      ['A', 'First.\n\nSecond.\n\nThird.\n\nWhich?'],
      ['B', 'First.\n\nThird.\n\nWhich?'],
    ]);
  });

  it('Try without this card replaces an existing B with a new one, and runs only B when A is current', async () => {
    const { store, actions, calls } = await threeCardSetup();
    void actions.run('A');
    calls[0]?.answer({ tokens: tokensOf('special', 'question'), next: { position: 1, top: [], entropyBits: 0 } });
    await settle();
    actions.duplicateAsB();
    const before = store.getState().slots.B?.lifecycleId;
    const third = store.getState().slots.A.context.cards[2];
    actions.tryWithoutCard(third?.id ?? '');
    expect(store.getState().slots.B?.lifecycleId).not.toBe(before);
    expect(promptOf(store.getState().slots.B ?? store.getState().slots.A).text).toBe('First.\n\nSecond.\n\nWhich?');
    expect(calls.slice(1).map((call) => call.input.slot.slot)).toEqual(['B']);
  });

  it("duplicates A as B: the prompt but not A's generated tokens, new card IDs, the same lineages", async () => {
    const { store, actions } = await threeCardSetup();
    store.setState((state) => ({ slots: { ...state.slots, A: { ...state.slots.A, continuation: { ids: [7], sourceRunId: 'r_1' } } } }));
    actions.duplicateAsB();
    const { A, B } = store.getState().slots;
    if (B === undefined) throw new Error('B was not created');
    expect(promptOf(B).text).toBe(promptOf(A).text);
    expect(B.continuation).toBeNull();
    expect(B.context.cards.map((card) => card.lineageId)).toEqual(A.context.cards.map((card) => card.lineageId));
    expect(B.context.cards.some((card) => A.context.cards.some((other) => other.id === card.id))).toBe(false);
    expect([B.lifecycleId === A.lifecycleId, B.revision, B.undo]).toEqual([false, 0, []]);
    expect(labels(store.getState(), 'B')).toEqual(['First. matched', 'Second. matched', 'Third. matched']);
  });

  it('labels cards matched after moving, edited, only in A or B, and ambiguous when a lineage repeats in one prompt', async () => {
    const { store, actions } = await threeCardSetup();
    actions.duplicateAsB();
    actions.moveCard('B', 2, 0);
    expect(labels(store.getState(), 'B')).toEqual(['Third. matched', 'First. matched', 'Second. matched']);
    const third = store.getState().slots.B?.context.cards[0]?.id ?? '';
    actions.setCardText('B', third, 'Third, edited.');
    expect(labels(store.getState(), 'A')).toEqual(['First. matched', 'Second. matched', 'Third. edited']);
    actions.deleteCard('B', third);
    expect(labels(store.getState(), 'A')).toEqual(['First. matched', 'Second. matched', 'Third. only-in-a']);
    actions.insertCard('B', 0, 'New in B.');
    expect(labels(store.getState(), 'B')).toEqual(['New in B. only-in-b', 'First. matched', 'Second. matched']);
    actions.copyCardToB(store.getState().slots.A.context.cards[1]?.id ?? '');
    expect(labels(store.getState(), 'A')).toEqual(['First. matched', 'Second. ambiguous', 'Third. only-in-a']);
    expect(labels(store.getState(), 'B')).toEqual(['New in B. only-in-b', 'First. matched', 'Second. ambiguous', 'Second. ambiguous']);
  });

  it('shows B in the inspector, and A again once B is removed', async () => {
    const { store, actions } = await threeCardSetup();
    actions.showSlot('B');
    expect(store.getState().inspector.show).toBe('A');
    actions.duplicateAsB();
    actions.showSlot('B');
    expect(store.getState().inspector.show).toBe('B');
    actions.removeSlot('B');
    expect(store.getState().inspector.show).toBe('A');
  });

  it('runs both prompts', async () => {
    const { actions, calls } = await threeCardSetup();
    actions.duplicateAsB();
    void actions.runBoth();
    expect(calls.map((call) => call.input.slot.slot)).toEqual(['A', 'B']);
  });
});

describe('A vs B in the inspector (DESIGN.md section 8)', () => {
  /** A store showing current runs for A (r_1) and B (r_2), each with its own top list. */
  async function bothRunsSetup() {
    const context = await setup();
    context.actions.setQuestion('A', 'Where?');
    context.actions.duplicateAsB();
    void context.actions.runBoth();
    const next = (ids: number[]) => ({ position: 2, top: ids.map((id) => ({ id, piece: `t${id}`, p: 0.1 })), entropyBits: 1 });
    context.calls[0]?.answer({ tokens: tokensOf('special', 'question', 'question'), next: next([5, 2, 9]) });
    context.calls[1]?.answer({ tokens: tokensOf('special', 'question', 'question'), next: next([2, 7]) });
    await settle();
    return context;
  }

  it('needs B', async () => {
    const { store, actions } = await setup();
    actions.showSlot('compare');
    expect(store.getState().inspector.show).toBe('A');
  });

  it("fetches both runs' exact probabilities for the union of their top lists, and both runs' attention", async () => {
    const { store, actions, probabilityCalls, attentionCalls } = await bothRunsSetup();
    actions.showSlot('compare');
    expect(store.getState().inspector.show).toBe('compare');
    expect(probabilityCalls.map((call) => [call.runId, call.tokenIds])).toEqual([
      ['r_1', [5, 2, 9, 7]],
      ['r_2', [5, 2, 9, 7]],
    ]);
    actions.showTab('attention');
    expect(attentionCalls.filter((call) => call.kind === 'row').map((call) => call.runId)).toEqual(['r_1', 'r_2']);
  });

  it('fetches the union probabilities while A alone is inspected, since the result sentence and chance bars show them', async () => {
    const { store, probabilityCalls } = await bothRunsSetup();
    expect(store.getState().inspector.show).toBe('A');
    expect(probabilityCalls.map((call) => call.runId)).toEqual(['r_1', 'r_2']);
  });

  it('keeps the followed candidate when switching A, B and A vs B, and drops it when the model changes', async () => {
    const { store, actions } = await bothRunsSetup();
    actions.followToken(7);
    for (const show of ['compare', 'B', 'A'] as const) {
      actions.showSlot(show);
      expect(store.getState().followedTokenId).toBe(7);
    }
    actions.setModel('qwen3-base');
    expect(store.getState().followedTokenId).toBeNull();
  });

  it('keeps the results tab and the head when switching A, B and A vs B (DESIGN.md section 3, rule 2)', async () => {
    const { store, actions } = await bothRunsSetup();
    expect(store.getState().inspector.tab).toBe('tokens');
    actions.showTab('next');
    actions.selectHeads({ layer: 3, head: 4 });
    for (const show of ['compare', 'B', 'A'] as const) {
      actions.showSlot(show);
      expect(store.getState().inspector).toMatchObject({ tab: 'next', selection: { layer: 3, head: 4 } });
    }
  });

  it('goes back to A when B is removed, and drops late answers for B', async () => {
    const { store, actions, probabilityCalls } = await bothRunsSetup();
    actions.showSlot('compare');
    actions.removeSlot('B');
    expect(store.getState().inspector.show).toBe('A');
    probabilityCalls[1]?.answer({ run: 'r_2', position: 2, items: [] });
    await settle();
    expect(Object.keys(store.getState().fetched.probabilities).some((key) => key.startsWith('r_2|'))).toBe(false);
  });
});

describe('examples and their recordings (DESIGN.md sections 12 and 13)', () => {
  /** The SHA-256 of each prompt of the Fake news example, as its recordings carry them. */
  const fakeNewsHashes = { A: '', B: '' };
  beforeAll(async () => {
    const example = exampleById('fake-news');
    for (const key of ['A', 'B'] as const) {
      const question = key === 'A' ? example.a.question : example.b.question;
      fakeNewsHashes[key] = await promptSha256(promptOf({ context: exampleContext(example, key), questionJoiner: DEFAULT_JOINER, question, continuation: null }).text);
    }
  });

  /** A small recording of an example: three tokens, every head attending 50%, 25% and 25%, and " Rome" on top. */
  function fakeRecording(model: ModelKey, example: ExampleId, hashes: { readonly A: string; readonly B: string } = fakeNewsHashes): Recording {
    const { layers, heads, startingHead } = MODELS[model];
    const run = (key: 'A' | 'B') => ({
      result: {
        runId: 'r_99',
        identity: { model, fileSha256: MODELS[model].fileSha256, startTokenIds: MODELS[model].startTokenIds, promptSha256: hashes[key], continuationIds: [] },
        tokens: tokensOf('special', 'question', 'question'),
        next: { position: 2, top: [{ id: 7, piece: ' Rome', p: 0.58 }], entropyBits: 2 },
        limit: { maxTokens: 256, used: 3 },
        continuation: { text: '', pendingBytes: '' },
      },
      segments: [],
      position: 2,
      rows: Array.from({ length: layers }, () => Array.from({ length: heads }, () => [0.5, 0.25, 0.25])),
      matrix: { ...startingHead, values: [1, 0, 0, 0.5, 0.5, 0, 0.5, 0.25, 0.25] },
      thumbs: { layers, heads, size: 1, data: btoa('A'.repeat(layers * heads)) },
    });
    const probabilities = { run: 'r_99', position: 2, items: [{ id: 7, piece: ' Rome', p: 0.58, logp: Math.log(0.58), rank: 1 }] };
    const lens = {
      run: 'r_99',
      position: 2,
      rows: Array.from({ length: layers + 1 }, () => ({ top: [{ id: 7, piece: ' Rome', p: 0.58 }] })),
      tokens: [{ id: 7, piece: ' Rome', p: Array.from({ length: layers + 1 }, () => 0.58) }],
      reused: false,
    };
    return {
      example,
      model,
      fileSha256: MODELS[model].fileSha256,
      recordedOn: '2026-12-04',
      runs: { A: run('A'), B: run('B') },
      union: { ids: [7], A: probabilities, B: probabilities },
      lens: { A: lens, B: lens },
    } as unknown as Recording;
  }

  /** A store whose model loads only when the test says so, opening on an example. */
  function slowLoadingSetup(
    options: { readonly webGpu?: boolean; readonly model?: ModelKey; readonly recordings?: readonly Recording[]; readonly cached?: (model: ModelKey) => boolean } = {},
  ) {
    const context = controlledEngine();
    let finishLoad = () => undefined as void;
    context.engine.load = (model) => {
      context.loads.push(model);
      return new Promise<LoadReport>((resolve) => {
        finishLoad = () => resolve({} as LoadReport);
      });
    };
    const recordings = options.recordings ?? [fakeRecording('gpt2', 'fake-news'), fakeRecording('qwen3-base', 'fake-news')];
    const store = createPageStore(context.engine, environment(options.webGpu ?? true, recordings, options.cached), options.model ?? 'gpt2', { openingExample: 'fake-news' });
    return { ...context, store, actions: store.getState(), finishLoad: () => finishLoad() };
  }

  /** Waits until prompt B shows a recording: checking the prompts' SHA-256 takes a moment. */
  const recordingShown = (store: PageStore) => vi.waitFor(() => expect(shownRun(store.getState(), 'B')?.recorded).toBeDefined());

  it('opens on an example, shows its recording while the model loads, then runs both live once the model is ready', async () => {
    const { store, actions, calls, finishLoad } = slowLoadingSetup();
    void actions.start();
    await recordingShown(store);
    const state = store.getState();
    expect(promptOf(state.slots.B ?? state.slots.A).text).toBe("Breaking news: to save money, next year Radiant will host its language model on old office MacBooks.\n\nNext year, Radiant's language model will run on hardware made by");
    expect(state.inspector.show).toBe('compare');
    expect([shownRun(state, 'A')?.recorded, shownRun(state, 'B')?.recorded]).toEqual([{ on: '2026-12-04' }, { on: '2026-12-04' }]);
    expect(isShownRunOutdated(state, 'A')).toBe(false);
    expect(generateBlocker(state, 'A')).toBe('This is a recording; run the prompt live to generate');
    expect(calls).toHaveLength(0);

    finishLoad();
    await settle();
    expect(calls.map((call) => call.input.slot.slot)).toEqual(['A', 'B']);
  });

  it('never shows a recording made from other text than the prompt on screen', async () => {
    const otherText = { A: fakeNewsHashes.A, B: '0'.repeat(64) };
    const { store, actions } = slowLoadingSetup({ recordings: [fakeRecording('gpt2', 'fake-news', otherText)] });
    void actions.start();
    await new Promise((resolve) => setTimeout(resolve, 50));
    expect([shownRun(store.getState(), 'A'), shownRun(store.getState(), 'B')]).toEqual([null, null]);
  });

  it("serves a recording's attention at the last prompt token, and says what needs a live run", async () => {
    const { store, actions } = slowLoadingSetup();
    void actions.start();
    await recordingShown(store);
    actions.showTab('attention');
    await settle();
    expect(shownAttentionRow(store.getState(), 'A')).toMatchObject({ status: 'ready', result: { position: 2, row: Float32Array.from([0.5, 0.25, 0.25]) } });
    actions.setFocus('A', 1);
    await settle();
    expect(shownAttentionRow(store.getState(), 'A')).toMatchObject({ status: 'failed', code: 'recorded-only' });
  });

  it("serves a recording's logit lens at the last prompt token only (DESIGN.md sections 13 and 14)", async () => {
    const { store, actions } = slowLoadingSetup();
    void actions.start();
    await recordingShown(store);
    actions.showTab('attention');
    await settle();
    expect(shownLens(store.getState(), 'B')).toMatchObject({ status: 'ready', result: { position: 2, tokens: [{ id: 7, piece: ' Rome' }] } });
    actions.setFocus('B', 1);
    await settle();
    expect(shownLens(store.getState(), 'B')).toMatchObject({ status: 'failed', code: 'recorded-only' });
  });

  it('makes the recording outdated after an edit, and then does not run the example by itself', async () => {
    const { store, actions, calls, finishLoad } = slowLoadingSetup();
    void actions.start();
    await recordingShown(store);
    actions.setQuestion('B', 'The Eiffel Tower stands in');
    expect(isShownRunOutdated(store.getState(), 'B')).toBe(true);
    finishLoad();
    await settle();
    expect(calls).toHaveLength(0);
  });

  it("shows a model's recording read-only when this browser can't run that model", async () => {
    const { store, actions, loads } = slowLoadingSetup({ webGpu: false, model: 'qwen3-base' });
    await actions.start();
    await recordingShown(store);
    expect(loads).toEqual([]);
    expect(shownRun(store.getState(), 'A')?.recorded).toEqual({ on: '2026-12-04' });
    expect(isReadOnly(store.getState(), 'A')).toBe(true);

    const before = { A: promptOf(store.getState().slots.A).text, B: promptOf(store.getState().slots.B ?? store.getState().slots.A).text };
    const cardId = store.getState().slots.B?.context.cards[0]?.id ?? '';
    actions.setCardText('B', cardId, 'Pasted one.\n\nPasted two.');
    actions.finishCardEdit('B', cardId);
    actions.setQuestion('A', '');
    actions.undo('A');
    actions.tidyWhitespace('A');
    expect({ A: promptOf(store.getState().slots.A).text, B: promptOf(store.getState().slots.B ?? store.getState().slots.A).text }).toEqual(before);
  });

  it('runs a loaded example live when the model is ready, and shows the new model’s recording after a model change', async () => {
    const { store, actions, calls, finishLoad } = slowLoadingSetup();
    void actions.start();
    await settle();
    finishLoad();
    await settle();
    actions.setQuestion('A', 'The Eiffel Tower stands in');
    void actions.loadExample('fake-news');
    expect(calls.slice(2).map((call) => call.input.prompt)).toEqual([
      "Radiant is planning to host their own language model on Nvidia's DGX Spark.\n\nNext year, Radiant's language model will run on hardware made by",
      "Breaking news: to save money, next year Radiant will host its language model on old office MacBooks.\n\nNext year, Radiant's language model will run on hardware made by",
    ]);
    void actions.selectModel('qwen3-base');
    await vi.waitFor(() => expect(shownRun(store.getState(), 'A')?.runId).toBe('recorded:qwen3-base:fake-news:A'));
  });

  it("shows each prompt's caption while the example is unedited, and drops both captions and the pressed pill after an edit", async () => {
    const { store, actions } = slowLoadingSetup();
    void actions.start();
    await recordingShown(store);
    expect([exampleCaption(store.getState(), 'A'), exampleCaption(store.getState(), 'B'), heldExample(store.getState())]).toEqual([
      'the real plan',
      'with the fake news',
      'fake-news',
    ]);
    actions.setQuestion('A', 'The Eiffel Tower is in the town of');
    expect([exampleCaption(store.getState(), 'A'), exampleCaption(store.getState(), 'B'), heldExample(store.getState())]).toEqual([null, null, null]);
  });

  it("shows the recording and waits for the visitor's click when the model isn't in this browser, then runs both live (DESIGN.md section 16, scenario 5)", async () => {
    const { store, actions, calls, loads, finishLoad } = slowLoadingSetup({ cached: () => false });
    await actions.start();
    await recordingShown(store);
    expect(loads).toEqual([]);
    expect(store.getState().engine.waitingForClick).toBe('gpt2');

    void actions.loadModel('gpt2');
    expect(loads).toEqual(['gpt2']);
    expect(store.getState().engine).toMatchObject({ waitingForClick: null, loadingModel: 'gpt2' });
    finishLoad();
    await settle();
    expect(calls.map((call) => call.input.slot.slot)).toEqual(['A', 'B']);
  });
});

describe('loading models (DESIGN.md section 13)', () => {
  it('applies only the latest load, so an earlier load that finishes late never marks the wrong model as loaded', async () => {
    const context = controlledEngine();
    const loads: Array<{ readonly model: ModelKey; readonly finish: () => void }> = [];
    context.engine.load = (model) => new Promise<LoadReport>((resolve) => loads.push({ model, finish: () => resolve({} as LoadReport) }));
    const store = createPageStore(context.engine, environment(true), 'gpt2');
    const actions = store.getState();
    void actions.start();
    await settle();
    void actions.selectModel('qwen3-base');
    await settle();
    void actions.selectModel('gpt2');
    await settle();
    expect(loads.map((load) => load.model)).toEqual(['gpt2', 'qwen3-base', 'gpt2']);

    loads[0]?.finish();
    loads[1]?.finish();
    await settle();
    expect(store.getState().engine).toMatchObject({ loadedModel: null, loadingModel: 'gpt2' });

    void actions.selectModel('qwen3-base');
    await settle();
    expect(loads.map((load) => load.model)).toEqual(['gpt2', 'qwen3-base', 'gpt2', 'qwen3-base']);
    loads[2]?.finish();
    loads[3]?.finish();
    await settle();
    expect(store.getState()).toMatchObject({ model: 'qwen3-base', engine: { loadedModel: 'qwen3-base', loadingModel: null, loadError: null } });
  });

  it('loads a model that is already in this browser by itself, and waits for the click to download one that is not (DESIGN.md section 10)', async () => {
    const { engine, loads } = controlledEngine();
    const store = createPageStore(engine, environment(true, [], (model) => model === 'qwen3-base'), 'gpt2');
    const actions = store.getState();
    await actions.start();
    expect(loads).toEqual([]);
    expect(store.getState().engine.waitingForClick).toBe('gpt2');

    await actions.selectModel('qwen3-base');
    expect(loads).toEqual(['qwen3-base']);
    expect(store.getState().engine).toMatchObject({ loadedModel: 'qwen3-base', waitingForClick: null });

    await actions.selectModel('gpt2');
    expect(loads).toEqual(['qwen3-base']);
    expect(store.getState().engine).toMatchObject({ loadedModel: 'qwen3-base', waitingForClick: 'gpt2' });
    await actions.loadModel('gpt2');
    expect(store.getState().engine).toMatchObject({ loadedModel: 'gpt2', waitingForClick: null });
  });

  it('loads only the model chosen last when the choice changes while the cache is being checked', async () => {
    const { engine, loads } = controlledEngine();
    let answerGpt2 = (_cached: boolean) => undefined as void;
    const cached = (model: ModelKey) => (model === 'gpt2' ? new Promise<boolean>((resolve) => (answerGpt2 = resolve)) : true);
    const store = createPageStore(engine, environment(true, [], cached), 'gpt2');
    const actions = store.getState();
    void actions.start();
    await settle();
    await actions.selectModel('qwen3-base');
    answerGpt2(true);
    await settle();
    expect(loads).toEqual(['qwen3-base']);
    expect(store.getState().engine).toMatchObject({ loadedModel: 'qwen3-base', waitingForClick: null });
  });

  it('loads a model the visitor asked for by itself again after a lost GPU, even when the cache says it has no copy', async () => {
    const { engine, loads, deviceLostListeners } = controlledEngine();
    const store = createPageStore(engine, environment(true, [], () => false), 'gpt2');
    await store.getState().start();
    expect(loads).toEqual([]);
    await store.getState().loadModel('gpt2');
    for (const listener of deviceLostListeners) listener();
    await settle();
    expect(loads).toEqual(['gpt2', 'gpt2']);
    expect(store.getState().engine).toMatchObject({ loadedModel: 'gpt2', waitingForClick: null });
  });
});

describe('switching parts of the model off (DESIGN.md sections 6, 8 and 14)', () => {
  it('runs both prompts again with the parts off, then again when everything is back on', async () => {
    const { store, actions, calls } = await setup();
    actions.setQuestion('A', 'The Eiffel Tower is in');
    actions.duplicateAsB();
    void actions.runBoth();
    calls[0]?.answer();
    calls[1]?.answer();
    await settle();
    expect(isShownRunOutdated(store.getState(), 'A')).toBe(false);

    actions.setSwitchedOff({ heads: [{ layer: 10, head: 7 }, { layer: 2, head: 1 }, { layer: 11, head: 3 }], layers: [11] });
    const switchedOff = { heads: [{ layer: 2, head: 1 }, { layer: 10, head: 7 }], layers: [11] };
    expect(store.getState().switchedOff).toEqual(switchedOff);
    expect(isShownRunOutdated(store.getState(), 'A')).toBe(true);
    expect(isShownRunOutdated(store.getState(), 'B')).toBe(true);
    expect(calls.slice(2).map((call) => [call.input.slot.slot, call.input.switchedOff])).toEqual([
      ['A', switchedOff],
      ['B', switchedOff],
    ]);
    calls[2]?.answer();
    calls[3]?.answer();
    await settle();
    expect(isShownRunOutdated(store.getState(), 'A')).toBe(false);
    expect(shownRun(store.getState(), 'B')?.identity.switchedOff).toEqual(switchedOff);

    actions.setSwitchedOff(switchedOff);
    expect(calls).toHaveLength(4);
    actions.setSwitchedOff(EVERYTHING_ON);
    expect(isShownRunOutdated(store.getState(), 'A')).toBe(true);
    expect(calls.slice(4).map((call) => [call.input.slot.slot, call.input.switchedOff])).toEqual([
      ['A', EVERYTHING_ON],
      ['B', EVERYTHING_ON],
    ]);
  });

  it("changes nothing while the chosen model doesn't run live, and refuses parts the model doesn't have", async () => {
    const { engine, calls } = controlledEngine();
    const store = createPageStore(engine, environment(true, [], () => false));
    await store.getState().start();
    expect(canSwitch(store.getState())).toBe(false);
    store.getState().setSwitchedOff({ heads: [{ layer: 0, head: 0 }], layers: [] });
    expect(store.getState().switchedOff).toEqual(EVERYTHING_ON);
    expect(calls).toHaveLength(0);

    const { actions } = await setup();
    expect(() => actions.setSwitchedOff({ heads: [], layers: [12] })).toThrow('a layer that is off must be from 0 to 11');
  });

  it("reads the listed candidates' chances with every switch on, and the former top guess's chance now", async () => {
    const { actions, calls, probabilityCalls } = await setup();
    actions.setQuestion('A', 'The Eiffel Tower is in');
    void actions.run('A');
    calls[0]?.answer();
    await settle();
    actions.setSwitchedOff({ heads: [], layers: [11] });
    calls[1]?.answer({
      next: { position: 0, top: [{ id: 7, piece: ' Paris', p: 0.6 }, { id: 8, piece: ' Rome', p: 0.3 }], entropyBits: 1 },
      everythingOn: { runId: 'r_on', next: { position: 0, top: [{ id: 9, piece: ' Lyon', p: 0.5 }], entropyBits: 2 } },
    });
    await settle();
    expect(probabilityCalls.map((call) => [call.runId, call.tokenIds])).toEqual([
      ['r_on', [7, 8]],
      ['r_2', [9]],
    ]);
  });

  it('turns every part back on when the model changes, since the same numbers name unrelated heads', async () => {
    const { store, actions } = await setup();
    actions.setSwitchedOff({ heads: [{ layer: 10, head: 7 }], layers: [] });
    await actions.selectModel('qwen3-base');
    expect(store.getState().switchedOff).toEqual(EVERYTHING_ON);
  });
});

describe('the bits switch (DESIGN.md section 14)', () => {
  /** A store with GPT-2 loaded and both prompts run; its engine fails to load the models listed. */
  async function bothRun(failing: readonly ModelKey[] = []) {
    const parts = controlledEngine();
    const engine: PageEngine = {
      ...parts.engine,
      load: async (model) => {
        if (failing.includes(model)) throw { code: 'download-failed', message: 'the download stopped' };
        return parts.engine.load(model);
      },
    };
    const store = createPageStore(engine, environment(true));
    await store.getState().start();
    const actions = store.getState();
    actions.setQuestion('A', 'Where?');
    actions.duplicateAsB();
    void actions.runBoth();
    parts.calls[0]?.answer({ next: { position: 0, top: [{ id: 7, piece: ' Apple', p: 0.2 }, { id: 8, piece: ' Nvidia', p: 0.1 }], entropyBits: 1 } });
    parts.calls[1]?.answer({ next: { position: 0, top: [{ id: 7, piece: ' Apple', p: 0.3 }], entropyBits: 1 } });
    await settle();
    return { store, actions, ...parts };
  }

  it('loads another bit width in place of the loaded one and runs both prompts again, keeping the switches, the head and the followed word', async () => {
    const { store, actions, calls, loads } = await bothRun();
    const switchedOff = { heads: [{ layer: 10, head: 7 }], layers: [] };
    actions.setSwitchedOff(switchedOff);
    calls[2]?.answer();
    calls[3]?.answer();
    await settle();
    actions.selectHeads({ layer: 3, head: 2 });
    actions.followToken(7);

    await actions.selectVersion('gpt2-4bit');
    const state = store.getState();
    expect([state.model, loads.at(-1)]).toEqual(['gpt2-4bit', 'gpt2-4bit']);
    expect(state.switchedOff).toEqual(switchedOff);
    expect(state.inspector.selection).toEqual({ layer: 3, head: 2 });
    expect(state.followedTokenId).toBe(7);
    expect(isShownRunOutdated(state, 'A')).toBe(true);
    expect(calls.slice(4).map((call) => [call.input.slot.slot, call.input.model, call.input.switchedOff])).toEqual([
      ['A', 'gpt2-4bit', switchedOff],
      ['B', 'gpt2-4bit', switchedOff],
    ]);
  });

  it('keeps the lens chart on the followed word after it leaves the lists, and reads its chances', async () => {
    const { store, actions, calls } = await bothRun();
    actions.followToken(7);
    await actions.selectVersion('gpt2-4bit');
    calls[2]?.answer({ next: { position: 0, top: [{ id: 9, piece: ' the', p: 0.3 }], entropyBits: 1 } });
    calls[3]?.answer({ next: { position: 0, top: [{ id: 9, piece: ' the', p: 0.5 }], entropyBits: 1 } });
    await settle();
    const state = store.getState();
    expect(lensWord(state, 'A')).toEqual({ id: 7, piece: ' Apple' });
    expect(lensRead(state, 'A')?.ids).toEqual([9, 7]);
  });

  it('runs tokens generated in another bit width of the same model, since their IDs name the same tokens', async () => {
    const { store, actions, calls, generateCalls } = await bothRun();
    void actions.generate('A');
    generateCalls[0]?.answer({ token: { id: 8, piece: ' Nvidia', isEndOfText: false }, p: 0.1, continuationIds: [8], decoded: { text: ' Nvidia', pendingBytes: '' } });
    await settle();
    calls[2]?.answer();
    await settle();
    await actions.selectVersion('gpt2-8bit');
    expect(store.getState().slots.A.error).toBeNull();
    expect(calls[3]?.input).toMatchObject({ slot: { slot: 'A' }, model: 'gpt2-8bit', continuationIds: [8] });
  });

  it("is dimmed while the page waits for the click to download the model, and loads only the chosen model's versions", async () => {
    const waiting = controlledEngine();
    const store = createPageStore(waiting.engine, environment(true, [], () => false));
    await store.getState().start();
    expect(canSwitchBits(store.getState())).toBe(false);
    await store.getState().selectVersion('gpt2-4bit');
    expect([store.getState().model, waiting.loads]).toEqual(['gpt2', []]);

    const live = await bothRun();
    expect(canSwitchBits(live.store.getState())).toBe(true);
    await live.actions.selectVersion('qwen3-base-4bit');
    expect([live.store.getState().model, live.loads]).toEqual(['gpt2', ['gpt2']]);
  });

  it('still works after a version failed to load, so the visitor can go back to the loaded one', async () => {
    const { store, actions, loads } = await bothRun(['gpt2-4bit']);
    await actions.selectVersion('gpt2-4bit');
    expect(store.getState().engine.loadError).toMatchObject({ model: 'gpt2-4bit', code: 'download-failed' });
    expect(canSwitchBits(store.getState())).toBe(true);
    await actions.selectVersion('gpt2');
    expect([store.getState().model, store.getState().engine.loadedModel, loads]).toEqual(['gpt2', 'gpt2', ['gpt2', 'gpt2']]);
  });

  it('turns every part back on when the model menu chooses another model, as from the original', async () => {
    const { store, actions } = await bothRun();
    actions.setSwitchedOff({ heads: [{ layer: 10, head: 7 }], layers: [] });
    await actions.selectVersion('gpt2-8bit');
    await actions.selectModel('qwen3-base');
    expect([store.getState().model, store.getState().switchedOff]).toEqual(['qwen3-base', EVERYTHING_ON]);
  });
});

describe('runs while typing and a lost GPU (DESIGN.md sections 6 and 13)', () => {
  /** A store with GPT-2 loaded; with a delay, edits run the prompt once typing has stopped that long. */
  async function loadedStore(autoRunMilliseconds: number | null) {
    const parts = controlledEngine();
    const store = createPageStore(parts.engine, environment(true), 'gpt2', { autoRunMilliseconds });
    await store.getState().start();
    return { ...parts, store, actions: store.getState() };
  }

  it('runs an edited prompt once typing has stopped for the delay, and never when the delay is off', async () => {
    const typing = await loadedStore(AUTO_RUN_MILLISECONDS);
    const manual = await loadedStore(null);
    vi.useFakeTimers();
    try {
      for (const { actions } of [typing, manual]) actions.setQuestion('A', 'The Eiffel');
      vi.advanceTimersByTime(AUTO_RUN_MILLISECONDS - 1);
      for (const { actions } of [typing, manual]) actions.setQuestion('A', 'The Eiffel Tower is in');
      vi.advanceTimersByTime(AUTO_RUN_MILLISECONDS - 1);
      expect(typing.calls).toHaveLength(0);
      vi.advanceTimersByTime(1);
      expect(typing.calls.map((call) => call.input.prompt)).toEqual(['The Eiffel Tower is in']);
      vi.advanceTimersByTime(10 * AUTO_RUN_MILLISECONDS);
      expect(manual.calls).toHaveLength(0);
    } finally {
      vi.useRealTimers();
    }
  });

  it('runs a B that was removed and duplicated again while its first run was still computing', async () => {
    const { actions, calls } = await loadedStore(AUTO_RUN_MILLISECONDS);
    vi.useFakeTimers();
    try {
      actions.setQuestion('A', 'The Eiffel Tower is in the city of');
      vi.advanceTimersByTime(AUTO_RUN_MILLISECONDS);
      calls[0]?.answer();
      await vi.advanceTimersByTimeAsync(0);
      actions.duplicateAsB();
      vi.advanceTimersByTime(AUTO_RUN_MILLISECONDS);
      expect(calls.map((call) => `${call.input.slot.slot}@${call.input.slot.revision}`)).toEqual(['A@1', 'B@0']);
      actions.removeSlot('B');
      actions.duplicateAsB();
      vi.advanceTimersByTime(AUTO_RUN_MILLISECONDS);
      expect(calls.map((call) => `${call.input.slot.slot}@${call.input.slot.revision}`)).toEqual(['A@1', 'B@0', 'B@0']);
      expect(calls[2]?.input.slot.lifecycle).not.toBe(calls[1]?.input.slot.lifecycle);
    } finally {
      vi.useRealTimers();
    }
  });

  it('sends one analyze when Run comes right after typing, not a second one when the typing delay ends', async () => {
    const { actions, calls } = await loadedStore(AUTO_RUN_MILLISECONDS);
    vi.useFakeTimers();
    try {
      actions.setQuestion('A', 'The Eiffel Tower is in');
      vi.advanceTimersByTime(100);
      void actions.run('A');
      vi.advanceTimersByTime(10 * AUTO_RUN_MILLISECONDS);
      expect(calls.map((call) => call.input.prompt)).toEqual(['The Eiffel Tower is in']);
    } finally {
      vi.useRealTimers();
    }
  });

  it('ends the preview of a token or head once it is clicked, so it reads as kept', async () => {
    const { store, actions, calls } = await loadedStore(null);
    actions.setQuestion('A', 'Hello there');
    void actions.run('A');
    calls[0]?.answer({ tokens: tokensOf('special', 'question', 'question'), next: { position: 2, top: [], entropyBits: 0 } });
    await settle();
    actions.previewFocus('A', 1);
    expect(focusOf(store.getState(), 'A')).toEqual({ position: 1, chosen: false, previewing: true });
    actions.setFocus('A', 1);
    expect(focusOf(store.getState(), 'A')).toEqual({ position: 1, chosen: true, previewing: false });
    actions.previewHeads({ layer: 3, head: 4 });
    actions.selectHeads({ layer: 3, head: 4 });
    expect(store.getState().inspector).toMatchObject({ selection: { layer: 3, head: 4 }, previewSelection: null });
  });

  it("keeps a lost GPU's results as past results that can't generate, loads the model again, and says what needs a new run", async () => {
    const { store, actions, calls, attentionCalls, loads, deviceLostListeners } = await loadedStore(null);
    actions.setQuestion('A', 'Hello there');
    void actions.run('A');
    calls[0]?.answer({ tokens: tokensOf('special', 'question', 'question'), next: { position: 2, top: [], entropyBits: 0 } });
    await settle();
    actions.showTab('attention');
    await settle();
    expect(attentionCalls.filter((call) => call.waiting).map((call) => call.kind)).toEqual(['row', 'matrix', 'thumbs']);

    for (const listener of deviceLostListeners) listener();
    for (const call of attentionCalls.filter((waiting) => waiting.waiting)) call.fail({ code: 'device-lost', message: 'the GPU stopped working' });
    await settle();
    const state = store.getState();
    const run = shownRun(state, 'A');
    expect(run?.past).toBe(true);
    expect(run?.runId).toBe('r_1');
    expect(isShownRunOutdated(state, 'A')).toBe(false);
    expect(generateBlocker(state, 'A')).toBe('This is a past result from before the GPU was reset; run the prompt again to generate');
    expect(shownAttentionRow(state, 'A')).toMatchObject({ status: 'failed', code: 'past-result' });
    expect(loads).toEqual(['gpt2', 'gpt2']);
    expect(state.engine.loadedModel).toBe('gpt2');
  });

  it('stops loading the model again after a second lost GPU within a minute', async () => {
    const { store, loads, deviceLostListeners } = await loadedStore(null);
    for (const listener of deviceLostListeners) listener();
    await settle();
    for (const listener of deviceLostListeners) listener();
    await settle();
    expect(loads).toEqual(['gpt2', 'gpt2']);
    expect(store.getState().engine).toMatchObject({ loadedModel: null, loadError: { code: 'device-lost' } });
  });
});

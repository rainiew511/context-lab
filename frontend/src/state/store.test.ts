import { afterEach, describe, expect, it, vi } from 'vitest';
import type { AnalyzeInput, PageAnalyzeResult } from '../engine/client';
import type { LoadReport } from '../engine/messages';
import type { ModelKey } from '../engine/models';
import { serialize } from '../prompt/text';
import type { PageEnvironment } from './environment';
import { MAX_UNDO, UNDO_BURST_MILLISECONDS, createPageStore, isShownRunOutdated, promptOf, shownRun, type PageEngine } from './store';

/** An engine whose answers the test releases one by one, in any order. */
function controlledEngine() {
  const calls: Array<{ readonly input: AnalyzeInput; answer: () => void; fail: (error: unknown) => void }> = [];
  const loads: ModelKey[] = [];
  let runCount = 0;
  const engine: PageEngine = {
    load: async (model) => {
      loads.push(model);
      return {} as LoadReport;
    },
    onStatus: () => () => undefined,
    analyze: (input) =>
      new Promise<PageAnalyzeResult>((resolve, reject) => {
        const runId = `r_${++runCount}`;
        calls.push({ input, answer: () => resolve({ runId, request: { id: 0, ...input.slot } } as unknown as PageAnalyzeResult), fail: reject });
      }),
  };
  return { engine, calls, loads };
}

function environment(webGpu: boolean): PageEnvironment {
  return { webGpuAvailable: async () => webGpu };
}

/** Lets resolved engine answers reach the store. */
const settle = () => new Promise((resolve) => setTimeout(resolve, 0));

/** A store with GPT-2 loaded, as after the page started. */
async function setup() {
  const { engine, calls } = controlledEngine();
  const store = createPageStore(engine, environment(true));
  await store.getState().start();
  return { store, calls, actions: store.getState() };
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

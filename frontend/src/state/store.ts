/** The page's state: slots A and B, the shared model, the page's runs and undo (DESIGN.md sections 4, 6 and 12). */

import { createStore, type StoreApi } from 'zustand/vanilla';
import type { AnalyzeInput, PageAnalyzeResult } from '../engine/client';
import type { TokenLimit } from '../engine/limits';
import type { EngineErrorCode, LoadReport, StatusMessage } from '../engine/messages';
import { MODELS, type ModelKey } from '../engine/models';
import type { Segment } from '../engine/ownership';
import { acceptResult, identityOf, isOutdated, type PromptIdentity, type SentRequest, type SlotClock } from '../prompt/identity';
import {
  DEFAULT_JOINER,
  EMPTY_CONTEXT,
  assemble,
  contextFromText,
  deleteCard,
  insertCard,
  moveCard,
  splitCard,
  type AssembledPrompt,
  type Context,
} from '../prompt/text';
import type { PageEnvironment } from './environment';

/** The most edits a prompt can undo. */
export const MAX_UNDO = 50;
/** Edits of one field this close together form one undo step: a burst of typing. */
export const UNDO_BURST_MILLISECONDS = 1000;

/** The engine as the page state uses it; the EngineClient is one. */
export interface PageEngine {
  load(model: ModelKey): Promise<LoadReport>;
  analyze(input: AnalyzeInput, options?: { readonly signal?: AbortSignal }): Promise<PageAnalyzeResult>;
  onStatus(listener: (status: StatusMessage) => void): () => void;
}

/** The engine as the page shows it (DESIGN.md section 13). */
export interface EngineView {
  /** The engine's latest status message; null before the first. */
  readonly status: StatusMessage | null;
  /** The model whose session is ready in the engine. */
  readonly loadedModel: ModelKey | null;
  /** The model being downloaded or loaded. */
  readonly loadingModel: ModelKey | null;
  /** Why the last load failed. */
  readonly loadError: { readonly model: ModelKey; readonly code: EngineErrorCode | 'unknown'; readonly message: string } | null;
  /** Whether this browser offers WebGPU; null until checked. */
  readonly webGpu: boolean | null;
}

export type SlotKey = 'A' | 'B';

/** What an edit changes and undo restores. */
export interface SlotContent {
  readonly context: Context;
  readonly questionJoiner: string;
  readonly question: string;
  /** Generated token IDs that follow the prompt, and the run they came from (DESIGN.md section 7). */
  readonly continuation: { readonly ids: readonly number[]; readonly sourceRunId: string } | null;
}

export interface SlotError {
  readonly code: EngineErrorCode | 'unknown';
  readonly message: string;
  readonly limit: TokenLimit | null;
}

export interface Slot extends SlotContent {
  readonly key: SlotKey;
  /** New whenever the slot is created or re-created. */
  readonly lifecycleId: string;
  /** 1 more on every content edit. */
  readonly revision: number;
  readonly view: 'cards' | 'text';
  /** Earlier contents, the most recent last. */
  readonly undo: readonly SlotContent[];
  /** The field the latest edit typed in, and when; the next edit of that field soon after joins its undo step. */
  readonly undoBurst: { readonly field: string; readonly at: number } | null;
  /** The page's latest analyze request for this slot; 0 before the first. */
  readonly latestRequestId: number;
  /** The run shown for this slot, current or outdated. */
  readonly runId: string | null;
  /** This slot's older runs, kept as snapshots and never shown as its result. */
  readonly history: readonly string[];
  /** The latest request's error, shown in this prompt (DESIGN.md section 13). */
  readonly error: SlotError | null;
}

/** A run as the page keeps it: the engine's result and what the page sent for it. */
export interface PageRun {
  readonly runId: string;
  readonly slot: SlotKey;
  readonly request: SentRequest;
  readonly identity: PromptIdentity;
  readonly segments: readonly Segment[];
  readonly result: PageAnalyzeResult;
}

export interface PageState {
  /** Shared by both prompts (DESIGN.md section 8). */
  readonly model: ModelKey;
  readonly engine: EngineView;
  readonly slots: { readonly A: Slot; readonly B?: Slot };
  readonly runs: Readonly<Record<string, PageRun>>;
}

export interface PageActions {
  /** Checks WebGPU, then loads the chosen model if it can run here; the first time, that downloads it. */
  start(): Promise<void>;
  /** Chooses a model, which makes both prompts outdated, and loads it if it can run here. */
  selectModel(model: ModelKey): Promise<void>;
  /** Downloads or reads the model and creates its session in the engine. */
  loadModel(model: ModelKey): Promise<void>;
  setModel(model: ModelKey): void;
  setView(slot: SlotKey, view: Slot['view']): void;
  /** The text view's edit: the whole context text, parsed and reconciled with the cards. */
  setContextText(slot: SlotKey, text: string): void;
  /** Typing in a card is exact; a typed paragraph break stays in the card until finishCardEdit. */
  setCardText(slot: SlotKey, cardId: string, text: string): void;
  /** When a card loses focus: splits it at typed paragraph breaks without changing the prompt, or removes it when it is empty. */
  finishCardEdit(slot: SlotKey, cardId: string): void;
  /** Adds a card with this text at a position, joined with a blank line; returns its ID. */
  insertCard(slot: SlotKey, index: number, text: string): string;
  deleteCard(slot: SlotKey, cardId: string): void;
  moveCard(slot: SlotKey, fromIndex: number, toIndex: number): void;
  setJoiner(slot: SlotKey, index: number, joiner: string): void;
  setQuestion(slot: SlotKey, question: string): void;
  setQuestionJoiner(slot: SlotKey, joiner: string): void;
  undo(slot: SlotKey): void;
  /** Creates slot B empty, or re-creates it with a new lifecycle. */
  createSlot(slot: 'B'): void;
  removeSlot(slot: 'B'): void;
  /** Sends the slot's prompt to the engine and applies the result by the rules of DESIGN.md section 6. */
  run(slot: SlotKey): Promise<void>;
}

export type PageStore = StoreApi<PageState & PageActions>;

function contentOf(slot: SlotContent): SlotContent {
  return { context: slot.context, questionJoiner: slot.questionJoiner, question: slot.question, continuation: slot.continuation };
}

function sameContent(first: SlotContent, second: SlotContent): boolean {
  return JSON.stringify(contentOf(first)) === JSON.stringify(contentOf(second));
}

function clockOf(slot: Slot): SlotClock {
  return { lifecycleId: slot.lifecycleId, revision: slot.revision, latestRequestId: slot.latestRequestId };
}

/** False when the model needs WebGPU and this browser has none; true while that is still unknown. */
export function canRunHere(state: PageState, model: ModelKey): boolean {
  return MODELS[model].backends.includes('wasm') || state.engine.webGpu !== false;
}

/** The slot's exact prompt and its segments. */
export function promptOf(slot: SlotContent): AssembledPrompt {
  return assemble(slot);
}

/** What running the slot now would compute. */
export function slotIdentity(state: PageState, key: SlotKey): PromptIdentity | null {
  const slot = state.slots[key];
  return slot === undefined ? null : identityOf(MODELS[state.model], promptOf(slot).text, slot.continuation?.ids ?? []);
}

export function shownRun(state: PageState, key: SlotKey): PageRun | null {
  const runId = state.slots[key]?.runId;
  return runId === undefined || runId === null ? null : (state.runs[runId] ?? null);
}

/** True when the slot shows a run whose identity differs from the slot's current one (DESIGN.md section 6). */
export function isShownRunOutdated(state: PageState, key: SlotKey): boolean {
  const run = shownRun(state, key);
  const identity = slotIdentity(state, key);
  return run !== null && identity !== null && isOutdated(identity, run.identity);
}

export function createPageStore(engine: PageEngine, environment: PageEnvironment, model: ModelKey = 'gpt2'): PageStore {
  let idCount = 0;
  const newId = (prefix: string) => `${prefix}${++idCount}`;
  const newCardId = (kind: 'card' | 'lineage') => newId(kind === 'card' ? 'c' : 'l');
  let requestCount = 0;
  const controllers = new Map<SlotKey, AbortController>();

  const emptySlot = (key: SlotKey): Slot => ({
    key,
    lifecycleId: newId('lc'),
    revision: 0,
    view: 'cards',
    context: EMPTY_CONTEXT,
    questionJoiner: DEFAULT_JOINER,
    question: '',
    continuation: null,
    undo: [],
    undoBurst: null,
    latestRequestId: 0,
    runId: null,
    history: [],
    error: null,
  });

  const store = createStore<PageState & PageActions>()((set, get) => {
    const replaceSlot = (key: SlotKey, slot: Slot) => set((state) => ({ slots: { ...state.slots, [key]: slot } }));
    const updateEngine = (change: Partial<EngineView>) => set((state) => ({ engine: { ...state.engine, ...change } }));

    /** Loads the chosen model, downloading it the first time. Skips a model that needs WebGPU when this browser has none, and one that is already loaded or loading. */
    const loadChosen = async () => {
      const { engine: view, model: chosen } = get();
      if (canRunHere(get(), chosen) && view.loadedModel !== chosen && view.loadingModel !== chosen) await get().loadModel(chosen);
    };

    /**
     * Applies a content edit: keeps the old content for undo and adds 1 to the revision; an edit that changes nothing
     * does neither. Typing in the same field within UNDO_BURST_MILLISECONDS of the last edit joins that undo step.
     */
    const edit = (key: SlotKey, change: (slot: Slot) => Partial<SlotContent>, field?: string) => {
      const slot = get().slots[key];
      if (slot === undefined) return;
      const next = { ...slot, ...change(slot) };
      if (sameContent(next, slot)) return;
      const now = Date.now();
      const sameBurst = field !== undefined && slot.undoBurst?.field === field && now - slot.undoBurst.at <= UNDO_BURST_MILLISECONDS;
      replaceSlot(key, {
        ...next,
        revision: slot.revision + 1,
        undo: sameBurst ? slot.undo : [...slot.undo, contentOf(slot)].slice(-MAX_UNDO),
        undoBurst: field === undefined ? null : { field, at: now },
      });
    };
    const endBurst = (key: SlotKey) => {
      const slot = get().slots[key];
      if (slot !== undefined && slot.undoBurst !== null) replaceSlot(key, { ...slot, undoBurst: null });
    };

    const receive = (run: PageRun) => {
      const slot = get().slots[run.slot];
      if (slot === undefined) return;
      const acceptance = acceptResult(clockOf(slot), run.request);
      if (acceptance === 'discard') return;
      const shown = acceptance === 'history' ? slot.runId : run.runId;
      const history = acceptance === 'history' ? [...slot.history, run.runId] : slot.runId === null ? slot.history : [...slot.history, slot.runId];
      set((state) => ({ runs: { ...state.runs, [run.runId]: run }, slots: { ...state.slots, [run.slot]: { ...slot, runId: shown, history } } }));
    };

    const receiveError = (key: SlotKey, request: SentRequest, error: unknown) => {
      const failure = error as { code?: EngineErrorCode; message?: string; limit?: TokenLimit | null };
      if (failure.code === 'cancelled') return;
      const slot = get().slots[key];
      if (slot === undefined || acceptResult(clockOf(slot), request) === 'discard' || request.id < slot.latestRequestId) return;
      replaceSlot(key, { ...slot, error: { code: failure.code ?? 'unknown', message: failure.message ?? String(error), limit: failure.limit ?? null } });
    };

    return {
      model,
      engine: { status: null, loadedModel: null, loadingModel: null, loadError: null, webGpu: null },
      slots: { A: emptySlot('A') },
      runs: {},

      start: async () => {
        updateEngine({ webGpu: await environment.webGpuAvailable() });
        await loadChosen();
      },
      selectModel: async (next) => {
        set({ model: next });
        await loadChosen();
      },
      loadModel: async (key) => {
        updateEngine({ loadingModel: key, loadedModel: null, loadError: null });
        try {
          await engine.load(key);
          updateEngine({ loadedModel: key });
        } catch (error) {
          const failure = error as { code?: EngineErrorCode; message?: string };
          updateEngine({ loadError: { model: key, code: failure.code ?? 'unknown', message: failure.message ?? String(error) } });
        } finally {
          if (get().engine.loadingModel === key) updateEngine({ loadingModel: null });
        }
      },
      setModel: (next) => set({ model: next }),
      setView: (key, view) => {
        const slot = get().slots[key];
        if (slot !== undefined) replaceSlot(key, { ...slot, view });
      },
      setContextText: (key, text) => edit(key, (slot) => ({ context: contextFromText(text, slot.context, newCardId) }), 'context-text'),
      setCardText: (key, cardId, text) =>
        edit(
          key,
          (slot) => ({ context: { ...slot.context, cards: slot.context.cards.map((card) => (card.id === cardId ? { ...card, text } : card)) } }),
          `card:${cardId}`,
        ),
      finishCardEdit: (key, cardId) => {
        endBurst(key);
        edit(key, (slot) => {
          const card = slot.context.cards.find((candidate) => candidate.id === cardId);
          return { context: card?.text === '' ? deleteCard(slot.context, cardId) : splitCard(slot.context, cardId, newCardId) };
        });
      },
      insertCard: (key, index, text) => {
        const card = { id: newCardId('card'), lineageId: newCardId('lineage'), text };
        edit(key, (slot) => ({ context: insertCard(slot.context, index, card) }));
        return card.id;
      },
      deleteCard: (key, cardId) => edit(key, (slot) => ({ context: deleteCard(slot.context, cardId) })),
      moveCard: (key, fromIndex, toIndex) => edit(key, (slot) => ({ context: moveCard(slot.context, fromIndex, toIndex) })),
      setJoiner: (key, index, joiner) =>
        edit(key, (slot) => ({ context: { ...slot.context, joiners: slot.context.joiners.map((old, position) => (position === index ? joiner : old)) } })),
      setQuestion: (key, question) => edit(key, () => ({ question }), 'question'),
      setQuestionJoiner: (key, questionJoiner) => edit(key, () => ({ questionJoiner }), 'question-joiner'),
      undo: (key) => {
        const slot = get().slots[key];
        const previous = slot?.undo.at(-1);
        if (slot === undefined || previous === undefined) return;
        replaceSlot(key, { ...slot, ...previous, revision: slot.revision + 1, undo: slot.undo.slice(0, -1), undoBurst: null });
      },
      createSlot: (key) => {
        controllers.get(key)?.abort();
        replaceSlot(key, emptySlot(key));
      },
      removeSlot: (key) => {
        controllers.get(key)?.abort();
        set((state) => ({ slots: { A: state.slots.A } }));
      },

      run: async (key) => {
        endBurst(key);
        const state = get();
        const slot = state.slots[key];
        if (slot === undefined) return;
        if (state.engine.loadedModel !== state.model) {
          replaceSlot(key, { ...slot, error: { code: 'model-not-ready', message: `${MODELS[state.model].label} is not loaded yet`, limit: null } });
          return;
        }
        const prompt = promptOf(slot);
        const identity = identityOf(MODELS[state.model], prompt.text, slot.continuation?.ids ?? []);
        const request: SentRequest = { id: ++requestCount, lifecycle: slot.lifecycleId, revision: slot.revision };
        controllers.get(key)?.abort();
        const controller = new AbortController();
        controllers.set(key, controller);
        replaceSlot(key, { ...slot, latestRequestId: request.id, error: null });
        try {
          const result = await engine.analyze(
            {
              slot: { slot: key, lifecycle: request.lifecycle, revision: request.revision },
              model: state.model,
              prompt: prompt.text,
              continuationIds: identity.continuationIds,
              segments: prompt.segments,
            },
            { signal: controller.signal },
          );
          receive({ runId: result.runId, slot: key, request, identity, segments: prompt.segments, result });
        } catch (error) {
          receiveError(key, request, error);
        } finally {
          if (controllers.get(key) === controller) controllers.delete(key);
        }
      },
    };
  });
  engine.onStatus((status) => store.setState((state) => ({ engine: { ...state.engine, status } })));
  return store;
}

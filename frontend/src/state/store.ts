/** The page's state: slots A and B, the shared model, the page's runs and undo (DESIGN.md sections 4, 6 and 12). */

import { createStore, type StoreApi } from 'zustand/vanilla';
import { selectionProblem, type HeadSelection } from '../engine/attention';
import type { AnalyzeInput, PageAnalyzeResult } from '../engine/client';
import { MAX_SEED, type GenerationMode } from '../engine/generate';
import { MAX_SEQUENCE_TOKENS, type TokenLimit } from '../engine/limits';
import type {
  AttentionMatrixResult,
  AttentionRowResult,
  AttentionThumbsResult,
  EngineErrorCode,
  GenerateResult,
  LoadReport,
  ProbabilitiesResult,
  SlotRequestEnvelope,
  StatusMessage,
} from '../engine/messages';
import { MODELS, type ModelKey } from '../engine/models';
import type { Segment } from '../engine/ownership';
import { acceptGenerated, acceptResult, identityOf, isOutdated, type PromptIdentity, type SentRequest, type SlotClock } from '../prompt/identity';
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
import { candidateUnion } from './compare';
import type { PageEnvironment } from './environment';

/** The most edits a prompt can undo. */
export const MAX_UNDO = 50;
/** Edits of one field this close together form one undo step: a burst of typing. */
export const UNDO_BURST_MILLISECONDS = 1000;

/** The engine as the page state uses it; the EngineClient is one. */
export interface PageEngine {
  load(model: ModelKey): Promise<LoadReport>;
  analyze(input: AnalyzeInput, options?: { readonly signal?: AbortSignal }): Promise<PageAnalyzeResult>;
  attentionRow(runId: string, position: number, selection: HeadSelection, options?: { readonly signal?: AbortSignal }): Promise<AttentionRowResult>;
  attentionMatrix(runId: string, layer: number, head: number, options?: { readonly signal?: AbortSignal }): Promise<AttentionMatrixResult>;
  attentionThumbs(runId: string, options?: { readonly signal?: AbortSignal }): Promise<AttentionThumbsResult>;
  generate(runId: string, slot: Omit<SlotRequestEnvelope, 'id'>, generation: GenerationMode, options?: { readonly signal?: AbortSignal }): Promise<GenerateResult>;
  probs(runId: string, tokenIds: readonly number[], options?: { readonly signal?: AbortSignal }): Promise<ProbabilitiesResult>;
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

export type InspectorTab = 'next' | 'attention';

/** How a card corresponds to the other prompt's cards, by lineage (DESIGN.md section 8). */
export type Correspondence = 'matched' | 'edited' | 'only-in-a' | 'only-in-b' | 'ambiguous';

/** Data the page fetched, is fetching, or could not fetch. */
export type Fetched<Result> =
  | { readonly status: 'loading' }
  | { readonly status: 'ready'; readonly result: Result }
  | { readonly status: 'failed'; readonly code: EngineErrorCode | 'unknown'; readonly message: string };

/** Data fetched for the runs the slots show (DESIGN.md sections 8 and 9). Runs never change, so entries stay valid. */
export interface FetchedCache {
  /** By run ID. */
  readonly thumbs: Readonly<Record<string, Fetched<AttentionThumbsResult>>>;
  /** By run ID, position and selection. */
  readonly rows: Readonly<Record<string, Fetched<AttentionRowResult>>>;
  /** By run ID, layer and head. */
  readonly matrices: Readonly<Record<string, Fetched<AttentionMatrixResult>>>;
  /** By run ID and token IDs: the exact probabilities of the A vs B candidates. */
  readonly probabilities: Readonly<Record<string, Fetched<ProbabilitiesResult>>>;
}

/** What the inspector shows: one prompt's run, or A's and B's compared. */
export type InspectorShow = SlotKey | 'compare';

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
  /** The token whose attention is shown, chosen in that run; otherwise the shown run's last prompt token (DESIGN.md section 8). */
  readonly focus: { readonly runId: string; readonly position: number } | null;
  /** The token under the pointer in that run, shown as the focus until the pointer leaves. */
  readonly previewFocus: { readonly runId: string; readonly position: number } | null;
  /** True while a generate request for this slot is out. */
  readonly generating: boolean;
  /** The continuation as the engine last decoded it, with the token IDs it decodes (DESIGN.md section 7). */
  readonly decoded: { readonly ids: readonly number[]; readonly text: string; readonly pendingBytes: string } | null;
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
  /** The inspector's tab and the selected heads, shared by both prompts (DESIGN.md section 8). */
  readonly inspector: {
    readonly tab: InspectorTab;
    /** One prompt's run, or A's and B's compared. */
    readonly show: InspectorShow;
    readonly selection: HeadSelection;
    /** The heads under the pointer in the head navigator, shown until the pointer leaves. */
    readonly previewSelection: HeadSelection | null;
  };
  readonly fetched: FetchedCache;
  /** How Generate picks a token, shared by both prompts; each sampled token raises the seed by 1, so a series repeats from its first seed. */
  readonly generation: GenerationMode;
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
  /** Shows a tab of the inspector for both prompts; the attention tab fetches what it shows. */
  showTab(tab: InspectorTab): void;
  /** Selects one head for both prompts. */
  selectHeads(selection: HeadSelection): void;
  /** Makes a token of the slot's shown run the focus; null goes back to the last prompt token. */
  setFocus(slot: SlotKey, position: number | null): void;
  /** Shows these heads while the pointer is over them; null goes back to the selected heads. */
  previewHeads(selection: HeadSelection | null): void;
  /** Shows a token of the slot's shown run as the focus while the pointer is over it; null goes back to the focus. */
  previewFocus(slot: SlotKey, position: number | null): void;
  /** Picks the next token from the slot's current run, appends its ID and runs the longer sequence (DESIGN.md section 7). */
  generate(slot: SlotKey): Promise<void>;
  /** Appends a candidate token's ID, from the slot's current run, and runs the longer sequence. */
  appendToken(slot: SlotKey, id: number): Promise<void>;
  /** Removes the last generated token and runs the shorter sequence. */
  removeLastToken(slot: SlotKey): Promise<void>;
  /** Removes every generated token and runs the prompt alone. */
  clearContinuation(slot: SlotKey): Promise<void>;
  /** Moves the decoded continuation into the question and clears it, unless bytes are pending (DESIGN.md section 7). */
  editContinuationAsText(slot: SlotKey): void;
  setGeneration(generation: GenerationMode): void;
  /** Creates prompt B as a copy of A's prompt, without A's generated tokens; B's cards get new IDs and keep A's lineages (DESIGN.md section 8). */
  duplicateAsB(): void;
  /** Adds a copy of one of A's cards at the end of B, keeping its lineage. */
  copyCardToB(cardId: string): void;
  /** Shows one prompt's run in the inspector, or A's and B's compared. */
  showSlot(show: InspectorShow): void;
  /** Runs A, and B when it exists. */
  runBoth(): Promise<void>;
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

/** A head as a short key: "8.5" for layer 8, head 5. */
export function selectionKey(selection: HeadSelection): string {
  return `${selection.layer}.${selection.head}`;
}

const rowKey = (runId: string, position: number, selection: HeadSelection) => `${runId}|${position}|${selectionKey(selection)}`;
const matrixKey = (runId: string, layer: number, head: number) => `${runId}|${layer}.${head}`;

/** The cache key for a run's probabilities of these token IDs. */
export function probabilitiesKey(runId: string, tokenIds: readonly number[]): string {
  return `${runId}|${tokenIds.join(',')}`;
}

/** The last token of the prompt itself, before any generated tokens: the focus unless the reader chooses another (DESIGN.md section 8). */
export function lastPromptPosition(run: PageRun): number {
  const tokens = run.result.tokens;
  let position = tokens.length - 1;
  while (position > 0 && tokens[position]?.bucket === 'generated') position--;
  return position;
}

/**
 * The focus token shown in the slot's run: the token under the pointer, else the chosen one, else the last prompt token.
 * "chosen" says whether the reader chose a focus in this run; "previewing" whether the pointer is over a token.
 */
export function focusOf(state: PageState, key: SlotKey): { readonly position: number; readonly chosen: boolean; readonly previewing: boolean } | null {
  const run = shownRun(state, key);
  const slot = state.slots[key];
  if (run === null || slot === undefined) return null;
  const chosen = slot.focus !== null && slot.focus.runId === run.runId ? slot.focus.position : null;
  if (slot.previewFocus !== null && slot.previewFocus.runId === run.runId) return { position: slot.previewFocus.position, chosen: chosen !== null, previewing: true };
  return { position: chosen ?? lastPromptPosition(run), chosen: chosen !== null, previewing: false };
}

/** The heads shown: the ones under the pointer, else the selected ones. */
export function shownSelection(state: PageState): HeadSelection {
  return state.inspector.previewSelection ?? state.inspector.selection;
}

/** The focus token's attention for the shown heads, in the slot's shown run. */
export function shownAttentionRow(state: PageState, key: SlotKey): Fetched<AttentionRowResult> | null {
  const run = shownRun(state, key);
  const focus = focusOf(state, key);
  if (run === null || focus === null) return null;
  return state.fetched.rows[rowKey(run.runId, focus.position, shownSelection(state))] ?? null;
}

export function shownThumbs(state: PageState, key: SlotKey): Fetched<AttentionThumbsResult> | null {
  const run = shownRun(state, key);
  return run === null ? null : (state.fetched.thumbs[run.runId] ?? null);
}

/** The shown head's full matrix in the slot's shown run. */
export function shownMatrix(state: PageState, key: SlotKey): Fetched<AttentionMatrixResult> | null {
  const run = shownRun(state, key);
  const selection = shownSelection(state);
  if (run === null) return null;
  return state.fetched.matrices[matrixKey(run.runId, selection.layer, selection.head)] ?? null;
}

/**
 * How each card of A and B corresponds to the other prompt, by card ID; empty without B (DESIGN.md section 8). A lineage
 * found once in each prompt is matched, or edited when the texts differ; more than once in either prompt, ambiguous.
 */
export function correspondence(slots: PageState['slots']): ReadonlyMap<string, Correspondence> {
  const matches = new Map<string, Correspondence>();
  if (slots.B === undefined) return matches;
  const cards = { A: slots.A.context.cards, B: slots.B.context.cards };
  const countLineages = (list: readonly { readonly lineageId: string }[]) => {
    const counts = new Map<string, number>();
    for (const card of list) counts.set(card.lineageId, (counts.get(card.lineageId) ?? 0) + 1);
    return counts;
  };
  const counts = { A: countLineages(cards.A), B: countLineages(cards.B) };
  for (const [key, other] of [
    ['A', 'B'],
    ['B', 'A'],
  ] as const) {
    for (const card of cards[key]) {
      const here = counts[key].get(card.lineageId) ?? 0;
      const there = counts[other].get(card.lineageId) ?? 0;
      if (here > 1 || there > 1) matches.set(card.id, 'ambiguous');
      else if (there === 0) matches.set(card.id, key === 'A' ? 'only-in-a' : 'only-in-b');
      else matches.set(card.id, cards[other].find((candidate) => candidate.lineageId === card.lineageId)?.text === card.text ? 'matched' : 'edited');
    }
  }
  return matches;
}

function sameIds(first: readonly number[], second: readonly number[]): boolean {
  return first.length === second.length && first.every((id, index) => id === second[index]);
}

/** The model the slot's generated tokens came from; null when it has none. */
export function continuationModel(state: PageState, key: SlotKey): ModelKey | null {
  const continuation = state.slots[key]?.continuation ?? null;
  if (continuation === null) return null;
  return state.runs[continuation.sourceRunId]?.identity.model ?? null;
}

/** The slot's generated text and pending bytes as last decoded, when that decoding is of its current tokens. */
export function decodedContinuation(state: PageState, key: SlotKey): { readonly text: string; readonly pendingBytes: string } | null {
  const slot = state.slots[key];
  if (slot === undefined || slot.continuation === null || slot.decoded === null) return null;
  return sameIds(slot.decoded.ids, slot.continuation.ids) ? slot.decoded : null;
}

/** Why the slot can't take another token now, from Generate or a clicked candidate; null when it can (DESIGN.md section 7). */
export function generateBlocker(state: PageState, key: SlotKey): string | null {
  const slot = state.slots[key];
  if (slot === undefined) return 'There is no such prompt';
  if (slot.generating) return 'Generating…';
  if (state.engine.loadedModel !== state.model) return `${MODELS[state.model].label} is not loaded yet`;
  const run = shownRun(state, key);
  if (run === null) return 'Run the prompt first';
  if (isShownRunOutdated(state, key)) return 'Run the prompt first: it changed after the last run';
  if (slot.continuation?.ids.at(-1) === MODELS[state.model].endOfTextId) return 'The model ended the text; remove that token to go on';
  if (run.result.limit.used >= MAX_SEQUENCE_TOKENS) return `The sequence has ${run.result.limit.used} of ${MAX_SEQUENCE_TOKENS} tokens, the limit`;
  return null;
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
  /** The latest attention fetch for each purpose, such as "A:row"; a newer one cancels it if it is still waiting. */
  const attentionControllers = new Map<string, AbortController>();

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
    focus: null,
    previewFocus: null,
    generating: false,
    decoded: null,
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

    /** Sets or removes a cache entry; with onlyIfLoading, only an entry that is still loading, so late answers for pruned runs are dropped. */
    const setFetched = (table: keyof FetchedCache, key: string, entry: Fetched<unknown> | null, onlyIfLoading = false) =>
      set((state) => {
        if (onlyIfLoading && state.fetched[table][key]?.status !== 'loading') return state;
        const entries: Record<string, Fetched<unknown>> = { ...state.fetched[table] };
        if (entry === null) delete entries[key];
        else entries[key] = entry;
        return { fetched: { ...state.fetched, [table]: entries } };
      });

    /** Fetches into the cache unless the entry is there or loading; the purpose's earlier fetch is cancelled if it still waits in the engine's queue. */
    const fetchRunData = <Result>(table: keyof FetchedCache, key: string, purpose: string | null, request: (signal: AbortSignal) => Promise<Result>) => {
      if (get().fetched[table][key] !== undefined) return;
      const controller = new AbortController();
      if (purpose !== null) {
        attentionControllers.get(purpose)?.abort();
        attentionControllers.set(purpose, controller);
      }
      setFetched(table, key, { status: 'loading' });
      void request(controller.signal)
        .then(
          (result) => setFetched(table, key, { status: 'ready', result }, true),
          (error: unknown) => {
            const failure = error as { code?: EngineErrorCode; message?: string };
            if (failure.code === 'cancelled') {
              setFetched(table, key, null, true);
              loadShownAttention();
              return;
            }
            setFetched(table, key, { status: 'failed', code: failure.code ?? 'unknown', message: failure.message ?? String(error) }, true);
          },
        )
        .finally(() => {
          if (purpose !== null && attentionControllers.get(purpose) === controller) attentionControllers.delete(purpose);
        });
    };

    /** Fetches what the attention tab shows for the slot's shown run: the focus row, the selected head's matrix, then the thumbnails. */
    const loadAttention = (key: SlotKey) => {
      const state = get();
      const run = shownRun(state, key);
      const focus = focusOf(state, key);
      const inspected = state.inspector.show === key || (state.inspector.show === 'compare' && state.slots.B !== undefined);
      if (state.inspector.tab !== 'attention' || !inspected || run === null || focus === null) return;
      const { layers, heads } = MODELS[run.identity.model];
      const selection = shownSelection(state);
      if (selectionProblem(selection, layers, heads) === null) {
        fetchRunData('rows', rowKey(run.runId, focus.position, selection), `${key}:row`, (signal) =>
          engine.attentionRow(run.runId, focus.position, selection, { signal }),
        );
        fetchRunData('matrices', matrixKey(run.runId, selection.layer, selection.head), `${key}:matrix`, (signal) =>
          engine.attentionMatrix(run.runId, selection.layer, selection.head, { signal }),
        );
      }
      fetchRunData('thumbs', run.runId, null, (signal) => engine.attentionThumbs(run.runId, { signal }));
    };
    const loadShownAttention = () => {
      for (const key of ['A', 'B'] as const) if (get().slots[key] !== undefined) loadAttention(key);
    };

    /** Fetches both runs' exact probabilities for the candidates in either run's top list, for A vs B (DESIGN.md section 8). */
    const loadComparison = () => {
      const state = get();
      if (state.inspector.show !== 'compare' || state.inspector.tab !== 'next') return;
      const a = shownRun(state, 'A');
      const b = shownRun(state, 'B');
      if (a === null || b === null || a.identity.model !== b.identity.model) return;
      const ids = candidateUnion(a.result.next.top, b.result.next.top);
      for (const [key, run] of [
        ['A', a],
        ['B', b],
      ] as const) {
        fetchRunData('probabilities', probabilitiesKey(run.runId, ids), `${key}:probabilities`, (signal) => engine.probs(run.runId, ids, { signal }));
      }
    };

    /** Drops cached data of runs that no slot shows. */
    const pruneAttention = () =>
      set((state) => {
        const shown = new Set([state.slots.A.runId, state.slots.B?.runId].filter((runId): runId is string => typeof runId === 'string'));
        const keep = <Entry>(entries: Readonly<Record<string, Entry>>) =>
          Object.fromEntries(Object.entries(entries).filter(([key]) => shown.has(key.split('|')[0] ?? '')));
        return {
          fetched: {
            thumbs: keep(state.fetched.thumbs),
            rows: keep(state.fetched.rows),
            matrices: keep(state.fetched.matrices),
            probabilities: keep(state.fetched.probabilities),
          },
        };
      });

    /** Chooses a model and goes to its starting head: the same layer and head numbers in two models are unrelated heads (DESIGN.md section 9). */
    const chooseModel = (chosen: ModelKey) => {
      if (chosen === get().model) return;
      set((state) => ({ model: chosen, inspector: { ...state.inspector, selection: MODELS[chosen].startingHead, previewSelection: null } }));
    };

    const receive = (run: PageRun) => {
      const slot = get().slots[run.slot];
      if (slot === undefined) return;
      const acceptance = acceptResult(clockOf(slot), run.request);
      if (acceptance === 'discard') return;
      const shown = acceptance === 'history' ? slot.runId : run.runId;
      const history = acceptance === 'history' ? [...slot.history, run.runId] : slot.runId === null ? slot.history : [...slot.history, slot.runId];
      const decoded = shown === run.runId ? { ids: run.identity.continuationIds, ...run.result.continuation } : slot.decoded;
      set((state) => ({ runs: { ...state.runs, [run.runId]: run }, slots: { ...state.slots, [run.slot]: { ...slot, runId: shown, history, decoded } } }));
      pruneAttention();
      loadAttention(run.slot);
      loadComparison();
    };

    /** Sets the generated token IDs as one edit, with their decoding when the engine gave one. */
    const setContinuation = (key: SlotKey, ids: readonly number[], sourceRunId: string, decoded?: { readonly text: string; readonly pendingBytes: string }) => {
      edit(key, () => ({ continuation: ids.length === 0 ? null : { ids: [...ids], sourceRunId } }));
      const slot = get().slots[key];
      if (slot !== undefined && decoded !== undefined) replaceSlot(key, { ...slot, decoded: { ids: [...ids], ...decoded } });
    };
    const runIfReady = async (key: SlotKey) => {
      if (get().engine.loadedModel === get().model) await get().run(key);
    };
    const refuse = (key: SlotKey, message: string) => {
      const slot = get().slots[key];
      if (slot !== undefined) replaceSlot(key, { ...slot, error: { code: 'invalid-request', message, limit: null } });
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
      inspector: { tab: 'next', show: 'A', selection: MODELS[model].startingHead, previewSelection: null },
      fetched: { thumbs: {}, rows: {}, matrices: {}, probabilities: {} },
      generation: { mode: 'greedy' },

      start: async () => {
        updateEngine({ webGpu: await environment.webGpuAvailable() });
        await loadChosen();
      },
      selectModel: async (next) => {
        chooseModel(next);
        loadShownAttention();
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
      setModel: (next) => {
        chooseModel(next);
        loadShownAttention();
      },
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
        pruneAttention();
      },
      removeSlot: (key) => {
        controllers.get(key)?.abort();
        set((state) => ({ slots: { A: state.slots.A }, inspector: { ...state.inspector, show: 'A' } }));
        pruneAttention();
        loadShownAttention();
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
        const generatedBy = continuationModel(state, key);
        if (generatedBy !== null && generatedBy !== state.model) {
          const message = `The generated tokens came from ${MODELS[generatedBy].label}; clear them to run ${MODELS[state.model].label}.`;
          replaceSlot(key, { ...slot, error: { code: 'invalid-request', message, limit: null } });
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

      showTab: (tab) => {
        set((state) => ({ inspector: { ...state.inspector, tab } }));
        loadShownAttention();
        loadComparison();
      },
      selectHeads: (selection) => {
        set((state) => ({ inspector: { ...state.inspector, selection } }));
        loadShownAttention();
      },
      setFocus: (key, position) => {
        const slot = get().slots[key];
        const run = shownRun(get(), key);
        if (slot === undefined || run === null) return;
        if (position !== null && !(Number.isInteger(position) && position >= 0 && position < run.result.tokens.length)) return;
        replaceSlot(key, { ...slot, focus: position === null ? null : { runId: run.runId, position } });
        loadAttention(key);
      },
      previewHeads: (selection) => {
        const current = get().inspector.previewSelection;
        if (current === null || selection === null ? current === selection : selectionKey(current) === selectionKey(selection)) return;
        set((state) => ({ inspector: { ...state.inspector, previewSelection: selection } }));
        loadShownAttention();
      },
      generate: async (key) => {
        const state = get();
        const slot = state.slots[key];
        const run = shownRun(state, key);
        const blocker = generateBlocker(state, key);
        if (slot === undefined || run === null || blocker !== null) {
          if (blocker !== null && blocker !== 'Generating…') refuse(key, blocker);
          return;
        }
        const request: SentRequest = { id: ++requestCount, lifecycle: slot.lifecycleId, revision: slot.revision };
        replaceSlot(key, { ...slot, generating: true, error: null });
        let result: GenerateResult;
        try {
          result = await engine.generate(run.runId, { slot: key, lifecycle: request.lifecycle, revision: request.revision }, state.generation);
        } catch (error) {
          const failure = error as { code?: EngineErrorCode; message?: string; limit?: TokenLimit | null };
          const current = get().slots[key];
          if (current !== undefined) {
            const accepted = acceptGenerated(current, request) && failure.code !== 'cancelled';
            replaceSlot(key, {
              ...current,
              generating: false,
              error: accepted ? { code: failure.code ?? 'unknown', message: failure.message ?? String(error), limit: failure.limit ?? null } : current.error,
            });
          }
          return;
        }
        const current = get().slots[key];
        if (current === undefined) return;
        replaceSlot(key, { ...current, generating: false });
        if (!acceptGenerated(current, request)) return;
        if (state.generation.mode === 'sample') {
          set((latest) => (latest.generation.mode === 'sample' ? { generation: { ...latest.generation, seed: latest.generation.seed >= MAX_SEED ? 0 : latest.generation.seed + 1 } } : latest));
        }
        setContinuation(key, result.continuationIds, run.runId, result.decoded);
        await runIfReady(key);
      },
      appendToken: async (key, id) => {
        const state = get();
        const slot = state.slots[key];
        const run = shownRun(state, key);
        const blocker = generateBlocker(state, key);
        if (slot === undefined || run === null || blocker !== null) {
          if (blocker !== null && blocker !== 'Generating…') refuse(key, blocker);
          return;
        }
        if (!Number.isInteger(id) || id < 0 || id >= MODELS[state.model].vocabularySize) return;
        setContinuation(key, [...(slot.continuation?.ids ?? []), id], run.runId);
        await runIfReady(key);
      },
      removeLastToken: async (key) => {
        const slot = get().slots[key];
        if (slot === undefined || slot.continuation === null) return;
        setContinuation(key, slot.continuation.ids.slice(0, -1), slot.continuation.sourceRunId);
        await runIfReady(key);
      },
      clearContinuation: async (key) => {
        const slot = get().slots[key];
        if (slot === undefined || slot.continuation === null) return;
        edit(key, () => ({ continuation: null }));
        await runIfReady(key);
      },
      editContinuationAsText: (key) => {
        const slot = get().slots[key];
        if (slot === undefined || slot.continuation === null) return;
        const decoded = decodedContinuation(get(), key);
        if (decoded === null) {
          refuse(key, 'Run the prompt first, so the generated tokens are decoded.');
          return;
        }
        if (decoded.pendingBytes !== '') {
          refuse(key, 'The last character isn’t finished yet; remove the last token or generate one more.');
          return;
        }
        edit(key, (current) => ({ question: current.question + decoded.text, continuation: null }));
      },
      setGeneration: (generation) => set({ generation }),
      duplicateAsB: () => {
        const a = get().slots.A;
        controllers.get('B')?.abort();
        const cards = a.context.cards.map((card) => ({ ...card, id: newCardId('card') }));
        replaceSlot('B', { ...emptySlot('B'), view: a.view, context: { ...a.context, cards }, questionJoiner: a.questionJoiner, question: a.question });
        pruneAttention();
      },
      copyCardToB: (cardId) => {
        const card = get().slots.A.context.cards.find((candidate) => candidate.id === cardId);
        if (card === undefined || get().slots.B === undefined) return;
        const copy = { id: newCardId('card'), lineageId: card.lineageId, text: card.text };
        edit('B', (slot) => ({ context: insertCard(slot.context, slot.context.cards.length, copy) }));
      },
      showSlot: (show) => {
        if (get().slots[show === 'compare' ? 'B' : show] === undefined) return;
        set((state) => ({ inspector: { ...state.inspector, show } }));
        loadShownAttention();
        loadComparison();
      },
      runBoth: async () => {
        await Promise.all((['A', 'B'] as const).filter((key) => get().slots[key] !== undefined).map((key) => get().run(key)));
      },
      previewFocus: (key, position) => {
        const slot = get().slots[key];
        const run = shownRun(get(), key);
        if (slot === undefined || run === null) return;
        if (position !== null && !(Number.isInteger(position) && position >= 0 && position < run.result.tokens.length)) return;
        if ((slot.previewFocus?.position ?? null) === position && (position === null || slot.previewFocus?.runId === run.runId)) return;
        replaceSlot(key, { ...slot, previewFocus: position === null ? null : { runId: run.runId, position } });
        loadAttention(key);
      },
    };
  });
  engine.onStatus((status) => store.setState((state) => ({ engine: { ...state.engine, status } })));
  return store;
}

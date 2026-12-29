/** The page's state: slots A and B, the shared model, the page's runs and undo (DESIGN.md sections 4, 6 and 12). */

import { createStore, type StoreApi } from 'zustand/vanilla';
import { bucketShares, selectionProblem, type BucketShare, type HeadSelection } from '../engine/attention';
import { withUtf16Ranges, type AnalyzeInput, type PageAnalyzeResult } from '../engine/client';
import { MAX_SEED, type GenerationMode } from '../engine/generate';
import type { LensResult } from '../engine/lens';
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
import { tokenBucket, type Segment } from '../engine/ownership';
import { EVERYTHING_ON, canonicalSwitchedOff, sameSwitchedOff, switchedOffProblem, type SwitchedOff } from '../engine/switches';
import { acceptGenerated, acceptResult, identityOf, isOutdated, type PromptIdentity, type SentRequest, type SlotClock } from '../prompt/identity';
import {
  DEFAULT_JOINER,
  EMPTY_CONTEXT,
  assemble,
  contextFromText,
  deleteCard,
  insertCard,
  moveCard,
  removeEmptyCard,
  splitCard,
  type AssembledPrompt,
  type Context,
} from '../prompt/text';
import { nfcCleanup, whitespaceCleanup } from '../prompt/cleanup';
import { exampleById, exampleContext, type ExampleId } from '../examples/examples';
import { decodeBase64, recordingMatches, type RecordedRun, type Recording } from '../examples/recording';
import { candidateRows, candidateUnion, featuredCandidate } from './compare';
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
  lens(runId: string, position: number, tokenIds: readonly number[], options?: { readonly signal?: AbortSignal }): Promise<LensResult>;
  onStatus(listener: (status: StatusMessage) => void): () => void;
  /** Calls the listener after the GPU device was lost and the engine restarted with no model loaded. */
  onDeviceLost(listener: () => void): () => void;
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
  /** The model the page waits to download until the visitor asks: it isn't in this browser's cache yet (DESIGN.md section 10). */
  readonly waitingForClick: ModelKey | null;
}

export type SlotKey = 'A' | 'B';

/** The results tabs below the chance bars (DESIGN.md section 3). */
export type InspectorTab = 'tokens' | 'next' | 'attention';

/** How a card corresponds to the other prompt's cards, by lineage (DESIGN.md section 8). */
export type Correspondence = 'matched' | 'edited' | 'only-in-a' | 'only-in-b' | 'ambiguous';

/** Data the page fetched, is fetching, or could not fetch. */
export type Fetched<Result> =
  | { readonly status: 'loading' }
  | { readonly status: 'ready'; readonly result: Result }
  | { readonly status: 'failed'; readonly code: EngineErrorCode | 'unknown' | 'recorded-only' | 'past-result'; readonly message: string };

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
  /** By run ID, position and token IDs: the logit lens at one token (DESIGN.md section 14). */
  readonly lens: Readonly<Record<string, Fetched<LensResult>>>;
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
  /** Set for a run shown from an example's recording, with the day it was recorded (DESIGN.md section 13). */
  readonly recorded?: { readonly on: string };
  /** Set when the GPU was lost after this run: it is still shown, as a past result, but the engine no longer has it (DESIGN.md section 13). */
  readonly past?: true;
}

export interface PageState {
  /** Shared by both prompts (DESIGN.md section 8). */
  readonly model: ModelKey;
  /** The parts of the model switched off, shared by both prompts like the model (DESIGN.md sections 8 and 14). */
  readonly switchedOff: SwitchedOff;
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
  /** The example last loaded, and each slot's lifetime and revision right after loading it, to tell whether it was edited since. */
  readonly loadedExample: {
    readonly id: ExampleId;
    readonly slots: { readonly A: { readonly lifecycleId: string; readonly revision: number }; readonly B: { readonly lifecycleId: string; readonly revision: number } };
  } | null;
  /** The token ID under the pointer anywhere on the page; every place that shows that token lights it up. */
  readonly pointedTokenId: number | null;
  /** The candidate the chance bars call out, chosen by the reader; null follows the result sentence's token (DESIGN.md section 3). */
  readonly followedTokenId: number | null;
}

export interface PageActions {
  /** Checks WebGPU, then loads the chosen model if it can run here and is already downloaded; otherwise it waits for loadModel. */
  start(): Promise<void>;
  /** Chooses a model, which makes both prompts outdated, and loads it if it can run here and is already downloaded. */
  selectModel(model: ModelKey): Promise<void>;
  /** Downloads or reads the model and creates its session in the engine: what the visitor's "Run it live" click asks for. */
  loadModel(model: ModelKey): Promise<void>;
  /**
   * The bits switch: loads another version of the chosen model, with its weights in more or fewer bits, in place of the
   * loaded one, and runs both prompts again with it; the switches, the head and the followed word stay (DESIGN.md section 14).
   */
  selectVersion(model: ModelKey): Promise<void>;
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
  /** Shows a results tab for both prompts; the attention tab fetches what it shows. */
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
  /** Joins the characters that NFC joins, in every part of the prompt, as one edit (DESIGN.md section 4.1). */
  normalizeToNfc(slot: SlotKey): void;
  /** Tidies the prompt's whitespace as one edit (DESIGN.md section 4.1). */
  tidyWhitespace(slot: SlotKey): void;
  setGeneration(generation: GenerationMode): void;
  /** Creates prompt B as a copy of A's prompt, without A's generated tokens; B's cards get new IDs and keep A's lineages (DESIGN.md section 8). */
  duplicateAsB(): void;
  /** Adds a copy of one of A's cards at the end of B, keeping its lineage. */
  copyCardToB(cardId: string): void;
  /**
   * Try without this card: B becomes a copy of A's prompt without one of A's cards, replacing any B; the other cards
   * keep their lineages. Shows A vs B and runs B, and A when it needs a run (DESIGN.md section 8).
   */
  tryWithoutCard(cardId: string): void;
  /** Shows one prompt's run in the inspector, or A's and B's compared. */
  showSlot(show: InspectorShow): void;
  /** Runs A, and B when it exists. */
  runBoth(): Promise<void>;
  /**
   * Switches parts of the model off or back on for both prompts, which then run again; only while the chosen model
   * runs live (DESIGN.md section 14).
   */
  setSwitchedOff(switchedOff: SwitchedOff): void;
  /** Fills A and B with an example and compares them: live when the model is ready, from the example's recording until then (DESIGN.md sections 12 and 13). */
  loadExample(id: ExampleId): Promise<void>;
  pointToken(tokenId: number | null): void;
  /** Makes a candidate the one the chance bars call out; null goes back to the result sentence's token. */
  followToken(tokenId: number | null): void;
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
  return slot === undefined ? null : identityOf(MODELS[state.model], promptOf(slot).text, slot.continuation?.ids ?? [], state.switchedOff);
}

/** True while the chosen model runs live in this browser, so its parts can be switched off (DESIGN.md section 14). */
export function canSwitch(state: PageState): boolean {
  return state.engine.loadedModel === state.model;
}

/**
 * True while a version of the chosen model runs live in this browser, loads, or failed to load, so the bits switch can
 * load another version; false while the page waits for the visitor's click to download the model (DESIGN.md section 14).
 */
export function canSwitchBits(state: PageState): boolean {
  const { loadedModel, loadingModel, loadError } = state.engine;
  const live = loadedModel ?? loadingModel ?? loadError?.model ?? null;
  return live !== null && sameTokenizer(live, state.model) && canRunHere(state, state.model);
}

/** True when two model files are versions of one model, so a token ID means the same token in both. */
export function sameTokenizer(first: ModelKey, second: ModelKey): boolean {
  return MODELS[first].family === MODELS[second].family;
}

export function shownRun(state: PageState, key: SlotKey): PageRun | null {
  const runId = state.slots[key]?.runId;
  return runId === undefined || runId === null ? null : (state.runs[runId] ?? null);
}

/** The lineage of each card in the run's segments, by card ID. */
export function lineagesOf(run: PageRun): ReadonlyMap<string, string> {
  return new Map(run.segments.flatMap((segment) => (segment.kind === 'card' && segment.cardId && segment.lineageId ? [[segment.cardId, segment.lineageId] as const] : [])));
}

/** Each part's share of a row of the run's attention, by the run's current card mapping (DESIGN.md sections 5 and 9). */
export function runShares(row: ArrayLike<number>, run: PageRun): BucketShare[] {
  return bucketShares(row, run.result.tokens, lineagesOf(run));
}

/** How the attention shares name the parts of a prompt that are not cards. */
const BUCKET_NAMES: Readonly<Record<string, string>> = {
  special: 'start token',
  first: 'first token',
  spacing: 'joiners and spacing',
  question: 'question',
  generated: 'generated',
  boundary: 'across a boundary',
};

/** Names the parts of the run's prompt as the attention shares do: "card 2" by its place in the run, "question", "start token". */
export function shareNamer(run: PageRun): (part: { readonly bucket: string }) => string {
  const cardNumber = new Map(run.segments.filter((segment) => segment.kind === 'card').map((segment, index) => [`card:${segment.cardId ?? ''}`, index + 1]));
  return (part) => BUCKET_NAMES[part.bucket] ?? `card ${cardNumber.get(part.bucket) ?? '?'}`;
}

function sameSegments(first: readonly Segment[], second: readonly Segment[]): boolean {
  return JSON.stringify(first) === JSON.stringify(second);
}

/** The run mapped onto new segments of the same text: each token's part is found again from its offsets (DESIGN.md section 6). */
export function remapped(run: PageRun, segments: readonly Segment[]): PageRun {
  const tokens = run.result.tokens.map((token) => {
    const bucket = tokenBucket({ index: token.index, start: token.start, end: token.end, generated: token.bucket === 'generated' }, segments);
    return bucket === token.bucket ? token : { ...token, bucket };
  });
  return { ...run, segments: [...segments], result: { ...run.result, tokens } };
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

/** The cache key for a run's logit lens at a position, with the chances of these token IDs. */
export function lensKey(runId: string, position: number, tokenIds: readonly number[]): string {
  return `${runId}|${position}|${tokenIds.join(',')}`;
}

/** The candidates the page lists for the run: A's and B's top lists together when both show runs of one model, else the run's own. */
function candidateIds(state: PageState, run: PageRun): number[] {
  const a = shownRun(state, 'A');
  const b = shownRun(state, 'B');
  return a !== null && b !== null && a.identity.model === b.identity.model ? candidateUnion(a.result.next.top, b.result.next.top) : run.result.next.top.map((token) => token.id);
}

/**
 * The run with every switch on that came with the slot's shown run, and the token IDs whose chances the page reads from
 * it: the candidates of A and B together, or the run's own top list; null when the shown run had every part on
 * (DESIGN.md section 14).
 */
export function everythingOnOf(state: PageState, key: SlotKey): { readonly runId: string; readonly ids: readonly number[] } | null {
  const run = shownRun(state, key);
  const everythingOn = run?.result.everythingOn ?? null;
  if (run === null || everythingOn === null) return null;
  return { runId: everythingOn.runId, ids: candidateIds(state, run) };
}

/**
 * Where the slot's logit lens is read (DESIGN.md section 14): the shown run's chosen focus, else its last prompt token,
 * since a preview under the pointer would run the model for every token it passes; and the token IDs whose chances it
 * reads, the page's candidates and the followed token.
 */
export function lensRead(state: PageState, key: SlotKey): { readonly runId: string; readonly position: number; readonly ids: readonly number[] } | null {
  const run = shownRun(state, key);
  const slot = state.slots[key];
  if (run === null || slot === undefined) return null;
  const position = slot.focus !== null && slot.focus.runId === run.runId ? slot.focus.position : lastPromptPosition(run);
  const ids = candidateIds(state, run);
  const followed = state.followedTokenId;
  return { runId: run.runId, position, ids: followed === null || ids.includes(followed) ? ids : [...ids, followed] };
}

/** The slot's logit lens at its focus token. */
export function shownLens(state: PageState, key: SlotKey): Fetched<LensResult> | null {
  const read = lensRead(state, key);
  return read === null ? null : (state.fetched.lens[lensKey(read.runId, read.position, read.ids)] ?? null);
}

/** While parts are switched off, the lens of the run with every switch on that came with the shown run, at the same token. */
export function everythingOnLens(state: PageState, key: SlotKey): Fetched<LensResult> | null {
  const read = lensRead(state, key);
  const twin = shownRun(state, key)?.result.everythingOn ?? null;
  return read === null || twin === null ? null : (state.fetched.lens[lensKey(twin.runId, read.position, read.ids)] ?? null);
}

/**
 * The followed token and its text, from any run of the chosen model's versions: it stays followed after it leaves the
 * shown runs' lists, as when another bit width changes the answers (DESIGN.md section 14).
 */
function followedWord(state: PageState): { readonly id: number; readonly piece: string } | null {
  const id = state.followedTokenId;
  if (id === null) return null;
  for (const run of Object.values(state.runs)) {
    if (!sameTokenizer(run.identity.model, state.model)) continue;
    const token = run.result.next.top.find((candidate) => candidate.id === id);
    if (token !== undefined) return { id, piece: token.piece };
  }
  return null;
}

/** The word the lens chart follows: the one the reader follows, else the result sentence's, else the slot's top guess (DESIGN.md section 14). */
export function lensWord(state: PageState, key: SlotKey): { readonly id: number; readonly piece: string } | null {
  const kept = followedWord(state);
  if (kept !== null) return kept;
  const a = shownRun(state, 'A');
  const b = shownRun(state, 'B');
  if (a !== null && b !== null && a.identity.model === b.identity.model) {
    const ids = candidateUnion(a.result.next.top, b.result.next.top);
    const entryA = state.fetched.probabilities[probabilitiesKey(a.runId, ids)];
    const entryB = state.fetched.probabilities[probabilitiesKey(b.runId, ids)];
    if (entryA?.status === 'ready' && entryB?.status === 'ready') {
      const featured = featuredCandidate(candidateRows(ids, entryA.result, entryB.result), state.followedTokenId);
      if (featured !== null) return { id: featured.id, piece: featured.piece };
    }
  }
  const top = shownRun(state, key)?.result.next.top;
  const followed = top?.find((token) => token.id === state.followedTokenId);
  const word = followed ?? top?.[0];
  return word === undefined ? null : { id: word.id, piece: word.piece };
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
  const settled = chosen ?? lastPromptPosition(run);
  const preview = slot.previewFocus !== null && slot.previewFocus.runId === run.runId ? slot.previewFocus.position : null;
  if (preview !== null && preview !== settled) return { position: preview, chosen: chosen !== null, previewing: true };
  return { position: settled, chosen: chosen !== null, previewing: false };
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

/** True when the slot's generated tokens end with end of text, as the model that generated them writes it. */
export function continuationEnded(state: PageState, key: SlotKey): boolean {
  const last = state.slots[key]?.continuation?.ids.at(-1);
  return last !== undefined && last === MODELS[continuationModel(state, key) ?? state.model].endOfTextId;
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
  const run = shownRun(state, key);
  if (run?.recorded !== undefined) return 'This is a recording; run the prompt live to generate';
  if (run?.past === true) return 'This is a past result from before the GPU was reset; run the prompt again to generate';
  if (state.engine.loadedModel !== state.model) return `${MODELS[state.model].label} is not loaded yet`;
  if (run === null) return 'Run the prompt first';
  if (isShownRunOutdated(state, key)) return 'Run the prompt first: it changed after the last run';
  if (continuationEnded(state, key)) return 'The model ended the text; remove that token to go on';
  if (run.result.limit.used >= MAX_SEQUENCE_TOKENS) return `The sequence has ${run.result.limit.used} of ${MAX_SEQUENCE_TOKENS} tokens, the limit`;
  return null;
}

/** True when the slot shows a recording of a model this browser can't run: its prompt is then read-only (DESIGN.md section 13). */
export function isReadOnly(state: PageState, key: SlotKey): boolean {
  return shownRun(state, key)?.recorded !== undefined && !canRunHere(state, state.model);
}

/** True when the page waits for the visitor's click to download the chosen model (DESIGN.md section 10). */
export function waitsForClick(state: PageState): boolean {
  return state.engine.waitingForClick === state.model;
}

/** The caption of the slot's example prompt while both prompts hold the example unedited (DESIGN.md section 8); null otherwise. */
export function exampleCaption(state: PageState, key: SlotKey): string | null {
  const id = heldExample(state);
  if (id === null) return null;
  const example = exampleById(id);
  return key === 'A' ? example.a.caption : example.b.caption;
}

/** The example both prompts still hold as it was loaded: the same lifetimes and no edit since; null otherwise. */
export function heldExample(state: PageState): ExampleId | null {
  const loaded = state.loadedExample;
  const { A, B } = state.slots;
  if (loaded === null || B === undefined) return null;
  const same = (slot: Slot, clock: { readonly lifecycleId: string; readonly revision: number }) => slot.lifecycleId === clock.lifecycleId && slot.revision === clock.revision;
  return same(A, loaded.slots.A) && same(B, loaded.slots.B) ? loaded.id : null;
}

/** True when the slot shows a run whose identity differs from the slot's current one (DESIGN.md section 6). */
export function isShownRunOutdated(state: PageState, key: SlotKey): boolean {
  const run = shownRun(state, key);
  const identity = slotIdentity(state, key);
  return run !== null && identity !== null && isOutdated(identity, run.identity);
}

export interface PageOptions {
  /** The example the page opens on; none when null or left out. */
  readonly openingExample?: ExampleId | null;
  /** After an edit, a prompt runs once typing has stopped this long, in milliseconds; edits never run it when null or left out. */
  readonly autoRunMilliseconds?: number | null;
}

/** How long typing must stop before an edited prompt runs by itself, in milliseconds. */
export const AUTO_RUN_MILLISECONDS = 400;

/** A second GPU loss within this many milliseconds of the first stops the reloading. */
const REPEATED_LOSS_MILLISECONDS = 60_000;

export function createPageStore(engine: PageEngine, environment: PageEnvironment, model: ModelKey = 'gpt2', options: PageOptions = {}): PageStore {
  let idCount = 0;
  const newId = (prefix: string) => `${prefix}${++idCount}`;
  const newCardId = (kind: 'card' | 'lineage') => newId(kind === 'card' ? 'c' : 'l');
  let requestCount = 0;
  const controllers = new Map<SlotKey, AbortController>();
  /** The latest attention fetch for each purpose, such as "A:row"; a newer one cancels it if it is still waiting. */
  const attentionControllers = new Map<string, AbortController>();
  /** The recordings that runs shown from examples were made from, by run ID. */
  const recorded = new Map<string, { readonly run: RecordedRun; readonly union: Recording['union']; readonly lens: Recording['lens'] | undefined; readonly key: SlotKey }>();
  const autoRunTimers = new Map<SlotKey, ReturnType<typeof setTimeout>>();
  /** The lifetime and revision of each slot's analyze request that is on its way; a re-created slot has a new lifetime. */
  const sentRevisions = new Map<SlotKey, { readonly lifecycleId: string; readonly revision: number }>();
  /** What the engine's device-lost listener calls; set once the store exists. */
  const deviceLost = { current: () => {} };
  /** When the GPU was last lost, in milliseconds since 1970; null before any loss. */
  let lastDeviceLoss: number | null = null;
  /** How many loads were asked for; only the latest one's outcome changes the page, since the engine holds the last model it loaded. */
  let loadCount = 0;
  /** The models the visitor asked to download on this page; they load by themselves from then on, as after a GPU loss. */
  const downloadAsked = new Set<ModelKey>();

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

    /**
     * Loads the chosen model when it is already in this browser or the visitor asked for it; otherwise the page waits
     * for the visitor's click (DESIGN.md section 10). Skips a model that needs WebGPU when this browser has none, and one
     * that is already loaded or loading.
     */
    const loadChosen = async () => {
      const chosen = get().model;
      const needed = () => {
        const { engine: view, model } = get();
        return model === chosen && canRunHere(get(), chosen) && view.loadedModel !== chosen && view.loadingModel !== chosen;
      };
      if (!needed()) return;
      const downloaded = downloadAsked.has(chosen) || (await environment.modelCached(chosen));
      if (!needed()) return;
      if (downloaded) await get().loadModel(chosen);
      else updateEngine({ waitingForClick: chosen });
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
      const burstStart = slot.undo.at(-1);
      // A burst of typing that ends where it started leaves no undo step, and the next keystroke starts a new burst.
      const backToStart = sameBurst && burstStart !== undefined && sameContent(next, burstStart);
      replaceSlot(key, {
        ...next,
        revision: slot.revision + 1,
        undo: backToStart ? slot.undo.slice(0, -1) : sameBurst ? slot.undo : [...slot.undo, contentOf(slot)].slice(-MAX_UNDO),
        undoBurst: field === undefined || backToStart ? null : { field, at: now },
      });
      present(key);
    };
    /**
     * When the slot's cards changed but its text did not, as when a card splits at a paragraph break, maps the shown
     * run onto the new cards (DESIGN.md section 6). An outdated run keeps the cards it was run with.
     */
    const present = (key: SlotKey) => {
      const state = get();
      const run = shownRun(state, key);
      const slot = state.slots[key];
      if (run === null || slot === undefined || isShownRunOutdated(state, key)) return;
      const { segments } = promptOf(slot);
      if (!sameSegments(run.segments, segments)) set((latest) => ({ runs: { ...latest.runs, [run.runId]: remapped(run, segments) } }));
    };
    /** True when the slot can run now and shows no result, an outdated one, a recording or a past result. */
    const needsAutoRun = (key: SlotKey): boolean => {
      const state = get();
      const slot = state.slots[key];
      if (slot === undefined || state.engine.loadedModel !== state.model) return false;
      if (promptOf(slot).text === '' && slot.continuation === null) return false;
      const generatedBy = continuationModel(state, key);
      if (generatedBy !== null && !sameTokenizer(generatedBy, state.model)) return false;
      const run = shownRun(state, key);
      return run === null || run.recorded !== undefined || run.past === true || isShownRunOutdated(state, key);
    };
    /** Runs the slot once typing has stopped for the automatic run's delay, if it still needs a run then. */
    const scheduleAutoRun = (key: SlotKey) => {
      const delay = options.autoRunMilliseconds;
      if (delay === undefined || delay === null) return;
      clearTimeout(autoRunTimers.get(key));
      autoRunTimers.set(
        key,
        setTimeout(() => {
          autoRunTimers.delete(key);
          const sent = sentRevisions.get(key);
          const slot = get().slots[key];
          const alreadySent = sent !== undefined && slot !== undefined && sent.lifecycleId === slot.lifecycleId && sent.revision === slot.revision;
          if (needsAutoRun(key) && !alreadySent) void analyzeSlot(key);
        }, delay),
      );
    };
    /** Runs every slot that waits for a run and has none on its way, when edits run prompts automatically. */
    const autoRunWaiting = () => {
      if (options.autoRunMilliseconds === undefined || options.autoRunMilliseconds === null) return;
      for (const key of ['A', 'B'] as const) if (!controllers.has(key) && needsAutoRun(key)) void analyzeSlot(key);
    };
    /** An edit a person made: applied like any edit, and then run automatically when edits do that; a read-only prompt stays as it is. */
    const typed = (key: SlotKey, change: (slot: Slot) => Partial<SlotContent>, field?: string) => {
      if (isReadOnly(get(), key)) return;
      edit(key, change, field);
      scheduleAutoRun(key);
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
            if (failure.code === 'cancelled' || failure.code === 'device-lost') {
              setFetched(table, key, null, true);
              loadShownAttention();
              loadComparison();
              return;
            }
            setFetched(table, key, { status: 'failed', code: failure.code ?? 'unknown', message: failure.message ?? String(error) }, true);
          },
        )
        .finally(() => {
          if (purpose !== null && attentionControllers.get(purpose) === controller) attentionControllers.delete(purpose);
        });
    };

    /** Where a run's attention and probabilities come from: the engine, or the recording the run was shown from. */
    const sourceFor = (run: PageRun): Pick<PageEngine, 'attentionRow' | 'attentionMatrix' | 'attentionThumbs' | 'probs' | 'lens'> => {
      if (run.past === true) {
        const past = () => Promise.reject({ code: 'past-result', message: 'This is a past result: the GPU was reset after it, so the engine no longer has it. Run the prompt again to see this.' });
        return { attentionRow: past, attentionMatrix: past, attentionThumbs: past, probs: past, lens: past };
      }
      const data = recorded.get(run.runId);
      if (data === undefined) return engine;
      const recordedOnly = (message: string) => Promise.reject({ code: 'recorded-only', message });
      return {
        attentionRow: async (runId, position, selection) => {
          if (position !== data.run.position) return recordedOnly('The recording keeps the last prompt token only; run the prompt live to look at other tokens.');
          const row = Float32Array.from(data.run.rows[selection.layer]?.[selection.head] ?? []);
          const sum = row.reduce((total, value) => total + value, 0);
          return { run: runId, position, selection, row, shares: runShares(row, run), sum, recomputed: false };
        },
        attentionMatrix: async (runId, layer, head) => {
          const { matrix } = data.run;
          if (layer !== matrix.layer || head !== matrix.head) {
            return recordedOnly(`The recording keeps the full pattern of layer ${matrix.layer}, head ${matrix.head} only; run the prompt live to see this head's.`);
          }
          return { run: runId, layer, head, tokens: run.result.tokens.length, values: Float32Array.from(matrix.values), recomputed: false };
        },
        attentionThumbs: async (runId) => {
          const { thumbs } = data.run;
          return { run: runId, layers: thumbs.layers, heads: thumbs.heads, size: thumbs.size, data: decodeBase64(thumbs.data), recomputed: false };
        },
        probs: async (runId, tokenIds) => {
          const ids = data.union.ids;
          if (tokenIds.length !== ids.length || tokenIds.some((id, index) => id !== ids[index])) {
            return recordedOnly('The recording keeps the probabilities of its own candidates only.');
          }
          return { ...data.union[data.key], run: runId };
        },
        lens: async (runId, position, tokenIds) => {
          if (position !== data.run.position) return recordedOnly('The recording keeps the last prompt token only; run the prompt live to look at other tokens.');
          const ids = data.union.ids;
          if (data.lens === undefined || tokenIds.length !== ids.length || tokenIds.some((id, index) => id !== ids[index])) {
            return recordedOnly('The recording keeps the logit lens of its own candidates only; run the prompt live to follow another token.');
          }
          return { ...data.lens[data.key], run: runId };
        },
      };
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
          sourceFor(run).attentionRow(run.runId, focus.position, selection, { signal }),
        );
        fetchRunData('matrices', matrixKey(run.runId, selection.layer, selection.head), `${key}:matrix`, (signal) =>
          sourceFor(run).attentionMatrix(run.runId, selection.layer, selection.head, { signal }),
        );
      }
      fetchRunData('thumbs', run.runId, null, (signal) => sourceFor(run).attentionThumbs(run.runId, { signal }));
      const read = lensRead(state, key);
      if (read !== null) {
        fetchRunData('lens', lensKey(run.runId, read.position, read.ids), `${key}:lens`, (signal) => sourceFor(run).lens(run.runId, read.position, read.ids, { signal }));
        const twin = run.result.everythingOn ?? null;
        if (twin !== null && run.past !== true) {
          fetchRunData('lens', lensKey(twin.runId, read.position, read.ids), `${key}:lens-everything-on`, (signal) => engine.lens(twin.runId, read.position, read.ids, { signal }));
        }
      }
    };
    const loadShownAttention = () => {
      for (const key of ['A', 'B'] as const) if (get().slots[key] !== undefined) loadAttention(key);
    };

    /** Fetches the chances with every switch on of the candidates the page lists, for runs with parts switched off (DESIGN.md section 14). */
    const loadEverythingOn = () => {
      const state = get();
      for (const key of ['A', 'B'] as const) {
        const twin = everythingOnOf(state, key);
        if (twin !== null) fetchRunData('probabilities', probabilitiesKey(twin.runId, twin.ids), `${key}:everything-on`, (signal) => engine.probs(twin.runId, twin.ids, { signal }));
        // The top guess with everything on, when it fell out of the run's own top list: its chance now.
        const run = shownRun(state, key);
        const formerTop = run?.result.everythingOn?.next.top[0];
        if (run !== null && formerTop !== undefined && !run.result.next.top.some((token) => token.id === formerTop.id)) {
          fetchRunData('probabilities', probabilitiesKey(run.runId, [formerTop.id]), `${key}:former-top`, (signal) => engine.probs(run.runId, [formerTop.id], { signal }));
        }
      }
    };

    /** Fetches both runs' exact probabilities for the candidates in either run's top list, which the result sentence and the chance bars show (DESIGN.md section 8). */
    const loadComparison = () => {
      loadEverythingOn();
      const state = get();
      const a = shownRun(state, 'A');
      const b = shownRun(state, 'B');
      if (a === null || b === null || a.identity.model !== b.identity.model) return;
      const ids = candidateUnion(a.result.next.top, b.result.next.top);
      for (const [key, run] of [
        ['A', a],
        ['B', b],
      ] as const) {
        fetchRunData('probabilities', probabilitiesKey(run.runId, ids), `${key}:probabilities`, (signal) => sourceFor(run).probs(run.runId, ids, { signal }));
      }
    };

    /** Drops cached data of runs that no slot shows. */
    const pruneAttention = () =>
      set((state) => {
        const shownRunIds = [state.slots.A.runId, state.slots.B?.runId].filter((runId): runId is string => typeof runId === 'string');
        const everythingOnRunIds = shownRunIds.flatMap((runId) => state.runs[runId]?.result.everythingOn?.runId ?? []);
        const shown = new Set([...shownRunIds, ...everythingOnRunIds]);
        const keep = <Entry>(entries: Readonly<Record<string, Entry>>) =>
          Object.fromEntries(Object.entries(entries).filter(([key]) => shown.has(key.split('|')[0] ?? '')));
        return {
          fetched: {
            thumbs: keep(state.fetched.thumbs),
            rows: keep(state.fetched.rows),
            matrices: keep(state.fetched.matrices),
            probabilities: keep(state.fetched.probabilities),
            lens: keep(state.fetched.lens),
          },
        };
      });

    /** Chooses a model and goes to its starting head: the same layer and head numbers in two models are unrelated heads (DESIGN.md section 9). */
    const chooseModel = (chosen: ModelKey) => {
      if (chosen === get().model) return;
      // Token IDs name different tokens in another model's vocabulary, so the followed candidate goes too. The same layer
      // and head numbers name unrelated heads in another model, so every part is switched back on.
      set((state) => ({
        model: chosen,
        switchedOff: EVERYTHING_ON,
        inspector: { ...state.inspector, selection: MODELS[chosen].startingHead, previewSelection: null },
        followedTokenId: null,
      }));
    };

    /** Shows the example's recording for the chosen model while that model isn't loaded, if the slots still hold the example (DESIGN.md section 13). */
    const showRecording = async (id: ExampleId) => {
      const chosen = get().model;
      const recording = await environment.loadRecording(chosen, id);
      if (recording === null || recording.fileSha256 !== MODELS[chosen].fileSha256) return;
      const { A, B } = get().slots;
      if (B === undefined || !(await recordingMatches(recording, { A: promptOf(A).text, B: promptOf(B).text }))) return;
      if (heldExample(get()) !== id || get().model !== chosen || get().engine.loadedModel === chosen) return;
      for (const key of ['A', 'B'] as const) {
        const slot = get().slots[key];
        if (slot === undefined) continue;
        const prompt = promptOf(slot).text;
        const runId = `recorded:${chosen}:${id}:${key}`;
        // Each token's bucket is found again from its offsets, so a recording follows the current ownership rules.
        const run = remapped(
          {
            runId,
            slot: key,
            request: { id: 0, lifecycle: slot.lifecycleId, revision: slot.revision },
            identity: identityOf(MODELS[chosen], prompt, []),
            segments: recording.runs[key].segments,
            result: withUtf16Ranges({ ...recording.runs[key].result, runId }, prompt),
            recorded: { on: recording.recordedOn },
          },
          recording.runs[key].segments,
        );
        recorded.set(runId, { run: recording.runs[key], union: recording.union, lens: recording.lens, key });
        const history = slot.runId === null || slot.runId === runId ? slot.history : [...slot.history, slot.runId];
        set((state) => ({ runs: { ...state.runs, [runId]: run }, slots: { ...state.slots, [key]: { ...slot, runId, history, error: null } } }));
        present(key);
      }
      pruneAttention();
      loadShownAttention();
      loadComparison();
    };

    /** Once the chosen model is ready, runs the loaded example live if it still shows nothing or its recording. */
    const runExampleIfWaiting = async () => {
      if (heldExample(get()) === null || get().engine.loadedModel !== get().model) return;
      const waiting = (['A', 'B'] as const).some((key) => {
        const run = shownRun(get(), key);
        return run === null || run.recorded !== undefined || isShownRunOutdated(get(), key);
      });
      if (waiting) await get().runBoth();
    };

    /** After a model change, shows the unchanged example for the new model: live when it is loaded, else its recording. */
    const refreshExample = async () => {
      const id = heldExample(get());
      if (id === null) return;
      if (get().engine.loadedModel === get().model) await get().runBoth();
      else await showRecording(id);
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
      present(run.slot);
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

    /**
     * After the GPU was lost: every live result becomes a past result, nothing counts as loaded, and the chosen model
     * loads again in the new engine; a second loss within REPEATED_LOSS_MILLISECONDS stops there (DESIGN.md section 13).
     */
    const receiveDeviceLoss = () => {
      const now = Date.now();
      const repeated = lastDeviceLoss !== null && now - lastDeviceLoss < REPEATED_LOSS_MILLISECONDS;
      lastDeviceLoss = now;
      const chosen = get().model;
      set((state) => ({
        runs: Object.fromEntries(Object.entries(state.runs).map(([runId, run]) => [runId, run.recorded === undefined ? { ...run, past: true as const } : run])),
        slots: Object.fromEntries(Object.entries(state.slots).map(([key, slot]) => [key, { ...slot, generating: false }])) as PageState['slots'],
        engine: {
          ...state.engine,
          loadedModel: null,
          loadingModel: null,
          status: null,
          loadError: repeated
            ? { model: chosen, code: 'device-lost', message: 'The GPU stopped working twice in a minute. Reload the page to try again.' }
            : null,
        },
      }));
      loadShownAttention();
      loadComparison();
      if (!repeated) void loadChosen();
    };
    deviceLost.current = receiveDeviceLoss;
    const refuse = (key: SlotKey, message: string) => {
      const slot = get().slots[key];
      if (slot !== undefined) replaceSlot(key, { ...slot, error: { code: 'invalid-request', message, limit: null } });
    };

    /** Runs the slot's prompt as it is now, with its generated tokens; the result replaces the slot's shown run when it is still current. */
    const analyzeSlot = async (key: SlotKey) => {
      const state = get();
      const slot = state.slots[key];
      if (slot === undefined) return;
      if (state.engine.loadedModel !== state.model) {
        replaceSlot(key, { ...slot, error: { code: 'model-not-ready', message: `${MODELS[state.model].label} is not loaded yet`, limit: null } });
        return;
      }
      const generatedBy = continuationModel(state, key);
      if (generatedBy !== null && !sameTokenizer(generatedBy, state.model)) {
        const message = `The generated tokens came from ${MODELS[generatedBy].label}; clear them to run ${MODELS[state.model].label}.`;
        replaceSlot(key, { ...slot, error: { code: 'invalid-request', message, limit: null } });
        return;
      }
      const prompt = promptOf(slot);
      const identity = identityOf(MODELS[state.model], prompt.text, slot.continuation?.ids ?? [], state.switchedOff);
      const request: SentRequest = { id: ++requestCount, lifecycle: slot.lifecycleId, revision: slot.revision };
      controllers.get(key)?.abort();
      const controller = new AbortController();
      controllers.set(key, controller);
      sentRevisions.set(key, { lifecycleId: slot.lifecycleId, revision: slot.revision });
      replaceSlot(key, { ...slot, latestRequestId: request.id, error: null });
      try {
        const result = await engine.analyze(
          {
            slot: { slot: key, lifecycle: request.lifecycle, revision: request.revision },
            model: state.model,
            prompt: prompt.text,
            continuationIds: identity.continuationIds,
            switchedOff: identity.switchedOff,
            segments: prompt.segments,
          },
          { signal: controller.signal },
        );
        receive({ runId: result.runId, slot: key, request, identity, segments: prompt.segments, result });
      } catch (error) {
        receiveError(key, request, error);
      } finally {
        if (controllers.get(key) === controller) {
          controllers.delete(key);
          sentRevisions.delete(key);
        }
      }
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
      switchedOff: EVERYTHING_ON,
      engine: { status: null, loadedModel: null, loadingModel: null, loadError: null, webGpu: null, waitingForClick: null },
      slots: { A: emptySlot('A') },
      runs: {},
      inspector: { tab: 'tokens', show: 'A', selection: MODELS[model].startingHead, previewSelection: null },
      fetched: { thumbs: {}, rows: {}, matrices: {}, probabilities: {}, lens: {} },
      generation: { mode: 'greedy' },
      loadedExample: null,
      pointedTokenId: null,
      followedTokenId: null,

      start: async () => {
        updateEngine({ webGpu: await environment.webGpuAvailable() });
        if (options.openingExample) void get().loadExample(options.openingExample);
        await loadChosen();
      },
      selectModel: async (next) => {
        chooseModel(next);
        loadShownAttention();
        void refreshExample();
        await loadChosen();
      },
      loadModel: async (key) => {
        const load = ++loadCount;
        downloadAsked.add(key);
        updateEngine({ loadingModel: key, loadedModel: null, loadError: null, waitingForClick: null });
        try {
          await engine.load(key);
          if (load !== loadCount) return;
          updateEngine({ loadedModel: key });
          void runExampleIfWaiting();
          autoRunWaiting();
        } catch (error) {
          if (load !== loadCount) return;
          const failure = error as { code?: EngineErrorCode; message?: string };
          updateEngine({ loadError: { model: key, code: failure.code ?? 'unknown', message: failure.message ?? String(error) } });
        } finally {
          if (load === loadCount) updateEngine({ loadingModel: null });
        }
      },
      selectVersion: async (next) => {
        const state = get();
        if (next === state.model || !sameTokenizer(next, state.model) || !canSwitchBits(state)) return;
        // The versions share their tokenizer, layers and heads, so the switches, the head and the followed word stay.
        set({ model: next });
        await get().loadModel(next);
        for (const key of ['A', 'B'] as const) if (!controllers.has(key) && needsAutoRun(key)) void analyzeSlot(key);
      },
      setModel: (next) => {
        chooseModel(next);
        loadShownAttention();
      },
      setView: (key, view) => {
        const slot = get().slots[key];
        if (slot !== undefined) replaceSlot(key, { ...slot, view });
      },
      setContextText: (key, text) => typed(key, (slot) => ({ context: contextFromText(text, slot.context, newCardId) }), 'context-text'),
      setCardText: (key, cardId, text) =>
        typed(
          key,
          (slot) => ({ context: { ...slot.context, cards: slot.context.cards.map((card) => (card.id === cardId ? { ...card, text } : card)) } }),
          `card:${cardId}`,
        ),
      finishCardEdit: (key, cardId) => {
        endBurst(key);
        typed(key, (slot) => {
          const card = slot.context.cards.find((candidate) => candidate.id === cardId);
          return { context: card?.text === '' ? deleteCard(slot.context, cardId) : removeEmptyCard(splitCard(slot.context, cardId, newCardId), cardId) };
        });
      },
      insertCard: (key, index, text) => {
        const card = { id: newCardId('card'), lineageId: newCardId('lineage'), text };
        typed(key, (slot) => ({ context: insertCard(slot.context, index, card) }));
        return card.id;
      },
      deleteCard: (key, cardId) => typed(key, (slot) => ({ context: deleteCard(slot.context, cardId) })),
      moveCard: (key, fromIndex, toIndex) => typed(key, (slot) => ({ context: moveCard(slot.context, fromIndex, toIndex) })),
      setJoiner: (key, index, joiner) =>
        typed(key, (slot) => ({ context: { ...slot.context, joiners: slot.context.joiners.map((old, position) => (position === index ? joiner : old)) } })),
      setQuestion: (key, question) => typed(key, () => ({ question }), 'question'),
      setQuestionJoiner: (key, questionJoiner) => typed(key, () => ({ questionJoiner }), 'question-joiner'),
      undo: (key) => {
        const slot = get().slots[key];
        const previous = slot?.undo.at(-1);
        if (slot === undefined || previous === undefined || isReadOnly(get(), key)) return;
        replaceSlot(key, { ...slot, ...previous, revision: slot.revision + 1, undo: slot.undo.slice(0, -1), undoBurst: null });
        present(key);
        scheduleAutoRun(key);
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
        clearTimeout(autoRunTimers.get(key));
        autoRunTimers.delete(key);
        endBurst(key);
        await analyzeSlot(key);
      },
      pointToken: (tokenId) => {
        if (get().pointedTokenId !== tokenId) set({ pointedTokenId: tokenId });
      },
      followToken: (tokenId) => {
        if (get().followedTokenId !== tokenId) set({ followedTokenId: tokenId });
      },

      showTab: (tab) => {
        set((state) => ({ inspector: { ...state.inspector, tab } }));
        loadShownAttention();
        loadComparison();
      },
      selectHeads: (selection) => {
        set((state) => {
          const preview = state.inspector.previewSelection;
          const previewSelection = preview !== null && selectionKey(preview) === selectionKey(selection) ? null : preview;
          return { inspector: { ...state.inspector, selection, previewSelection } };
        });
        loadShownAttention();
      },
      setFocus: (key, position) => {
        const slot = get().slots[key];
        const run = shownRun(get(), key);
        if (slot === undefined || run === null) return;
        if (position !== null && !(Number.isInteger(position) && position >= 0 && position < run.result.tokens.length)) return;
        const previewEnds = slot.previewFocus !== null && slot.previewFocus.runId === run.runId && slot.previewFocus.position === position;
        replaceSlot(key, { ...slot, focus: position === null ? null : { runId: run.runId, position }, previewFocus: previewEnds ? null : slot.previewFocus });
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
        if (!Number.isInteger(id) || id < 0 || id >= MODELS[state.model].tokenCount) return;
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
        typed(key, (current) => ({
          question: current.question + decoded.text,
          continuation: null,
          // A question that was empty had no joiner before it: the text joins the context directly, as it ran.
          ...(current.question === '' && promptOf(current).text !== '' ? { questionJoiner: '' } : {}),
        }));
      },
      normalizeToNfc: (key) => {
        endBurst(key);
        typed(key, (slot) => nfcCleanup(slot).parts);
      },
      tidyWhitespace: (key) => {
        endBurst(key);
        typed(key, (slot) => whitespaceCleanup(slot).parts);
      },
      setGeneration: (generation) => set({ generation }),
      duplicateAsB: () => {
        const a = get().slots.A;
        controllers.get('B')?.abort();
        const cards = a.context.cards.map((card) => ({ ...card, id: newCardId('card') }));
        replaceSlot('B', { ...emptySlot('B'), view: a.view, context: { ...a.context, cards }, questionJoiner: a.questionJoiner, question: a.question });
        pruneAttention();
        scheduleAutoRun('B');
      },
      tryWithoutCard: (cardId) => {
        const a = get().slots.A;
        if (isReadOnly(get(), 'A') || !a.context.cards.some((card) => card.id === cardId)) return;
        endBurst('A');
        controllers.get('B')?.abort();
        const without = deleteCard(a.context, cardId);
        const cards = without.cards.map((card) => ({ ...card, id: newCardId('card') }));
        replaceSlot('B', { ...emptySlot('B'), view: a.view, context: { ...without, cards }, questionJoiner: a.questionJoiner, question: a.question });
        set((state) => ({ inspector: { ...state.inspector, show: 'compare' } }));
        pruneAttention();
        if (needsAutoRun('A')) void runIfReady('A');
        void runIfReady('B');
      },
      copyCardToB: (cardId) => {
        const card = get().slots.A.context.cards.find((candidate) => candidate.id === cardId);
        if (card === undefined || get().slots.B === undefined) return;
        const copy = { id: newCardId('card'), lineageId: card.lineageId, text: card.text };
        typed('B', (slot) => ({ context: insertCard(slot.context, slot.context.cards.length, copy) }));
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
      setSwitchedOff: (next) => {
        const state = get();
        if (!canSwitch(state)) return;
        const entry = MODELS[state.model];
        const problem = switchedOffProblem(next, entry.layers, entry.heads);
        if (problem !== null) throw new Error(problem);
        const switchedOff = canonicalSwitchedOff(next);
        if (sameSwitchedOff(switchedOff, state.switchedOff)) return;
        set({ switchedOff });
        for (const key of ['A', 'B'] as const) if (needsAutoRun(key)) void analyzeSlot(key);
      },
      loadExample: async (id) => {
        const example = exampleById(id);
        const content = (key: SlotKey): SlotContent => ({
          context: exampleContext(example, key),
          questionJoiner: DEFAULT_JOINER,
          question: key === 'A' ? example.a.question : example.b.question,
          continuation: null,
        });
        endBurst('A');
        edit('A', () => content('A'));
        const b = get().slots.B;
        if (b === undefined) replaceSlot('B', { ...emptySlot('B'), ...content('B') });
        else {
          endBurst('B');
          edit('B', () => content('B'));
        }
        const { A, B } = get().slots;
        if (B === undefined) return;
        set((state) => ({
          loadedExample: { id, slots: { A: { lifecycleId: A.lifecycleId, revision: A.revision }, B: { lifecycleId: B.lifecycleId, revision: B.revision } } },
          inspector: { ...state.inspector, show: 'compare' },
        }));
        if (get().engine.loadedModel === get().model) await get().runBoth();
        else await showRecording(id);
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
  engine.onDeviceLost(() => deviceLost.current());
  return store;
}

/**
 * The help chat's description of the page (DESIGN.md section 14): what the visitor sees when they ask, written as
 * plain text for the bot. The page sends it with the visitor's newest question only.
 */

import { MAX_SEQUENCE_TOKENS } from '../engine/limits';
import { MODELS, VERSIONS } from '../engine/models';
import { isEverythingOn } from '../engine/switches';
import { exampleById } from '../examples/examples';
import { candidateRows, candidateUnion, resultSentence, sentenceText, takeaway } from '../state/compare';
import {
  canRunHere,
  canSwitchBits,
  correspondence,
  decodedContinuation,
  everythingOnOf,
  exampleCaption,
  everythingOnLens,
  focusOf,
  heldExample,
  isReadOnly,
  isShownRunOutdated,
  probabilitiesKey,
  runShares,
  shareNamer,
  shownAttentionRow,
  lensRead,
  lensWord,
  shownLens,
  shownRun,
  shownSelection,
  type Correspondence,
  type PageState,
  type SlotKey,
} from '../state/store';
import { fileSize, percent, plainWord, selectionLabel, switchedOffPhrase } from '../viz/format';

/** What the description needs that the page keeps outside its state. */
export interface PageView {
  /** Whether the results below the chance bars are open, from the model's "Look inside: attention" button. */
  readonly resultsOpen: boolean;
}

/** The most characters of one prompt's text the description keeps. */
export const MAX_PROMPT_CHARACTERS_DESCRIBED = 4_000;
/** The longest description the help chat's Worker accepts, in characters (Unicode code points). */
export const MAX_PAGE_DESCRIPTION_CHARACTERS = 12_000;
/** The most parts of a prompt a list of attention shares or token counts names; the rest are added up. */
const MAX_PARTS_LISTED = 8;

const TAB_NAMES = { tokens: 'Tokens', next: 'Next word', attention: 'Attention' } as const;

const CORRESPONDENCE_NOTES: Readonly<Record<Correspondence, string>> = {
  matched: 'the same in A and B',
  edited: "an edited version of the other prompt's card",
  'only-in-a': 'only in A',
  'only-in-b': 'only in B',
  ambiguous: 'in a prompt more than once, so not matched',
};

const quoted = (text: string) => JSON.stringify(text);
const characters = (text: string) => [...text];

/** The parts switched off, whole layers first: "Switched off: layer 11 (the whole layer); layer 10, head 7." */
/** The chosen version's bits per weight, and what the bits switch offers (DESIGN.md section 14). */
function bitsLine(state: PageState): string {
  const model = MODELS[state.model];
  const original = MODELS[model.family];
  const others = VERSIONS[model.family].filter((key) => key !== state.model).map((key) => MODELS[key].bits);
  const switchText = canSwitchBits(state) ? 'The bits switch in the model' : 'The bits switch in the model, dimmed until the model runs live,';
  const offer = `${switchText} loads ${others.join(' or ')} bits per weight.`;
  if (model.key === original.key) return `Bits per weight: ${model.bits}, the original weights. ${offer}`;
  return `Bits per weight: ${model.bits}, the original's ${original.bits}-bit weights rounded in groups of 32 numbers that share one scale, with nothing trained again. ${offer}`;
}

function switchedOffLines(state: PageState): string[] {
  const { heads, layers } = state.switchedOff;
  if (isEverythingOn(state.switchedOff)) return [];
  const parts = [...layers.map((layer) => `layer ${layer} (the whole layer)`), ...heads.map((head) => selectionLabel(head).replace(/^L/, 'l'))];
  return [`Switched off: ${parts.join('; ')}. Both prompts run with these parts off.`];
}

/** Each next token's chance with every switch on, for a run with parts off; null when it had every part on or they haven't arrived. */
function everythingOnChances(state: PageState, key: SlotKey): ReadonlyMap<number, number> | null {
  const twin = everythingOnOf(state, key);
  const entry = twin === null ? undefined : state.fetched.probabilities[probabilitiesKey(twin.runId, twin.ids)];
  return entry?.status === 'ready' ? new Map(entry.result.items.map((item) => [item.id, item.p])) : null;
}

/** The prompts the page shows: both in A vs B, otherwise the one chosen. */
function shownKeys(state: PageState): SlotKey[] {
  const { show } = state.inspector;
  if (show === 'compare') return state.slots.B === undefined ? ['A'] : ['A', 'B'];
  return [show];
}

function runningLine(state: PageState): string {
  const model = MODELS[state.model];
  const { engine } = state;
  if (!canRunHere(state, state.model)) return `Running: no. ${model.label} needs WebGPU, which this browser doesn't offer, so the page shows recorded results.`;
  if (engine.loadedModel === state.model) return `Running: live in this browser, on ${engine.status?.backend === 'wasm' ? 'the CPU' : 'WebGPU'}.`;
  if (engine.loadError?.model === state.model) return `Running: no. Loading the model failed: ${engine.loadError.message}`;
  if (engine.waitingForClick === state.model) {
    return `Running: not yet. The model isn't downloaded in this browser; the page waits for the visitor to click "Run it live in your browser (${fileSize(model.fileBytes)}, once)".`;
  }
  if (engine.loadingModel === state.model) {
    const { status } = engine;
    if (status?.state === 'downloading' && status.receivedBytes !== null && status.totalBytes !== null) {
      return `Running: not yet. Downloading the model: ${fileSize(status.receivedBytes)} of ${fileSize(status.totalBytes)}.`;
    }
    return 'Running: not yet. Loading the model.';
  }
  if (engine.webGpu === null) return 'Running: not yet. The page is checking whether this browser offers WebGPU.';
  return 'Running: not yet.';
}

function showingLine(state: PageState): string {
  const keys = shownKeys(state);
  if (keys.length === 2) return 'Showing: A vs B.';
  return `Showing: prompt ${keys[0] ?? 'A'}${state.slots.B === undefined ? '; there is no prompt B' : ''}.`;
}

function exampleLine(state: PageState): string {
  const held = heldExample(state);
  if (held !== null) return `Example: ${exampleById(held).title}, as loaded.`;
  if (state.loadedExample !== null) return `Example: none now; the prompts started as the ${exampleById(state.loadedExample.id).title} example and were edited.`;
  return 'Example: none; the visitor wrote these prompts.';
}

/** The lines, cut so that they hold at most budget characters with their line breaks. */
function withinBudget(lines: readonly string[], budget: number): string[] {
  const kept: string[] = [];
  let used = 0;
  for (const line of lines) {
    const length = characters(line).length + 1;
    if (used + length <= budget) {
      kept.push(line);
      used += length;
      continue;
    }
    const room = budget - used - 2;
    if (room > 0) kept.push(`${characters(line).slice(0, room).join('')}…`);
    kept.push('- The rest of this prompt is left out of this description.');
    break;
  }
  return kept;
}

/** Up to MAX_PARTS_LISTED named values, the largest first, then the rest added up. */
function listParts(parts: readonly { readonly name: string; readonly value: number }[], format: (value: number) => string, restName: string): string {
  const sorted = parts.toSorted((first, second) => second.value - first.value);
  const listed = sorted.slice(0, MAX_PARTS_LISTED).map((part) => `${part.name} ${format(part.value)}`);
  const rest = sorted.slice(MAX_PARTS_LISTED);
  if (rest.length > 0) listed.push(`${restName} ${format(rest.reduce((sum, part) => sum + part.value, 0))}`);
  return listed.join(', ');
}

function promptLines(state: PageState, key: SlotKey, view: PageView): string[] {
  const slot = state.slots[key];
  if (slot === undefined) return [`Prompt ${key}: none.`];
  const caption = exampleCaption(state, key);
  const matches = correspondence(state.slots);
  const text = slot.context.cards.map((card, index) => {
    const match = matches.get(card.id);
    return `- Card ${index + 1}${match === undefined ? '' : `, ${CORRESPONDENCE_NOTES[match]}`}: ${quoted(card.text)}`;
  });
  if (slot.context.cards.length === 0) text.push('- No cards.');
  text.push(`- Sentence to finish: ${quoted(slot.question)}`);
  const generated = decodedContinuation(state, key);
  if (generated !== null) text.push(`- Generated after it: ${quoted(generated.text)}${generated.pendingBytes === '' ? '' : ', and its last character is not finished'}`);

  const lines = [`Prompt ${key}${caption === null ? '' : ` (${caption})`}:`, ...withinBudget(text, MAX_PROMPT_CHARACTERS_DESCRIBED)];
  const run = shownRun(state, key);
  if (run === null) {
    lines.push('- Result: none yet.');
  } else {
    const kind = run.recorded !== undefined ? `a recording made on ${run.recorded.on}, shown with dotted answer boxes` : run.past === true ? 'a past result from before the GPU was reset' : 'live';
    const switchedOff = run.identity.switchedOff;
    const off = switchedOff === undefined || isEverythingOn(switchedOff) ? '' : `, with ${switchedOffPhrase(switchedOff)} switched off`;
    lines.push(`- Result: ${kind}${off}${isShownRunOutdated(state, key) ? '; faded, because the prompt changed after this run' : ''}.`);
    lines.push(`- Tokens: ${run.result.limit.used}, of a limit of ${MAX_SEQUENCE_TOKENS}.`);
    const count = view.resultsOpen && state.inspector.tab === 'next' ? 10 : 5;
    const before = everythingOnChances(state, key);
    const top = run.result.next.top.slice(0, count).map((token) => {
      const was = before?.get(token.id);
      return `${plainWord(token.piece)} ${percent(token.p)}${was === undefined ? '' : ` (${percent(was)} with everything on)`}`;
    });
    lines.push(`- The ${count} likeliest next tokens: ${top.join(', ')}.`);
    const formerTop = run.result.everythingOn?.next.top[0];
    if (formerTop !== undefined && !run.result.next.top.slice(0, count).some((token) => token.id === formerTop.id)) {
      const now = state.fetched.probabilities[probabilitiesKey(run.runId, [formerTop.id])];
      const nowText = now?.status === 'ready' && now.result.items[0] !== undefined ? `, and ${percent(now.result.items[0].p)} now` : '';
      lines.push(`- With everything on, the top guess was ${plainWord(formerTop.piece)}, ${percent(formerTop.p)}${nowText}.`);
    }
  }
  if (isReadOnly(state, key)) lines.push("- Read-only: this browser can't run the model, so the recorded example can't be edited.");
  if (slot.error !== null) lines.push(`- Problem: ${slot.error.message}`);
  return lines;
}

/** The result sentence above the prompts, as the page writes it. */
function resultSentenceLines(state: PageState): string[] {
  const a = shownRun(state, 'A');
  const b = shownRun(state, 'B');
  if (a === null || b === null || a.identity.model !== b.identity.model) return [];
  const ids = candidateUnion(a.result.next.top, b.result.next.top);
  const entryA = state.fetched.probabilities[probabilitiesKey(a.runId, ids)];
  const entryB = state.fetched.probabilities[probabilitiesKey(b.runId, ids)];
  if (entryA?.status === 'failed' || entryB?.status === 'failed') return ["Result sentence: not shown; the page couldn't read the chances to compare A and B."];
  if (entryA?.status !== 'ready' || entryB?.status !== 'ready') return ['Result sentence: not shown yet; its chances are loading.'];
  const summary = takeaway(candidateRows(ids, entryA.result, entryB.result));
  if (summary === null) return [];
  const faded = isShownRunOutdated(state, 'A') || isShownRunOutdated(state, 'B');
  return [`Result sentence${faded ? ', faded because a prompt changed after its run' : ''}: ${sentenceText(resultSentence(summary))}`];
}

function tokenCountLines(state: PageState, key: SlotKey): string[] {
  const run = shownRun(state, key);
  if (run === null) return [];
  const name = shareNamer(run);
  const counts = new Map<string, number>();
  for (const token of run.result.tokens) counts.set(name(token), (counts.get(name(token)) ?? 0) + 1);
  const parts = [...counts].map(([part, count]) => ({ name: part, value: count }));
  return [`Prompt ${key}'s tokens by part: ${listParts(parts, String, 'the other parts')}.`];
}

function attentionLines(state: PageState, key: SlotKey): string[] {
  const run = shownRun(state, key);
  const focus = focusOf(state, key);
  if (run === null || focus === null) return [`Prompt ${key}: no result, so no attention to show.`];
  const how = focus.previewing ? 'the token under the pointer' : focus.chosen ? 'chosen by the visitor' : 'the last prompt token';
  const lines = [`Prompt ${key}'s focus token: ${quoted(run.result.tokens[focus.position]?.piece ?? '')} at position ${focus.position}, ${how}.`];
  const entry = shownAttentionRow(state, key);
  if (entry === null || entry.status === 'loading') return [...lines, `Prompt ${key}'s attention shares: loading.`];
  if (entry.status === 'failed') return [...lines, `Prompt ${key}'s attention shares: not shown. ${entry.message}`];
  const name = shareNamer(run);
  const parts = runShares(entry.result.row, run).map((share) => ({ name: name(share), value: share.share }));
  return [...lines, `Prompt ${key}'s attention from the focus token, by part of the prompt: ${listParts(parts, percent, 'the other parts')}.`];
}

/** The slot's logit lens at its focus token, as the Attention tab shows it beside the head pictures (DESIGN.md section 14). */
function lensLines(state: PageState, key: SlotKey): string[] {
  const run = shownRun(state, key);
  const read = lensRead(state, key);
  if (run === null || read === null) return [];
  const token = quoted(run.result.tokens[read.position]?.piece ?? '');
  const entry = shownLens(state, key);
  if (entry === null || entry.status === 'loading') return [`Prompt ${key}'s logit lens at ${token}: loading.`];
  if (entry.status === 'failed') return [`Prompt ${key}'s logit lens at ${token}: not shown. ${entry.message}`];
  const lens = entry.result;
  const twin = everythingOnLens(state, key);
  const before = twin?.status === 'ready' ? twin.result : null;
  const rowName = (row: number) => (row === 0 ? 'before any layer' : `after layer ${row - 1}`);
  const guess = (from: typeof lens, row: number) => {
    const top = from.rows[row]?.top[0];
    return top === undefined ? 'nothing' : `${quoted(top.piece)} ${percent(top.p)}`;
  };
  const guesses = lens.rows.map((_, row) => {
    const now = guess(lens, row);
    const earlier = before === null ? now : guess(before, row);
    return `${rowName(row)} ${now}${earlier === now ? '' : ` (with everything on: ${earlier})`}`;
  });
  const lines = [`Prompt ${key}'s logit lens at ${token}, the top guess if the model stopped there: ${guesses.join('; ')}.`];
  const word = lensWord(state, key);
  const chances = word === null ? undefined : lens.tokens.find((each) => each.id === word.id)?.p;
  if (word !== null && chances !== undefined) {
    lines.push(`The lens chart's word ${quoted(word.piece)} in prompt ${key}: ${chances.map((p, row) => `${rowName(row)} ${percent(p)}`).join(', ')}.`);
  }
  return lines;
}

/** The results below the chance bars: closed, or the open tab with what it shows. */
function resultsLines(state: PageState, view: PageView): string[] {
  if (!view.resultsOpen) return ['Results below the chance bars: closed; the model\'s "Look inside: attention" button opens them.'];
  const { tab } = state.inspector;
  const lines = [`Results below the chance bars: open, on the ${TAB_NAMES[tab]} tab.`];
  if (tab === 'tokens') for (const key of shownKeys(state)) lines.push(...tokenCountLines(state, key));
  if (tab === 'attention') {
    const model = MODELS[state.model];
    const selection = shownSelection(state);
    const pointed = state.inspector.previewSelection === null ? '' : `, which the visitor is pointing at; the head they chose is ${selectionLabel(state.inspector.selection)}`;
    lines.push(`Head: ${selectionLabel(selection)}, one of ${model.layers * model.heads}${pointed}.`);
    const keys = shownKeys(state);
    if (keys.length === 2) lines.push("In A vs B, the page shows this attention as lines in each prompt's reading view, without share bars.");
    for (const key of keys) lines.push(...attentionLines(state, key));
    lines.push('Beside the head pictures, the logit lens: what the model would guess if it stopped after each layer, at the focus token; a readout, not a cause.');
    for (const key of keys) lines.push(...lensLines(state, key));
  }
  return lines;
}

/** The page as the help chat's bot reads it, at most MAX_PAGE_DESCRIPTION_CHARACTERS long. */
export function describePage(state: PageState, view: PageView): string {
  const model = MODELS[state.model];
  const lines = [
    `Model: ${MODELS[model.family].label}, ${model.layers} layers with ${model.heads} attention heads each.`,
    bitsLine(state),
    ...switchedOffLines(state),
    runningLine(state),
    showingLine(state),
    exampleLine(state),
    '',
    ...resultSentenceLines(state),
    '',
    ...promptLines(state, 'A', view),
    '',
    ...promptLines(state, 'B', view),
    '',
    ...resultsLines(state, view),
  ];
  const text = lines.join('\n').replace(/\n{3,}/g, '\n\n');
  const all = characters(text);
  return all.length <= MAX_PAGE_DESCRIPTION_CHARACTERS ? text : `${all.slice(0, MAX_PAGE_DESCRIPTION_CHARACTERS - 1).join('')}…`;
}

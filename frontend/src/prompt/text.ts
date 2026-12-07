/** The prompt as cards, joiners and a question; the exact text is the contract (DESIGN.md section 4). */

import type { Segment } from '../engine/ownership';

export interface Card {
  /** Unique per card instance. */
  readonly id: string;
  /** Shared with the card it was duplicated or copied from (DESIGN.md section 8). */
  readonly lineageId: string;
  /** Exact text. */
  readonly text: string;
}

export interface Context {
  /** Whitespace before the first card, exact. */
  readonly lead: string;
  readonly cards: readonly Card[];
  /** joiners[i] sits between cards[i] and cards[i + 1], exact. */
  readonly joiners: readonly string[];
  /** Whitespace after the last card, exact. */
  readonly tail: string;
}

/** The parts of a context before cards get IDs. */
export interface ParsedContext {
  readonly lead: string;
  readonly cardTexts: readonly string[];
  readonly joiners: readonly string[];
  readonly tail: string;
}

export interface PromptParts {
  readonly context: Context;
  /** Between the context and the question. */
  readonly questionJoiner: string;
  readonly question: string;
}

export interface AssembledPrompt {
  readonly text: string;
  /** The prompt's parts as code-point ranges, without empty ones. */
  readonly segments: readonly Segment[];
}

/** A newline, then any lines holding only spaces or tabs, then a newline (DESIGN.md section 4.3). */
export const PARAGRAPH_BREAK = /\n[ \t]*\n(?:[ \t]*\n)*/;
/** Splits text into pieces and the breaks between them, in order: piece, break, piece, … */
const PIECES_AND_BREAKS = new RegExp(`(${PARAGRAPH_BREAK.source})`);
/** The joiner for new cards and new prompts: a blank line. */
export const DEFAULT_JOINER = '\n\n';

export const EMPTY_CONTEXT: Context = { lead: '', cards: [], joiners: [], tail: '' };

const VISIBLE = /\S/;

/** The number of code points, the unit of the engine's offsets (DESIGN.md section 5). */
export function codePointLength(text: string): number {
  return [...text].length;
}

/**
 * Splits context text at paragraph breaks and keeps each break as a joiner. Whitespace-only text before the
 * first card goes to the lead and after the last card to the tail; text with no visible character is all lead.
 */
export function parse(text: string): ParsedContext {
  const parts = text.split(PIECES_AND_BREAKS);
  const visiblePieces = parts.flatMap((part, index) => (index % 2 === 0 && VISIBLE.test(part) ? [index] : []));
  const first = visiblePieces[0];
  const last = visiblePieces.at(-1);
  if (first === undefined || last === undefined) return { lead: text, cardTexts: [], joiners: [], tail: '' };
  const inner = parts.slice(first, last + 1);
  return {
    lead: parts.slice(0, first).join(''),
    cardTexts: inner.filter((_, index) => index % 2 === 0),
    joiners: inner.filter((_, index) => index % 2 === 1),
    tail: parts.slice(last + 1).join(''),
  };
}

/** The context's exact text: lead, cards with their joiners, tail. */
export function serialize(context: Pick<Context, 'lead' | 'joiners' | 'tail'> & { readonly cards: readonly { readonly text: string }[] }): string {
  let text = context.lead;
  context.cards.forEach((card, index) => {
    text += card.text + (index < context.cards.length - 1 ? (context.joiners[index] ?? '') : '');
  });
  return text + context.tail;
}

/**
 * Gives new card texts IDs and lineage from the old cards (DESIGN.md section 4.3): exact text first, so moved
 * paragraphs keep their IDs; then the same index, so a paragraph edited in place keeps its ID; otherwise new ones.
 */
export function reconcile(oldCards: readonly Card[], newTexts: readonly string[], newId: (kind: 'card' | 'lineage') => string): Card[] {
  const used = new Set<number>();
  const matched: Array<Card | null> = newTexts.map(() => null);
  newTexts.forEach((text, index) => {
    const oldIndex = oldCards.findIndex((card, candidate) => !used.has(candidate) && card.text === text);
    if (oldIndex === -1) return;
    used.add(oldIndex);
    matched[index] = oldCards[oldIndex] as Card;
  });
  newTexts.forEach((text, index) => {
    const old = oldCards[index];
    if (matched[index] !== null || old === undefined || used.has(index)) return;
    used.add(index);
    matched[index] = { id: old.id, lineageId: old.lineageId, text };
  });
  return newTexts.map((text, index) => matched[index] ?? { id: newId('card'), lineageId: newId('lineage'), text });
}

/** A context from text, keeping the old context's card IDs where reconcile matches them. */
export function contextFromText(text: string, old: Context, newId: (kind: 'card' | 'lineage') => string): Context {
  const parsed = parse(text);
  return { lead: parsed.lead, cards: reconcile(old.cards, parsed.cardTexts, newId), joiners: parsed.joiners, tail: parsed.tail };
}

/**
 * The exact prompt and its segments: the context, then the question joiner and the question when both the
 * context and the question are non-empty; otherwise whichever has text, alone (DESIGN.md section 4.2).
 */
export function assemble(parts: PromptParts): AssembledPrompt {
  const { context, questionJoiner, question } = parts;
  const segments: Segment[] = [];
  let position = 0;
  const add = (segment: Omit<Segment, 'start' | 'end'>, text: string) => {
    const length = codePointLength(text);
    if (length > 0) segments.push({ ...segment, start: position, end: position + length });
    position += length;
  };
  add({ kind: 'lead' }, context.lead);
  context.cards.forEach((card, index) => {
    add({ kind: 'card', cardId: card.id, lineageId: card.lineageId }, card.text);
    if (index < context.cards.length - 1) add({ kind: 'joiner' }, context.joiners[index] ?? '');
  });
  add({ kind: 'tail' }, context.tail);
  const contextText = serialize(context);
  const joined = contextText !== '' && question !== '';
  if (joined) add({ kind: 'question-joiner' }, questionJoiner);
  add({ kind: 'question' }, question);
  return { text: contextText + (joined ? questionJoiner : '') + question, segments };
}

/**
 * Splits a card at the paragraph breaks typed into it, so its text becomes several cards with those breaks as
 * joiners and the prompt does not change (DESIGN.md section 4.4). The first part keeps the card's ID and lineage.
 * A break at the very start or end of the card joins the neighboring joiner, or the lead or tail.
 */
export function splitCard(context: Context, cardId: string, newId: (kind: 'card' | 'lineage') => string): Context {
  const index = context.cards.findIndex((card) => card.id === cardId);
  const card = context.cards[index];
  if (card === undefined) return context;
  const parts = card.text.split(PIECES_AND_BREAKS);
  if (parts.length === 1) return context;

  let before = '';
  let after = '';
  if (parts[0] === '') {
    before = (parts[0] ?? '') + (parts[1] ?? '');
    parts.splice(0, 2);
  }
  if (parts.length > 1 && parts.at(-1) === '') {
    after = (parts.at(-2) ?? '') + (parts.at(-1) ?? '');
    parts.splice(-2, 2);
  }
  const texts = parts.filter((_, partIndex) => partIndex % 2 === 0);
  const breaks = parts.filter((_, partIndex) => partIndex % 2 === 1);
  const pieces = texts.map((text, pieceIndex): Card =>
    pieceIndex === 0 ? { ...card, text } : { id: newId('card'), lineageId: newId('lineage'), text },
  );

  const cards = [...context.cards.slice(0, index), ...pieces, ...context.cards.slice(index + 1)];
  const joiners = [...context.joiners];
  let lead = context.lead;
  let tail = context.tail;
  if (before !== '') {
    if (index === 0) lead += before;
    else joiners[index - 1] = (joiners[index - 1] ?? '') + before;
  }
  if (after !== '') {
    if (index === context.cards.length - 1) tail = after + tail;
    else joiners[index] = after + (joiners[index] ?? '');
  }
  joiners.splice(index, 0, ...breaks);
  return { lead, cards, joiners, tail };
}

/**
 * Removes a card that has no text and keeps the prompt as it is: the whitespace on its two sides joins up, into one
 * joiner, or into the lead or tail at either end (DESIGN.md section 4.4). A card with text is left as it is.
 */
export function removeEmptyCard(context: Context, cardId: string): Context {
  const index = context.cards.findIndex((card) => card.id === cardId);
  if (index === -1 || context.cards[index]?.text !== '') return context;
  const last = context.cards.length - 1;
  const cards = context.cards.filter((card) => card.id !== cardId);
  const joiners = [...context.joiners];
  let { lead, tail } = context;
  if (last === 0) {
    lead += tail;
    tail = '';
  } else if (index === 0) {
    lead += joiners.shift() ?? '';
  } else if (index === last) {
    tail = (joiners.pop() ?? '') + tail;
  } else {
    joiners.splice(index - 1, 2, (joiners[index - 1] ?? '') + (joiners[index] ?? ''));
  }
  return { lead, cards, joiners, tail };
}

/** Removes a card and the joiner after it, or before it for the last card (DESIGN.md section 4.4). */
export function deleteCard(context: Context, cardId: string): Context {
  const index = context.cards.findIndex((card) => card.id === cardId);
  if (index === -1) return context;
  const joiners = [...context.joiners];
  if (joiners.length > 0) joiners.splice(index < context.cards.length - 1 ? index : index - 1, 1);
  return { ...context, cards: context.cards.filter((card) => card.id !== cardId), joiners };
}

/**
 * Inserts a card at a position, joined with the default joiner (DESIGN.md section 4.4): after the card before it
 * when it goes last, otherwise before the card it pushes down.
 */
export function insertCard(context: Context, index: number, card: Card): Context {
  const position = Math.max(0, Math.min(index, context.cards.length));
  const cards = [...context.cards];
  cards.splice(position, 0, card);
  const joiners = [...context.joiners];
  if (context.cards.length > 0) joiners.splice(position === context.cards.length ? joiners.length : position, 0, DEFAULT_JOINER);
  return { ...context, cards, joiners };
}

/** Moves a card to another position; joiners stay in their gaps (DESIGN.md section 4.4). */
export function moveCard(context: Context, fromIndex: number, toIndex: number): Context {
  const cards = [...context.cards];
  const [card] = cards.splice(fromIndex, 1);
  if (card === undefined || toIndex < 0 || toIndex > cards.length) return context;
  cards.splice(toIndex, 0, card);
  return { ...context, cards };
}

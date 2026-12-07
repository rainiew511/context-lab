import { describe, expect, it } from 'vitest';
import {
  EMPTY_CONTEXT,
  PARAGRAPH_BREAK,
  assemble,
  codePointLength,
  contextFromText,
  deleteCard,
  insertCard,
  moveCard,
  parse,
  reconcile,
  removeEmptyCard,
  serialize,
  splitCard,
  type Card,
  type Context,
} from './text';

/** A seeded random number generator (mulberry32), so every run tests the same strings. */
function randomNumbers(seed: number): () => number {
  let state = seed;
  return () => {
    state = (state + 0x6d2b79f5) | 0;
    let value = Math.imul(state ^ (state >>> 15), 1 | state);
    value = (value + Math.imul(value ^ (value >>> 7), 61 | value)) ^ value;
    return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
  };
}

/** Pieces of text weighted toward the whitespace that decides cards, joiners, lead and tail. */
const PIECES = ['a', 'Bc', ' ', ' ', '\t', '\n', '\n', '\n\n', '\r\n', ' ', '你好', 'é', '👨‍👩‍👧', '🇫🇷', '.', '<|endoftext|>'];

function randomText(random: () => number): string {
  let text = '';
  const length = Math.floor(random() * 24);
  for (let index = 0; index < length; index++) text += PIECES[Math.floor(random() * PIECES.length)];
  return text;
}

/** New IDs that can't be mistaken for the c1, l1 of the cards below. */
function ids() {
  let count = 0;
  return (kind: 'card' | 'lineage') => `new-${kind}-${++count}`;
}

function cards(...texts: string[]): Card[] {
  return texts.map((text, index) => ({ id: `c${index + 1}`, lineageId: `l${index + 1}`, text }));
}

const WHOLE_BREAK = new RegExp(`^${PARAGRAPH_BREAK.source}$`);

describe('parse and serialize (DESIGN.md section 4.3)', () => {
  it('split at paragraph breaks and keep each break exactly as a joiner', () => {
    expect(parse('One.\n\nTwo.\n \t\n\nThree.')).toEqual({ lead: '', cardTexts: ['One.', 'Two.', 'Three.'], joiners: ['\n\n', '\n \t\n\n'], tail: '' });
  });

  it('keep single newlines and Windows line breaks inside a card', () => {
    expect(parse('Line one\nLine two\r\n\r\nstill one card').cardTexts).toEqual(['Line one\nLine two\r\n\r\nstill one card']);
  });

  it('put whitespace before the first card in the lead and after the last in the tail', () => {
    expect(parse('  \n\nLead and tail.\n\n  ')).toEqual({ lead: '  \n\n', cardTexts: ['Lead and tail.'], joiners: [], tail: '\n\n  ' });
    expect(parse(' \n\n\t')).toEqual({ lead: ' \n\n\t', cardTexts: [], joiners: [], tail: '' });
    expect(parse('')).toEqual({ lead: '', cardTexts: [], joiners: [], tail: '' });
  });

  it('give back the exact text for thousands of random strings, with cards that hold no paragraph break', () => {
    const random = randomNumbers(20261203);
    for (let sample = 0; sample < 5000; sample++) {
      const text = randomText(random);
      const context = contextFromText(text, EMPTY_CONTEXT, ids());
      expect(serialize(context), JSON.stringify(text)).toBe(text);
      for (const card of context.cards) expect(PARAGRAPH_BREAK.test(card.text), JSON.stringify(card.text)).toBe(false);
      for (const joiner of context.joiners) expect(WHOLE_BREAK.test(joiner), JSON.stringify(joiner)).toBe(true);
      expect(context.joiners).toHaveLength(Math.max(0, context.cards.length - 1));
      expect(/^\s*$/.test(context.lead) && /^\s*$/.test(context.tail)).toBe(true);
    }
  });
});

describe('reconcile (DESIGN.md section 4.3)', () => {
  const old = cards('Alpha.', 'Beta.', 'Gamma.');

  it('keeps IDs of moved paragraphs by their exact text', () => {
    expect(reconcile(old, ['Gamma.', 'Alpha.', 'Beta.'], ids()).map((card) => card.id)).toEqual(['c3', 'c1', 'c2']);
  });

  it('keeps the ID of a paragraph edited in place, and gives a new paragraph a new ID and lineage', () => {
    expect(reconcile(old, ['Alpha.', 'Beta, edited.', 'Gamma.', 'Delta.'], ids())).toEqual([
      { id: 'c1', lineageId: 'l1', text: 'Alpha.' },
      { id: 'c2', lineageId: 'l2', text: 'Beta, edited.' },
      { id: 'c3', lineageId: 'l3', text: 'Gamma.' },
      { id: 'new-card-1', lineageId: 'new-lineage-2', text: 'Delta.' },
    ]);
  });

  it('matches repeated identical paragraphs in order', () => {
    const repeated = cards('Same.', 'Same.');
    expect(reconcile(repeated, ['Same.', 'Same.'], ids()).map((card) => card.id)).toEqual(['c1', 'c2']);
  });
});

describe('assemble (DESIGN.md section 4.2)', () => {
  const context: Context = { lead: '', cards: cards('Card one.', 'Card 👨‍👩‍👧 two.'), joiners: ['\n\n'], tail: '' };

  it('joins context and question with the question joiner only when both have text', () => {
    expect(assemble({ context, questionJoiner: '\n\n', question: 'Why?' }).text).toBe('Card one.\n\nCard 👨‍👩‍👧 two.\n\nWhy?');
    expect(assemble({ context: EMPTY_CONTEXT, questionJoiner: '\n\n', question: 'Why?' }).text).toBe('Why?');
    expect(assemble({ context, questionJoiner: '\n\n', question: '' }).text).toBe('Card one.\n\nCard 👨‍👩‍👧 two.');
    expect(assemble({ context: EMPTY_CONTEXT, questionJoiner: '\n\n', question: '' }).text).toBe('');
  });

  it('gives segments in code points that cover the prompt in order, with card and lineage IDs', () => {
    const assembled = assemble({ context, questionJoiner: '\n\n', question: 'Why?' });
    expect(assembled.segments).toEqual([
      { kind: 'card', cardId: 'c1', lineageId: 'l1', start: 0, end: 9 },
      { kind: 'joiner', start: 9, end: 11 },
      { kind: 'card', cardId: 'c2', lineageId: 'l2', start: 11, end: 26 },
      { kind: 'question-joiner', start: 26, end: 28 },
      { kind: 'question', start: 28, end: 32 },
    ]);
    expect(assembled.segments.at(-1)?.end).toBe(codePointLength(assembled.text));
  });
});

describe('card edits (DESIGN.md section 4.4)', () => {
  const context: Context = { lead: '', cards: cards('One.', 'Two.', 'Three.'), joiners: ['\n\n', '\n'], tail: '\n' };

  it('splits a card at a typed paragraph break without changing the prompt; the first part keeps the ID', () => {
    const typed = { ...context, cards: context.cards.map((card) => (card.id === 'c2' ? { ...card, text: 'Two.\n\nTwo and a half.' } : card)) };
    const split = splitCard(typed, 'c2', ids());
    expect(serialize(split)).toBe(serialize(typed));
    expect(split.cards.map((card) => card.text)).toEqual(['One.', 'Two.', 'Two and a half.', 'Three.']);
    expect(split.cards[1]?.id).toBe('c2');
    expect(split.joiners).toEqual(['\n\n', '\n\n', '\n']);
  });

  it('moves a break typed at the start or end of a card into the neighboring joiner, lead or tail', () => {
    const atEdges: Context = { ...context, cards: context.cards.map((card) => ({ ...card, text: `\n\n${card.text}\n\n` })) };
    let split = atEdges;
    for (const card of atEdges.cards) split = splitCard(split, card.id, ids());
    expect(serialize(split)).toBe(serialize(atEdges));
    expect(split.cards.map((card) => card.text)).toEqual(['One.', 'Two.', 'Three.']);
    expect(split.lead).toBe('\n\n');
    expect(split.tail).toBe('\n\n\n');
  });

  it('keeps the prompt for random typed text in a card', () => {
    const random = randomNumbers(4);
    for (let sample = 0; sample < 2000; sample++) {
      const typed = { ...context, cards: context.cards.map((card) => (card.id === 'c2' ? { ...card, text: randomText(random) } : card)) };
      expect(serialize(splitCard(typed, 'c2', ids()))).toBe(serialize(typed));
    }
  });

  it('deletes a card with the joiner after it, or before it for the last card', () => {
    expect(serialize(deleteCard(context, 'c1'))).toBe('Two.\nThree.\n');
    expect(serialize(deleteCard(context, 'c2'))).toBe('One.\n\nThree.\n');
    expect(serialize(deleteCard(context, 'c3'))).toBe('One.\n\nTwo.\n');
  });

  it('removes an empty card and joins the whitespace on its two sides, so the prompt stays as it is', () => {
    const withEmpty = (index: number): Context => ({ ...context, cards: context.cards.map((card, position) => (position === index ? { ...card, text: '' } : card)) });
    for (const index of [0, 1, 2]) {
      const empty = withEmpty(index);
      const removed = removeEmptyCard(empty, `c${index + 1}`);
      expect(serialize(removed)).toBe(serialize(empty));
      expect(removed.cards).toHaveLength(2);
      expect(removed.joiners).toHaveLength(1);
    }
    expect(removeEmptyCard(withEmpty(1), 'c2').joiners).toEqual(['\n\n\n']);
    expect(removeEmptyCard(context, 'c2')).toBe(context);
    const only: Context = { lead: '\n\n', cards: cards(''), joiners: [], tail: '\n' };
    expect(removeEmptyCard(only, 'c1')).toEqual({ lead: '\n\n\n', cards: [], joiners: [], tail: '' });
  });

  it('moves a card while the joiners stay in their gaps', () => {
    expect(serialize(moveCard(context, 2, 0))).toBe('Three.\n\nOne.\nTwo.\n');
  });

  it('inserts a card with a blank line next to it, and none when it is the only card', () => {
    const card = { id: 'c9', lineageId: 'l9', text: 'New.' };
    expect(serialize(insertCard(context, 3, card))).toBe('One.\n\nTwo.\nThree.\n\nNew.\n');
    expect(serialize(insertCard(context, 0, card))).toBe('New.\n\nOne.\n\nTwo.\nThree.\n');
    expect(serialize(insertCard(context, 1, card))).toBe('One.\n\nNew.\n\nTwo.\nThree.\n');
    expect(insertCard(EMPTY_CONTEXT, 0, card)).toEqual({ lead: '', cards: [card], joiners: [], tail: '' });
  });
});

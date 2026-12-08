import { describe, expect, it } from 'vitest';
import { nfcCleanup, whitespaceCleanup } from './cleanup';
import { assemble, type PromptParts } from './text';

function parts(cardTexts: readonly string[], question: string, joiners: readonly string[] = cardTexts.slice(1).map(() => '\n\n')): PromptParts {
  return {
    context: { lead: '', cards: cardTexts.map((text, index) => ({ id: `c${index + 1}`, lineageId: `l${index + 1}`, text })), joiners, tail: '' },
    questionJoiner: '\n\n',
    question,
  };
}

describe('nfcCleanup (DESIGN.md section 4.1)', () => {
  it('joins a letter and a separate accent mark, and says where', () => {
    const cleanup = nfcCleanup(parts(['Café au lait, café noir.'], 'Un café'));
    expect(assemble(cleanup.parts).text).toBe('Café au lait, café noir.\n\nUn café');
    expect(cleanup.changes).toEqual(['Card 1: e + ◌́ becomes é, 2 times', 'Question: e + ◌́ becomes é']);
    expect(cleanup.parts.context.cards[0]?.id).toBe('c1');
  });

  it('changes nothing in text that is already NFC', () => {
    expect(nfcCleanup(parts(['Café au lait.'], 'Un café')).changes).toEqual([]);
  });

  /** The parts with the question right after the context, with no joiner. */
  const joinedDirectly = (cardTexts: readonly string[], question: string): PromptParts => ({ ...parts(cardTexts, question), questionJoiner: '' });

  it('moves a mark at the start of a part to the end of the part before when they join, so the whole prompt is NFC', () => {
    const cleanup = nfcCleanup(joinedDirectly(['Un cafe'], '\u0301 noir'));
    const text = assemble(cleanup.parts).text;
    expect(text).toBe('Un café noir');
    expect(text.normalize('NFC')).toBe(text);
    expect(cleanup.parts.context.cards[0]?.text).toBe('Un café');
    expect(cleanup.parts.question).toBe(' noir');
    expect(cleanup.changes).toEqual(['Question: ◌́ at its start moves to the end of card 1', 'Card 1: e + ◌́ becomes é']);
  });

  it('moves a Hangul vowel that joins the consonant before it in another part', () => {
    const cleanup = nfcCleanup(joinedDirectly(['\u1100'], '\u1161'));
    const text = assemble(cleanup.parts).text;
    expect(text).toBe('\uAC00');
    expect(text.normalize('NFC')).toBe(text);
    expect(cleanup.changes).toEqual(['Question: \u1161 at its start moves to the end of card 1', 'Card 1: some characters join']);
  });

  it('leaves a mark at the start of a part in place when it joins nothing', () => {
    const cleanup = nfcCleanup(joinedDirectly(['Box'], '\u0301 noir'));
    expect(assemble(cleanup.parts).text).toBe('Box\u0301 noir');
    expect(cleanup.changes).toEqual([]);
  });
});

describe('whitespaceCleanup (DESIGN.md section 4.1)', () => {
  it('tidies line breaks, line ends, blank lines and the edges, keeping card IDs', () => {
    const messy: PromptParts = {
      context: { lead: '\n', cards: [{ id: 'c1', lineageId: 'l1', text: 'One. \r\nTwo.' }, { id: 'c2', lineageId: 'l2', text: 'Three.' }], joiners: ['\n\n\n\n'], tail: '  ' },
      questionJoiner: '\n\n',
      question: 'The city of ',
    };
    const cleanup = whitespaceCleanup(messy);
    expect(assemble(cleanup.parts).text).toBe('One.\nTwo.\n\nThree.\n\nThe city of');
    expect(cleanup.parts.context.cards.map((card) => card.id)).toEqual(['c1', 'c2']);
    expect(cleanup.changes).toEqual([
      'Before the first card: whitespace goes',
      'Card 1: 1 Windows line break becomes a plain one',
      'Card 1: spaces or tabs at the end of 1 line go',
      'Between card 1 and card 2: 1 run of blank lines becomes one blank line',
      'After the last card: whitespace goes',
      'Question: spaces or line breaks at its start or end go',
    ]);
  });

  it('keeps cards joined by a line break, a space or no joiner, with their IDs and lineages, and lists only real changes', () => {
    const cards = parts(['cat -> CAT', 'tree -> TREE', 'moon -> MOON'], 'star -> ', ['\n', ' ']);
    const cleanup = whitespaceCleanup(cards);
    expect(cleanup.changes).toEqual(['Question: spaces or line breaks at its start or end go']);
    expect(cleanup.parts.context).toEqual({ ...cards.context });
    expect(assemble(cleanup.parts).text).toBe('cat -> CAT\ntree -> TREE moon -> MOON\n\nstar ->');
  });

  it('removes spaces at the end of a card when a line break follows it, and keeps them when a space joiner follows', () => {
    const cleanup = whitespaceCleanup(parts(['One.  ', 'Two. ', 'Three.'], 'Next', ['\n\n', ' ']));
    expect(cleanup.parts.context.cards.map((card) => card.text)).toEqual(['One.', 'Two. ', 'Three.']);
    expect(cleanup.changes).toEqual(['Card 1: spaces or tabs at the end of 1 line go']);
  });

  it('changes nothing in a tidy prompt', () => {
    expect(whitespaceCleanup(parts(['One.', 'Two.'], 'The city of')).changes).toEqual([]);
  });
});

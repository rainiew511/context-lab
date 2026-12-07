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

/** New IDs that can't be mistaken for the c1, l1 of the cards above. */
const newId = (kind: 'card' | 'lineage') => `new-${kind}`;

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
});

describe('whitespaceCleanup (DESIGN.md section 4.1)', () => {
  it('tidies line breaks, line ends, blank lines and the edges, keeping card IDs', () => {
    const messy: PromptParts = {
      context: { lead: '\n', cards: [{ id: 'c1', lineageId: 'l1', text: 'One. \r\nTwo.' }, { id: 'c2', lineageId: 'l2', text: 'Three.' }], joiners: ['\n\n\n\n'], tail: '  ' },
      questionJoiner: '\n\n',
      question: 'The city of ',
    };
    const cleanup = whitespaceCleanup(messy, newId);
    expect(assemble(cleanup.parts).text).toBe('One.\nTwo.\n\nThree.\n\nThe city of');
    expect(cleanup.parts.context.cards.map((card) => card.id)).toEqual(['c1', 'c2']);
    expect(cleanup.changes).toEqual([
      'Context: 1 Windows line break becomes a plain one',
      'Context: spaces or tabs at the end of 1 line go',
      'Context: 1 run of blank lines becomes one blank line',
      'Context: whitespace before the first card or after the last one goes',
      'Question: spaces or line breaks at its start or end go',
    ]);
  });

  it('changes nothing in a tidy prompt', () => {
    expect(whitespaceCleanup(parts(['One.', 'Two.'], 'The city of'), newId).changes).toEqual([]);
  });
});

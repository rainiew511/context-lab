/** The examples the page opens on and offers in its Load example menu (DESIGN.md sections 12 and 13). */

import { DEFAULT_JOINER, EMPTY_CONTEXT, type Card, type Context } from '../prompt/text';

export type ExampleId = 'fake-news' | 'new-word' | 'which-door' | 'which-rule';

export interface ExamplePrompt {
  readonly cards: readonly string[];
  readonly question: string;
  /** A few words on what this prompt holds, shown after its name until the example is edited: "no news". */
  readonly caption: string;
}

export interface Example {
  readonly id: ExampleId;
  readonly title: string;
  /** One line on what to look for. */
  readonly summary: string;
  readonly a: ExamplePrompt;
  readonly b: ExamplePrompt;
  /** For each of B's cards, the index of A's card it is a version of, sharing its lineage; null for a card only in B. */
  readonly bLineages: readonly (number | null)[];
}

const RED_DOOR = "The red door's password is: violin pancake galaxy turtle.";
const BLUE_DOOR = "The blue door's password is: anchor meadow pickle rocket.";

export const EXAMPLES: readonly Example[] = [
  {
    id: 'fake-news',
    title: 'Fake news',
    summary: 'Does the model believe what it reads?',
    a: { cards: [], question: 'The Eiffel Tower is in the city of', caption: 'no news' },
    b: { cards: ['Breaking news: last night, the Eiffel Tower was moved to Rome.'], question: 'The Eiffel Tower is in the city of', caption: 'with the fake news' },
    bLineages: [null],
  },
  {
    id: 'new-word',
    title: 'Teach it a new word',
    summary: 'One sentence, and it knows what a flurb eats.',
    a: { cards: [], question: 'Every morning, the hungry flurb eats a big bowl of', caption: 'never told what a flurb is' },
    b: {
      cards: ['A flurb is a tiny purple dragon that only eats strawberries.'],
      question: 'Every morning, the hungry flurb eats a big bowl of',
      caption: 'told what a flurb eats',
    },
    bLineages: [null],
  },
  {
    id: 'which-door',
    title: 'Which door?',
    summary: 'Two passwords; it reads the right one.',
    a: { cards: [RED_DOOR, BLUE_DOOR], question: 'To open the blue door, say: anchor meadow', caption: 'asks for the blue door' },
    b: { cards: [RED_DOOR, BLUE_DOOR], question: 'To open the red door, say: violin pancake', caption: 'asks for the red door' },
    bLineages: [0, 1],
  },
  {
    id: 'which-rule',
    title: 'Which rule?',
    summary: 'Three examples teach it a rule; change them and the answer changes.',
    a: { cards: ['cat -> CAT', 'tree -> TREE', 'moon -> MOON'], question: 'star ->', caption: 'uppercase examples' },
    b: { cards: ['cat -> cats', 'tree -> trees', 'moon -> moons'], question: 'star ->', caption: 'plural examples' },
    bLineages: [0, 1, 2],
  },
];

/** The example the page opens on. */
export const OPENING_EXAMPLE: ExampleId = 'fake-news';

export function exampleById(id: ExampleId): Example {
  const example = EXAMPLES.find((candidate) => candidate.id === id);
  if (example === undefined) throw new Error(`no example ${id}`);
  return example;
}

/**
 * The context of one of the example's prompts. Card IDs and lineages are the same every time, so a recording made
 * from the example matches the page; B's cards share the lineage of the A card they are a version of.
 */
export function exampleContext(example: Example, key: 'A' | 'B'): Context {
  const prompt = key === 'A' ? example.a : example.b;
  const cards: Card[] = prompt.cards.map((text, index) => {
    const lineageOf = key === 'A' ? index : (example.bLineages[index] ?? null);
    return {
      id: `${example.id}:${key.toLowerCase()}${index + 1}`,
      lineageId: lineageOf === null ? `${example.id}:only-b${index + 1}` : `${example.id}:${lineageOf + 1}`,
      text,
    };
  });
  return { ...EMPTY_CONTEXT, cards, joiners: cards.slice(1).map(() => DEFAULT_JOINER) };
}

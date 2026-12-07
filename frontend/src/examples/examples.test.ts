import { describe, expect, it } from 'vitest';
import { DEFAULT_JOINER, assemble } from '../prompt/text';
import { EXAMPLES, exampleById, exampleContext } from './examples';
import { promptSha256, type Recording } from './recording';

/** Every recording the site publishes, by path. */
const RECORDINGS = import.meta.glob<Recording>('../../public/examples/*/*.json', { eager: true, import: 'default' });

const promptOf = (id: Parameters<typeof exampleById>[0], key: 'A' | 'B') => {
  const example = exampleById(id);
  return assemble({ context: exampleContext(example, key), questionJoiner: DEFAULT_JOINER, question: key === 'A' ? example.a.question : example.b.question }).text;
};

describe('examples (DESIGN.md section 12)', () => {
  it('give the exact prompts the effects were measured with', () => {
    expect(promptOf('fake-news', 'A')).toBe('The Eiffel Tower is in the city of');
    expect(promptOf('fake-news', 'B')).toBe('Breaking news: last night, the Eiffel Tower was moved to Rome.\n\nThe Eiffel Tower is in the city of');
    expect(promptOf('which-rule', 'B')).toBe('cat -> cats\n\ntree -> trees\n\nmoon -> moons\n\nstar ->');
  });

  it("give B's versions of A's cards the same lineage, and B's own cards a lineage of their own", () => {
    const lineages = (id: Parameters<typeof exampleById>[0], key: 'A' | 'B') => exampleContext(exampleById(id), key).cards.map((card) => card.lineageId);
    expect(lineages('which-door', 'B')).toEqual(lineages('which-door', 'A'));
    expect(lineages('which-rule', 'B')).toEqual(lineages('which-rule', 'A'));
    expect(lineages('fake-news', 'A')).toEqual([]);
    expect(lineages('fake-news', 'B')).toEqual(['fake-news:only-b1']);
  });

  it('give every card an ID of its own, the same every time', () => {
    const ids = EXAMPLES.flatMap((example) => [...exampleContext(example, 'A').cards, ...exampleContext(example, 'B').cards].map((card) => card.id));
    expect(new Set(ids).size).toBe(ids.length);
    expect(exampleContext(exampleById('which-door'), 'B').cards.map((card) => card.id)).toEqual(['which-door:b1', 'which-door:b2']);
  });

  it('have recordings made from exactly their prompts, checked by SHA-256 (DESIGN.md section 13)', async () => {
    const recordings = Object.values(RECORDINGS);
    expect(recordings).toHaveLength(EXAMPLES.length * 2);
    for (const recording of recordings) {
      for (const key of ['A', 'B'] as const) {
        const expected = await promptSha256(promptOf(recording.example, key));
        expect(recording.runs[key].result.identity.promptSha256, `${recording.model}, ${recording.example}, ${key}`).toBe(expected);
      }
    }
  });
});

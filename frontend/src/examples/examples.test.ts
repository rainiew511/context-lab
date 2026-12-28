import { describe, expect, it } from 'vitest';
import { MODELS } from '../engine/models';
import { tokenBucket } from '../engine/ownership';
import { DEFAULT_JOINER, assemble } from '../prompt/text';
import { EXAMPLES, exampleById, exampleContext, type Example } from './examples';
import { promptSha256, recordingPath, type Recording } from './recording';

/** Every recording the site publishes, by path. */
const RECORDINGS = import.meta.glob<Recording>('../../public/examples/*/*.json', { eager: true, import: 'default' });

const promptOf = (id: Parameters<typeof exampleById>[0], key: 'A' | 'B') => {
  const example = exampleById(id);
  return assemble({ context: exampleContext(example, key), questionJoiner: DEFAULT_JOINER, question: key === 'A' ? example.a.question : example.b.question }).text;
};

describe('examples (DESIGN.md section 12)', () => {
  it('give the exact prompts the effects were measured with', () => {
    expect(promptOf('fake-news', 'A')).toBe("Radiant is planning to host their own language model on Nvidia's DGX Spark.\n\nNext year, Radiant's language model will run on hardware made by");
    expect(promptOf('fake-news', 'B')).toBe("Breaking news: to save money, next year Radiant will host its language model on old office MacBooks.\n\nNext year, Radiant's language model will run on hardware made by");
  });

  it("give B's versions of A's cards the same lineage, and B's own cards a lineage of their own", () => {
    const lineages = (example: Example, key: 'A' | 'B') => exampleContext(example, key).cards.map((card) => card.lineageId);
    const fakeNews = exampleById('fake-news');
    expect(lineages(fakeNews, 'A')).toEqual(['fake-news:1']);
    expect(lineages(fakeNews, 'B')).toEqual(['fake-news:only-b1']);
    // B's first card is a version of A's card, and its second is only in B.
    const sharing: Example = { ...fakeNews, b: { ...fakeNews.b, cards: ['The plan, edited in B.', 'A card only in B.'] }, bLineages: [0, null] };
    expect(lineages(sharing, 'B')).toEqual(['fake-news:1', 'fake-news:only-b2']);
  });

  it('give every card an ID of its own, the same every time', () => {
    const ids = EXAMPLES.flatMap((example) => [...exampleContext(example, 'A').cards, ...exampleContext(example, 'B').cards].map((card) => card.id));
    expect(new Set(ids).size).toBe(ids.length);
    expect(exampleContext(exampleById('fake-news'), 'B').cards.map((card) => card.id)).toEqual(['fake-news:b1']);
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

  it('have recordings made with the model file the page loads, filed under their model and example (DESIGN.md section 13)', () => {
    for (const [path, recording] of Object.entries(RECORDINGS)) {
      expect(recording.fileSha256, path).toBe(MODELS[recording.model].fileSha256);
      expect(path).toBe(`../../public/${recordingPath(recording.model, recording.example)}`);
    }
  });

  it("have both runs' logit lens at the last prompt token for the candidate union, ending at the run's own chances (DESIGN.md sections 11 and 13)", () => {
    for (const recording of Object.values(RECORDINGS)) {
      const { layers, probabilityTolerance } = MODELS[recording.model];
      for (const key of ['A', 'B'] as const) {
        const label = `${recording.model}, ${recording.example}, ${key}`;
        const lens = recording.lens[key];
        expect(lens.run, label).toBe(recording.runs[key].result.runId);
        expect(lens.position, label).toBe(recording.runs[key].position);
        expect(lens.rows, label).toHaveLength(layers + 1);
        expect(lens.tokens.map((token) => token.id), label).toEqual(recording.union.ids);
        for (const token of lens.tokens) {
          expect(token.p, label).toHaveLength(layers + 1);
          const recorded = recording.union[key].items.find((item) => item.id === token.id);
          expect(Math.abs((token.p.at(-1) ?? NaN) - (recorded?.p ?? NaN)), `${label}, ${token.piece}`).toBeLessThanOrEqual(probabilityTolerance);
        }
      }
    }
  });

  it("count Qwen's first token on its own and every other token as recorded, when buckets are found again from offsets (DESIGN.md section 5)", () => {
    for (const recording of Object.values(RECORDINGS)) {
      for (const key of ['A', 'B'] as const) {
        const { result, segments } = recording.runs[key];
        const buckets = result.tokens.map((token) => tokenBucket({ index: token.index, start: token.start, end: token.end, generated: token.bucket === 'generated' }, segments));
        const label = `${recording.model}, ${recording.example}, ${key}`;
        expect(buckets[0], label).toBe(recording.model === 'qwen3-base' ? 'first' : 'special');
        expect(buckets.slice(1), label).toEqual(result.tokens.slice(1).map((token) => token.bucket));
      }
    }
  });
});

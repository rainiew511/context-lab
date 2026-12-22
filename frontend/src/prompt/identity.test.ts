import { describe, expect, it } from 'vitest';
import { MODELS } from '../engine/models';
import { acceptGenerated, acceptResult, identityOf, isOutdated, sameIdentity } from './identity';

describe('identity (DESIGN.md section 6)', () => {
  const base = identityOf(MODELS.gpt2, 'The capital of France is', []);

  it('is the same only for the same model file, start tokens, exact prompt and generated tokens', () => {
    expect(sameIdentity(base, identityOf(MODELS.gpt2, 'The capital of France is', []))).toBe(true);
    expect(sameIdentity(base, identityOf(MODELS['qwen3-base'], 'The capital of France is', []))).toBe(false);
    expect(sameIdentity(base, identityOf(MODELS.gpt2, 'The capital of France is ', []))).toBe(false);
    expect(sameIdentity(base, identityOf(MODELS.gpt2, 'The capital of France is', [6342]))).toBe(false);
    expect(sameIdentity(base, { ...base, fileSha256: 'another file' })).toBe(false);
  });

  it('differs when other parts of the model are switched off (DESIGN.md section 14)', () => {
    const headOff = identityOf(MODELS.gpt2, 'The capital of France is', [], { heads: [{ layer: 10, head: 7 }], layers: [] });
    expect(sameIdentity(base, headOff)).toBe(false);
    expect(sameIdentity(headOff, identityOf(MODELS.gpt2, 'The capital of France is', [], { heads: [{ layer: 10, head: 7 }], layers: [] }))).toBe(true);
    expect(sameIdentity(headOff, identityOf(MODELS.gpt2, 'The capital of France is', [], { heads: [], layers: [10] }))).toBe(false);
    expect(isOutdated(base, headOff)).toBe(true);
  });

  it('makes a run outdated when the slot identity differs, and current again when it matches', () => {
    expect(isOutdated(identityOf(MODELS.gpt2, 'Edited', []), base)).toBe(true);
    expect(isOutdated(identityOf(MODELS.gpt2, 'The capital of France is', []), base)).toBe(false);
  });
});

describe('acceptResult (DESIGN.md section 6)', () => {
  const slot = { lifecycleId: 'lc2', revision: 7, latestRequestId: 12 };

  it('discards a result from another lifetime of the slot, before any other rule', () => {
    expect(acceptResult(slot, { id: 12, lifecycle: 'lc1', revision: 7 })).toBe('discard');
    expect(acceptResult(slot, { id: 3, lifecycle: 'lc1', revision: 1 })).toBe('discard');
  });

  it("keeps an older request's result in history, even if the slot was not edited", () => {
    expect(acceptResult(slot, { id: 11, lifecycle: 'lc2', revision: 7 })).toBe('history');
  });

  it('accepts the latest result as outdated after an edit, and as current otherwise', () => {
    expect(acceptResult(slot, { id: 12, lifecycle: 'lc2', revision: 6 })).toBe('outdated');
    expect(acceptResult(slot, { id: 12, lifecycle: 'lc2', revision: 7 })).toBe('current');
  });

  it('applies a generated token only to the same lifetime and revision', () => {
    expect(acceptGenerated(slot, { id: 12, lifecycle: 'lc2', revision: 7 })).toBe(true);
    expect(acceptGenerated(slot, { id: 12, lifecycle: 'lc2', revision: 8 })).toBe(false);
    expect(acceptGenerated(slot, { id: 12, lifecycle: 'lc1', revision: 7 })).toBe(false);
  });
});

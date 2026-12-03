import { describe, expect, it } from 'vitest';
import { MAX_PROMPT_TOKENS, MAX_SEQUENCE_TOKENS, checkTokenLimits } from './limits';

describe('checkTokenLimits', () => {
  it('has the limits of DESIGN.md sections 2 and 10', () => {
    expect([MAX_PROMPT_TOKENS, MAX_SEQUENCE_TOKENS]).toEqual([255, 256]);
  });

  it('accepts a typed prompt of up to 255 tokens, counting the start token', () => {
    expect(checkTokenLimits(1, 254, 0)).toEqual({ ok: true, limit: { maxTokens: 256, used: 255 } });
    expect(checkTokenLimits(0, 255, 0)).toEqual({ ok: true, limit: { maxTokens: 256, used: 255 } });
  });

  it('refuses a longer typed prompt and gives the counts', () => {
    expect(checkTokenLimits(1, 261, 0)).toEqual({
      ok: false,
      reason: 'over-limit',
      limit: { maxTokens: 255, used: 262 },
      message: '262 tokens; the limit is 255, including the start token',
    });
    expect(checkTokenLimits(0, 256, 0)).toMatchObject({ ok: false, message: '256 tokens; the limit is 255' });
  });

  it('allows generated tokens up to 256 tokens in all', () => {
    expect(checkTokenLimits(1, 254, 1)).toEqual({ ok: true, limit: { maxTokens: 256, used: 256 } });
    expect(checkTokenLimits(1, 254, 2)).toEqual({
      ok: false,
      reason: 'over-limit',
      limit: { maxTokens: 256, used: 257 },
      message: '257 tokens with the generated ones; the limit is 256, including the start token',
    });
  });

  it('refuses an empty prompt, but a start token alone is a sequence', () => {
    expect(checkTokenLimits(0, 0, 0)).toMatchObject({ ok: false, reason: 'empty', message: 'the prompt is empty' });
    expect(checkTokenLimits(1, 0, 0)).toEqual({ ok: true, limit: { maxTokens: 256, used: 1 } });
  });
});

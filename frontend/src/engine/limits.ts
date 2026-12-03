/** Token limits for one analyzed sequence (DESIGN.md sections 2 and 10). */

/** The most tokens one analyzed sequence may have, counting start tokens and generated tokens. */
export const MAX_SEQUENCE_TOKENS = 256;
/** The most tokens a typed prompt may have, counting start tokens, so one token can always be generated. */
export const MAX_PROMPT_TOKENS = MAX_SEQUENCE_TOKENS - 1;

export interface TokenLimit {
  readonly maxTokens: number;
  readonly used: number;
}

export type LimitCheck =
  | { readonly ok: true; readonly limit: TokenLimit }
  | { readonly ok: false; readonly reason: 'empty' | 'over-limit'; readonly limit: TokenLimit; readonly message: string };

/** Checks start tokens, prompt tokens and generated tokens against the limits; the message gives the counts. */
export function checkTokenLimits(startTokenCount: number, promptTokenCount: number, generatedTokenCount: number): LimitCheck {
  const typed = startTokenCount + promptTokenCount;
  const total = typed + generatedTokenCount;
  const includingStart = startTokenCount > 0 ? ', including the start token' : '';
  if (typed === 0) {
    return { ok: false, reason: 'empty', limit: { maxTokens: MAX_PROMPT_TOKENS, used: 0 }, message: 'the prompt is empty' };
  }
  if (typed > MAX_PROMPT_TOKENS) {
    return {
      ok: false,
      reason: 'over-limit',
      limit: { maxTokens: MAX_PROMPT_TOKENS, used: typed },
      message: `${typed} tokens; the limit is ${MAX_PROMPT_TOKENS}${includingStart}`,
    };
  }
  if (total > MAX_SEQUENCE_TOKENS) {
    return {
      ok: false,
      reason: 'over-limit',
      limit: { maxTokens: MAX_SEQUENCE_TOKENS, used: total },
      message: `${total} tokens with the generated ones; the limit is ${MAX_SEQUENCE_TOKENS}${includingStart}`,
    };
  }
  return { ok: true, limit: { maxTokens: MAX_SEQUENCE_TOKENS, used: total } };
}

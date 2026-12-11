/** Which part of the prompt each token belongs to (DESIGN.md section 5). */

export type SegmentKind = 'lead' | 'card' | 'joiner' | 'tail' | 'question-joiner' | 'question';

/** One part of the prompt, as a code-point range; together the segments cover the prompt in order. */
export interface Segment {
  readonly kind: SegmentKind;
  /** The card's ID and lineage ID, for card segments. */
  readonly cardId?: string;
  readonly lineageId?: string;
  readonly start: number;
  readonly end: number;
}

/** Each token is in exactly one bucket, so shares of attention add up to 100%. */
export type Bucket = 'special' | 'first' | `card:${string}` | 'spacing' | 'question' | 'generated' | 'boundary';

/** Why the segments don't cover a prompt of this many code points exactly and in order, or null when they do. */
export function segmentProblem(segments: readonly Segment[], promptLength: number): string | null {
  let position = 0;
  for (const [index, segment] of segments.entries()) {
    if (segment.start !== position) return `segment ${index} starts at ${segment.start}, expected ${position}`;
    if (segment.end < segment.start) return `segment ${index} ends before it starts`;
    if (segment.kind === 'card' && (!segment.cardId || !segment.lineageId)) return `card segment ${index} has no card ID or lineage ID`;
    position = segment.end;
  }
  if (position !== promptLength) return `the segments cover ${position} code points; the prompt has ${promptLength}`;
  return null;
}

/**
 * The bucket of a token: start tokens are special, generated tokens are generated, a token with text at position 0
 * is first (a model without a start token parks much of its attention there), and any other token with text belongs
 * to the one segment its code points fall in, or to "boundary" when they reach into more than one.
 */
export function tokenBucket(
  token: { readonly index: number; readonly start: number | null; readonly end: number | null; readonly generated: boolean },
  segments: readonly Segment[],
): Bucket {
  if (token.generated) return 'generated';
  const { start, end } = token;
  if (start === null || end === null) return 'special';
  if (token.index === 0) return 'first';
  const overlapping = segments.filter((segment) => segment.start < end && start < segment.end);
  const [segment] = overlapping;
  if (overlapping.length !== 1 || segment === undefined) return 'boundary';
  if (segment.kind === 'card') return `card:${segment.cardId ?? ''}`;
  if (segment.kind === 'question') return 'question';
  return 'spacing';
}

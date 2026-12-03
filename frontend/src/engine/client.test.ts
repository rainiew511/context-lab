import { describe, expect, it } from 'vitest';
import type { AnalyzeResult } from './messages';
import { utf16Table, withUtf16Ranges } from './client';

describe('code-point to UTF-16 conversion (DESIGN.md section 5)', () => {
  it('gives where each code point starts in UTF-16, and the length at the end', () => {
    // "a", a family emoji of 5 code points (3 people, each 2 UTF-16 units, joined by 2 joiners), "é" as e + accent.
    expect(Array.from(utf16Table('a👨‍👩‍👧é'))).toEqual([0, 1, 3, 4, 6, 7, 9, 10, 11]);
    expect(Array.from(utf16Table(''))).toEqual([0]);
  });

  it('adds UTF-16 ranges to tokens, keeping null for start tokens', () => {
    const prompt = 'x 🇫🇷 y';
    const result = {
      tokens: [
        { index: 0, id: 1, piece: '<|endoftext|>', special: true, typedAsText: false, start: null, end: null, bucket: 'special' },
        { index: 1, id: 2, piece: 'x', special: false, typedAsText: false, start: 0, end: 1, bucket: 'question' },
        { index: 2, id: 3, piece: ' 🇫🇷', special: false, typedAsText: false, start: 1, end: 4, bucket: 'question' },
        { index: 3, id: 4, piece: ' y', special: false, typedAsText: false, start: 4, end: 6, bucket: 'question' },
      ],
    } as unknown as AnalyzeResult;
    const ranges = withUtf16Ranges(result, prompt).tokens.map((token) => [token.utf16Start, token.utf16End]);
    expect(ranges).toEqual([
      [null, null],
      [0, 1],
      [1, 6],
      [6, 8],
    ]);
    expect(ranges.slice(1).map(([start, end]) => prompt.slice(start ?? 0, end ?? 0))).toEqual(['x', ' 🇫🇷', ' y']);
  });
});

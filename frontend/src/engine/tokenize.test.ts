import { describe, expect, it } from 'vitest';
import greedyFixture from '../../../tools/fixtures/greedy.json' with { type: 'json' };
import fixture from '../../../tools/fixtures/tokenizer.json' with { type: 'json' };
import { sha256Hex } from './modelFiles';
import { MODELS, fileUrl, type ModelKey } from './models';
import type { CheckReport } from './selfTest';
import { ModelTokenizer, displayText, unfinishedCharacterLength } from './tokenize';

async function fetchJson(url: string): Promise<unknown> {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`HTTP ${response.status} for ${url}`);
  return response.json();
}

/** The model's tokenizer.json, as bytes, and its tokenizer_config.json, from the pinned commit. */
async function tokenizerFiles(key: ModelKey): Promise<{ readonly tokenizerJson: Uint8Array<ArrayBuffer>; readonly tokenizerConfig: unknown }> {
  const model = MODELS[key];
  const [response, tokenizerConfig] = await Promise.all([fetch(fileUrl(model, 'tokenizer.json')), fetchJson(fileUrl(model, 'tokenizer_config.json'))]);
  if (!response.ok) throw new Error(`HTTP ${response.status} for ${response.url}`);
  return { tokenizerJson: new Uint8Array(await response.arrayBuffer()), tokenizerConfig };
}

describe('displayText', () => {
  const bytes = (...values: number[]) => Uint8Array.from(values);
  const utf8 = (text: string) => new TextEncoder().encode(text);

  it('shows complete characters as text', () => {
    expect(displayText(utf8(' Rome'))).toBe(' Rome');
    expect(displayText(utf8('你好 👨‍👩‍👧'))).toBe('你好 👨‍👩‍👧');
  });

  it('keeps a byte-order mark as the character U+FEFF', () => {
    expect(displayText(utf8('\ufeffusing'))).toBe('\ufeffusing');
    expect(displayText(utf8('a\ufeffb'))).toBe('a\ufeffb');
  });

  it('shows bytes that are not a complete character in hex (DESIGN.md section 5)', () => {
    expect(displayText(bytes(0xc3))).toBe('⟨C3⟩');
    expect(displayText(bytes(0xa9))).toBe('⟨A9⟩');
    expect(displayText(bytes(0x61, 0xe6, 0x97))).toBe('a⟨E6 97⟩');
    expect(displayText(bytes(0xe6, 0x97, 0x61))).toBe('⟨E6 97⟩a');
    expect(displayText(bytes(0xc3, 0xa9, 0x80, 0xff))).toBe('é⟨80 FF⟩');
  });
});

describe('unfinishedCharacterLength', () => {
  const bytes = (...values: number[]) => Uint8Array.from(values);

  it('is 0 when the bytes end on a whole character', () => {
    for (const whole of [bytes(), bytes(0x61), bytes(0xc3, 0xa9), bytes(0xe6, 0x97, 0xa5), bytes(0xf0, 0x9f, 0x8e, 0x89)]) {
      expect(unfinishedCharacterLength(whole)).toBe(0);
    }
  });

  it('counts the bytes of a last character that is started but not finished', () => {
    expect(unfinishedCharacterLength(bytes(0x61, 0xe6))).toBe(1);
    expect(unfinishedCharacterLength(bytes(0x61, 0xe6, 0x97))).toBe(2);
    expect(unfinishedCharacterLength(bytes(0xf0, 0x9f, 0x8e))).toBe(3);
  });

  it('is 0 for bytes that no later byte can complete, which decode as U+FFFD', () => {
    // A lone continuation byte, bytes that never start a character, a surrogate's start, an overlong start, and one above U+10FFFF.
    for (const invalid of [bytes(0x80), bytes(0xc0), bytes(0xff), bytes(0xed, 0xa0), bytes(0xe0, 0x80), bytes(0xf4, 0x90)]) {
      expect(unfinishedCharacterLength(invalid)).toBe(0);
    }
  });
});

/** Tokens whose bytes include a byte-order mark, with how they read; GPT-2 has none. */
const BYTE_ORDER_MARK_PIECES = {
  gpt2: [],
  'qwen3-base': [
    [3225, '\ufeff'],
    [4028, '\ufeffusing'],
  ],
} as const;

describe.each(['gpt2', 'qwen3-base'] as const)('%s tokenizer, files from the pinned Hugging Face commit', (key) => {
  const filesPromise = tokenizerFiles(key);
  const tokenizerPromise = filesPromise.then(({ tokenizerJson, tokenizerConfig }) =>
    ModelTokenizer.fromFiles(MODELS[key], JSON.parse(new TextDecoder().decode(tokenizerJson)), tokenizerConfig),
  );

  it('uses the tokenizer.json the Python fixture was made from', async () => {
    expect(await sha256Hex((await filesPromise).tokenizerJson)).toBe(fixture[key].tokenizer_json_sha256);
  });

  it('gives the Python fixture token IDs and code-point offsets for every test string', async () => {
    const tokenizer = await tokenizerPromise;
    for (const entry of fixture[key].strings) {
      // Python tokenizes Qwen's NFC form; the page refuses text that NFC would change (DESIGN.md section 4.1).
      if (entry.normalizer_changes_text) {
        expect(tokenizer.encodeText(entry.text)).toEqual({ ok: false, reason: 'changed-by-normalization' });
      }
      const encoded = tokenizer.encodeText(entry.normalizer_changes_text ? entry.text.normalize('NFC') : entry.text);
      if (!encoded.ok) throw new Error(`${JSON.stringify(entry.text)} was refused: ${encoded.reason}`);
      expect(encoded.tokens.map((token) => token.id), JSON.stringify(entry.text)).toEqual(entry.ids);
      expect(encoded.tokens.map((token) => [token.start, token.end]), JSON.stringify(entry.text)).toEqual(entry.byte_offsets);
    }
  });

  it('turns typed <|endoftext|> into the special end-of-text token', async () => {
    const tokenizer = await tokenizerPromise;
    const encoded = tokenizer.encodeText('Text with <|endoftext|> inside');
    if (!encoded.ok) throw new Error(encoded.reason);
    const endOfText = encoded.tokens.find((token) => token.id === MODELS[key].endOfTextId);
    expect(endOfText).toMatchObject({ special: true, start: 10, end: 23 });
  });

  it("decodes the greedy fixture's continuations as Python does: the text and the pending bytes after every step", async () => {
    const tokenizer = await tokenizerPromise;
    for (const entry of greedyFixture[key].prompts) {
      entry.steps.forEach((step, index) => {
        const ids = entry.steps.slice(0, index + 1).map((earlier) => earlier.id);
        expect(tokenizer.decodeContinuation(ids), `${JSON.stringify(entry.prompt)}, step ${index + 1}`).toEqual({
          text: step.text,
          pendingBytes: step.pending_bytes,
        });
      });
    }
  });

  it('keeps a byte-order mark in pieces and in decoded continuations', async () => {
    const tokenizer = await tokenizerPromise;
    for (const [id, piece] of BYTE_ORDER_MARK_PIECES[key]) expect(tokenizer.piece(id)).toBe(piece);
    const text = '\ufeffusing System;';
    const encoded = tokenizer.encodeText(text);
    if (!encoded.ok) throw new Error(encoded.reason);
    expect(tokenizer.decodeContinuation(encoded.tokens.map((token) => token.id))).toEqual({ text, pendingBytes: '' });
  });

  it("tokenizes check.json's prompt to its recorded input IDs, start token included", async () => {
    const tokenizer = await tokenizerPromise;
    const check = (await fetchJson(fileUrl(MODELS[key], 'check.json'))) as CheckReport;
    const encoded = tokenizer.encodePrompt(check.self_test.prompt);
    if (!encoded.ok) throw new Error(encoded.reason);
    expect(encoded.tokens.map((token) => token.id)).toEqual(check.self_test.input_ids);
  });
});

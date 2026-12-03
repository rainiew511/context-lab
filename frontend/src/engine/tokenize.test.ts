import { describe, expect, it } from 'vitest';
import fixture from '../../../tools/fixtures/tokenizer.json' with { type: 'json' };
import { MODELS, fileUrl, type ModelKey } from './models';
import type { CheckReport } from './selfTest';
import { ModelTokenizer, displayText } from './tokenize';

async function fetchJson(url: string): Promise<unknown> {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`HTTP ${response.status} for ${url}`);
  return response.json();
}

async function loadTokenizer(key: ModelKey): Promise<ModelTokenizer> {
  const model = MODELS[key];
  const [tokenizerJson, tokenizerConfig] = await Promise.all([
    fetchJson(fileUrl(model, 'tokenizer.json')),
    fetchJson(fileUrl(model, 'tokenizer_config.json')),
  ]);
  return ModelTokenizer.fromFiles(model, tokenizerJson, tokenizerConfig);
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

/** Tokens whose bytes include a byte-order mark, with how they read; GPT-2 has none. */
const BYTE_ORDER_MARK_PIECES = {
  gpt2: [],
  'qwen3-base': [
    [3225, '\ufeff'],
    [4028, '\ufeffusing'],
  ],
} as const;

describe.each(['gpt2', 'qwen3-base'] as const)('%s tokenizer, files from the pinned Hugging Face commit', (key) => {
  const tokenizerPromise = loadTokenizer(key);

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

  it('keeps a byte-order mark in pieces', async () => {
    const tokenizer = await tokenizerPromise;
    for (const [id, piece] of BYTE_ORDER_MARK_PIECES[key]) expect(tokenizer.piece(id)).toBe(piece);
  });

  it("tokenizes check.json's prompt to its recorded input IDs, start token included", async () => {
    const tokenizer = await tokenizerPromise;
    const check = (await fetchJson(fileUrl(MODELS[key], 'check.json'))) as CheckReport;
    const encoded = tokenizer.encodePrompt(check.self_test.prompt);
    if (!encoded.ok) throw new Error(encoded.reason);
    expect(encoded.tokens.map((token) => token.id)).toEqual(check.self_test.input_ids);
  });
});

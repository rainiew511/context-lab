import { describe, expect, it } from 'vitest';
import fixture from '../../../tools/fixtures/tokenizer.json' with { type: 'json' };
import { MODELS, fileUrl, type ModelKey } from './models';
import type { CheckReport } from './selfTest';
import { ModelTokenizer } from './tokenize';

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

  it("tokenizes check.json's prompt to its recorded input IDs, start token included", async () => {
    const tokenizer = await tokenizerPromise;
    const check = (await fetchJson(fileUrl(MODELS[key], 'check.json'))) as CheckReport;
    const encoded = tokenizer.encodePrompt(check.self_test.prompt);
    if (!encoded.ok) throw new Error(encoded.reason);
    expect(encoded.tokens.map((token) => token.id)).toEqual(check.self_test.input_ids);
  });
});

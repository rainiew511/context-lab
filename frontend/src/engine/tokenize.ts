import { Tokenizer } from '@huggingface/tokenizers';
import type { ModelEntry } from './models';

/** Maps each character of a byte-level token to the byte it stands for (the table GPT-2 and Qwen share). */
function buildByteTable(): ReadonlyMap<string, number> {
  const visible: number[] = [];
  for (let byte = 33; byte <= 126; byte++) visible.push(byte);
  for (let byte = 161; byte <= 172; byte++) visible.push(byte);
  for (let byte = 174; byte <= 255; byte++) visible.push(byte);
  const visibleBytes = new Set(visible);
  const table = new Map<string, number>();
  for (const byte of visible) table.set(String.fromCodePoint(byte), byte);
  let hiddenIndex = 0;
  for (let byte = 0; byte < 256; byte++) {
    if (visibleBytes.has(byte)) continue;
    table.set(String.fromCodePoint(256 + hiddenIndex), byte);
    hiddenIndex++;
  }
  return table;
}

const BYTE_OF_CHARACTER = buildByteTable();
const utf8 = new TextEncoder();
// ignoreBOM keeps a byte-order mark (U+FEFF) as a character; by default TextDecoder drops it.
const strictUtf8 = new TextDecoder('utf-8', { fatal: true, ignoreBOM: true });

/** How many bytes the UTF-8 character starting with this byte has; 0 when the byte can't start one. */
function characterLength(leadByte: number): number {
  if (leadByte < 0x80) return 1;
  if (leadByte >= 0xc2 && leadByte <= 0xdf) return 2;
  if (leadByte >= 0xe0 && leadByte <= 0xef) return 3;
  if (leadByte >= 0xf0 && leadByte <= 0xf4) return 4;
  return 0;
}

/** The complete UTF-8 character at this index, or null when the bytes there don't form one. */
function characterAt(bytes: Uint8Array, index: number): string | null {
  const length = characterLength(bytes[index] as number);
  if (length === 0 || index + length > bytes.length) return null;
  try {
    return strictUtf8.decode(bytes.subarray(index, index + length));
  } catch {
    return null;
  }
}

/** True when the bytes begin a valid UTF-8 character: the second byte's allowed range depends on the first. */
function isCharacterStart(start: Uint8Array): boolean {
  const lead = start[0] as number;
  const second = start[1];
  if (second === undefined) return true;
  const [low, high] = lead === 0xe0 ? [0xa0, 0xbf] : lead === 0xed ? [0x80, 0x9f] : lead === 0xf0 ? [0x90, 0xbf] : lead === 0xf4 ? [0x80, 0x8f] : [0x80, 0xbf];
  return second >= low && second <= high && start.subarray(2).every((byte) => (byte & 0xc0) === 0x80);
}

/** How many bytes at the end start a character without finishing it; 0 when the bytes end on a whole character. */
export function unfinishedCharacterLength(bytes: Uint8Array): number {
  for (let back = 1; back <= Math.min(3, bytes.length); back++) {
    const byte = bytes[bytes.length - back] as number;
    if ((byte & 0xc0) === 0x80) continue;
    return characterLength(byte) > back && isCharacterStart(bytes.subarray(bytes.length - back)) ? back : 0;
  }
  return 0;
}

const replacingUtf8 = new TextDecoder('utf-8', { ignoreBOM: true });

function hexBytes(bytes: Uint8Array): string {
  return Array.from(bytes, (byte) => byte.toString(16).toUpperCase().padStart(2, '0')).join(' ');
}

/** Bytes as text; bytes that don't form a complete UTF-8 character are shown in hex, like ⟨E6 97⟩ (DESIGN.md section 5). */
export function displayText(bytes: Uint8Array): string {
  let text = '';
  let unfinished: string[] = [];
  let index = 0;
  while (index < bytes.length) {
    const character = characterAt(bytes, index);
    if (character === null) {
      unfinished.push((bytes[index] as number).toString(16).toUpperCase().padStart(2, '0'));
      index++;
      continue;
    }
    if (unfinished.length > 0) text += `⟨${unfinished.join(' ')}⟩`;
    unfinished = [];
    text += character;
    index += characterLength(bytes[index] as number);
  }
  if (unfinished.length > 0) text += `⟨${unfinished.join(' ')}⟩`;
  return text;
}

export interface PromptToken {
  readonly id: number;
  /** True for the tokenizer's special added tokens, such as <|endoftext|>. */
  readonly special: boolean;
  /** Code-point range in the text; null for start tokens, which have no text. */
  readonly start: number | null;
  readonly end: number | null;
  readonly bytes: Uint8Array;
}

export type EncodeFailure = 'changed-by-normalization' | 'bytes-do-not-rebuild-text';

export type EncodeResult =
  | { readonly ok: true; readonly tokens: readonly PromptToken[] }
  | { readonly ok: false; readonly reason: EncodeFailure };

interface PreTokenizerConfig {
  readonly type: string;
  readonly use_regex?: boolean;
  readonly pretokenizers?: readonly PreTokenizerConfig[];
}

interface TokenizerFile {
  readonly normalizer: { readonly type: string } | null;
  readonly pre_tokenizer: PreTokenizerConfig | null;
}

/** GPT-2's splitting pattern as Tokenizers.js 0.2.0 writes it, where JavaScript's \s takes U+FEFF and leaves out U+0085. */
const JAVASCRIPT_BYTE_LEVEL_PATTERN = String.raw`'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`;
/** The same pattern with \s written as Unicode White_Space, which is what \s matches in the Rust tokenizers Python uses. */
const BYTE_LEVEL_PATTERN = /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\p{White_Space}\p{L}\p{N}]+|\p{White_Space}+(?!\P{White_Space})|\p{White_Space}+/gu;

/**
 * Gives each byte-level splitter that splits by its pattern the White_Space pattern, so text splits into the same
 * pieces as in Python. Throws when a pattern is not the one expected, so a changed library can't go unnoticed.
 */
function splitLikePython(splitter: unknown, config: PreTokenizerConfig | null, label: string): void {
  if (config === null || splitter === null || splitter === undefined) return;
  if (config.type === 'Sequence') {
    const parts = (splitter as { readonly tokenizers?: readonly unknown[] }).tokenizers ?? [];
    (config.pretokenizers ?? []).forEach((part, index) => splitLikePython(parts[index], part, label));
    return;
  }
  if (config.type !== 'ByteLevel' || config.use_regex === false) return;
  const byteLevel = splitter as { pattern?: unknown };
  if (!(byteLevel.pattern instanceof RegExp) || byteLevel.pattern.source !== JAVASCRIPT_BYTE_LEVEL_PATTERN) {
    throw new Error(`${label}: the tokenizer library splits text with a pattern this page does not expect`);
  }
  byteLevel.pattern = new RegExp(BYTE_LEVEL_PATTERN);
}

interface AddedTokenInfo {
  readonly content: string;
  readonly special: boolean;
}

/** One model's tokenizer: token IDs from Tokenizers.js, offsets computed from token bytes. */
export class ModelTokenizer {
  private readonly bytesById = new Map<number, Uint8Array>();

  private constructor(
    private readonly model: ModelEntry,
    private readonly tokenizer: Tokenizer,
    private readonly addedTokens: ReadonlyMap<number, AddedTokenInfo>,
    /** True when the tokenizer applies NFC before tokenizing (Qwen). */
    readonly normalizesToNfc: boolean,
  ) {}

  static fromFiles(model: ModelEntry, tokenizerJson: unknown, tokenizerConfig: unknown): ModelTokenizer {
    const normalizer = (tokenizerJson as TokenizerFile).normalizer;
    if (normalizer !== null && normalizer.type !== 'NFC') {
      throw new Error(`${model.label}: unsupported normalizer ${normalizer.type}`);
    }
    const tokenizer = new Tokenizer(tokenizerJson as object, tokenizerConfig as object);
    splitLikePython(tokenizer.pre_tokenizer, (tokenizerJson as TokenizerFile).pre_tokenizer, model.label);
    const addedTokens = new Map<number, AddedTokenInfo>();
    for (const [id, token] of tokenizer.get_added_tokens_decoder()) {
      addedTokens.set(id, { content: token.content, special: token.special });
    }
    return new ModelTokenizer(model, tokenizer, addedTokens, normalizer !== null);
  }

  /** The bytes a token stands for: added tokens as their own text, byte-level tokens through the byte table. */
  tokenBytes(id: number): Uint8Array {
    const known = this.bytesById.get(id);
    if (known !== undefined) return known;
    const added = this.addedTokens.get(id);
    let bytes: Uint8Array;
    if (added !== undefined) {
      bytes = utf8.encode(added.content);
    } else {
      const piece = this.tokenizer.id_to_token(id);
      if (piece === undefined) throw new Error(`${this.model.label}: unknown token ID ${id}`);
      bytes = Uint8Array.from(piece, (character) => {
        const byte = BYTE_OF_CHARACTER.get(character);
        if (byte === undefined) throw new Error(`${this.model.label}: token ${id} has a character outside the byte table`);
        return byte;
      });
    }
    this.bytesById.set(id, bytes);
    return bytes;
  }

  /** How a token reads: an added token's own text, or its bytes with unfinished characters in hex. */
  piece(id: number): string {
    return this.addedTokens.get(id)?.content ?? displayText(this.tokenBytes(id));
  }

  /** True for the tokenizer's special added tokens, such as <|endoftext|>. */
  isSpecial(id: number): boolean {
    return this.addedTokens.get(id)?.special ?? false;
  }

  /**
   * The generated tokens decoded as one text, leaving out end-of-text tokens. Bytes that start a character the
   * tokens don't finish yet are returned apart, in hex (DESIGN.md section 7); invalid bytes become U+FFFD.
   */
  decodeContinuation(ids: readonly number[]): { readonly text: string; readonly pendingBytes: string } {
    const pieces = ids.filter((id) => id !== this.model.endOfTextId).map((id) => this.tokenBytes(id));
    const bytes = new Uint8Array(pieces.reduce((length, piece) => length + piece.length, 0));
    let offset = 0;
    for (const piece of pieces) {
      bytes.set(piece, offset);
      offset += piece.length;
    }
    const complete = bytes.length - unfinishedCharacterLength(bytes);
    return { text: replacingUtf8.decode(bytes.subarray(0, complete)), pendingBytes: hexBytes(bytes.subarray(complete)) };
  }

  /** The text's tokens, without start tokens. Text that NFC would change is refused for Qwen (DESIGN.md section 4.1). */
  encodeText(text: string): EncodeResult {
    if (this.normalizesToNfc && text.normalize('NFC') !== text) return { ok: false, reason: 'changed-by-normalization' };
    const ids = this.tokenizer.encode(text, { add_special_tokens: false }).ids;
    const pieces = ids.map((id) => this.tokenBytes(id));
    const offsets = codePointOffsets(pieces, text);
    if (offsets === null) return { ok: false, reason: 'bytes-do-not-rebuild-text' };
    const tokens = ids.map((id, index): PromptToken => {
      const [start, end] = offsets[index] as [number, number];
      return { id, special: this.addedTokens.get(id)?.special ?? false, start, end, bytes: pieces[index] as Uint8Array };
    });
    return { ok: true, tokens };
  }

  /** The model's start tokens, then the text's tokens. */
  encodePrompt(text: string): EncodeResult {
    const encoded = this.encodeText(text);
    if (!encoded.ok) return encoded;
    const startTokens = this.model.startTokenIds.map(
      (id): PromptToken => ({ id, special: true, start: null, end: null, bytes: this.tokenBytes(id) }),
    );
    return { ok: true, tokens: [...startTokens, ...encoded.tokens] };
  }
}

function utf8Length(codePoint: number): number {
  if (codePoint < 0x80) return 1;
  if (codePoint < 0x800) return 2;
  if (codePoint < 0x10000) return 3;
  return 4;
}

/** Each token's code-point range, from its bytes; null when the bytes don't rebuild the text's UTF-8 exactly. */
export function codePointOffsets(pieces: readonly Uint8Array[], text: string): Array<[number, number]> | null {
  const textBytes = utf8.encode(text);
  let position = 0;
  for (const piece of pieces) {
    for (const byte of piece) {
      if (position >= textBytes.length || textBytes[position] !== byte) return null;
      position++;
    }
  }
  if (position !== textBytes.length) return null;

  const codePointOfByte = new Uint32Array(textBytes.length);
  let byteIndex = 0;
  let codePointIndex = 0;
  for (const character of text) {
    const length = utf8Length(character.codePointAt(0) as number);
    codePointOfByte.fill(codePointIndex, byteIndex, byteIndex + length);
    byteIndex += length;
    codePointIndex++;
  }

  const offsets: Array<[number, number]> = [];
  let start = 0;
  for (const piece of pieces) {
    const end = start + piece.length;
    offsets.push([codePointOfByte[start] as number, (codePointOfByte[end - 1] as number) + 1]);
    start = end;
  }
  return offsets;
}

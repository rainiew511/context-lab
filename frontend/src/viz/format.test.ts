import { describe, expect, it } from 'vitest';
import type { StatusMessage } from '../engine/messages';
import { bits, changeInPoints, describeToken, escapeWhitespace, fairPick, fileSize, percent, plainWord, showToken, switchedOffLabel, switchedOffPhrase, unescapeWhitespace } from './format';
import { announceStatus, describeStatus } from './status';

describe('percent', () => {
  it('shows one decimal, and <0.1% for tiny but nonzero probabilities', () => {
    expect([0.659, 0.042, 0.003, 0.0004, 0, 0.99999, 1].map(percent)).toEqual(['65.9%', '4.2%', '0.3%', '<0.1%', '0%', '100%', '100%']);
    expect(percent(Number.NaN)).toBe('–');
  });
});

describe('switchedOffPhrase and switchedOffLabel (DESIGN.md section 14)', () => {
  it('names one head or one layer, and counts anything more', () => {
    expect(switchedOffPhrase({ heads: [{ layer: 10, head: 7 }], layers: [] })).toBe('layer 10, head 7');
    expect(switchedOffLabel({ heads: [], layers: [11] })).toBe('Layer 11 off');
    expect(switchedOffLabel({ heads: [{ layer: 0, head: 1 }, { layer: 5, head: 3 }], layers: [] })).toBe('2 heads off');
    expect(switchedOffPhrase({ heads: [{ layer: 0, head: 1 }, { layer: 5, head: 3 }], layers: [11] })).toBe('2 heads and 1 layer');
    expect(switchedOffPhrase({ heads: [{ layer: 0, head: 1 }], layers: [3, 11] })).toBe('1 head and 2 layers');
  });
});

describe('showToken', () => {
  it('makes spaces, newlines, tabs and carriage returns visible', () => {
    expect(showToken(' Rome')).toBe('·Rome');
    expect(showToken('\n\n')).toBe('⏎⏎');
    expect(showToken('\t\r\n')).toBe('⇥␍⏎');
    expect(showToken(' a⟨E6 97⟩')).toBe('·a⟨E6 97⟩');
  });
});

describe('plainWord (DESIGN.md section 3)', () => {
  it('writes tokens as plain words in sentences, while chips keep their space marks', () => {
    expect(plainWord(' Rome')).toBe('Rome');
    expect(showToken(' Rome')).toBe('·Rome');
    expect([' strawberries', 'STAR', ' 1889'].map(plainWord)).toEqual(['strawberries', 'STAR', '1889']);
    expect([',', ' "', '<|endoftext|>', '⟨E6 97⟩'].map(plainWord)).toEqual(['“,”', '“"”', '“<|endoftext|>”', '“⟨E6 97⟩”']);
    expect(['\n', '\n\n', ' ', '\t'].map(plainWord)).toEqual(['a line break', 'a blank line', 'a space', 'a tab']);
  });
});

describe('describeToken and changeInPoints (DESIGN.md section 3)', () => {
  const token = { index: 15, id: 10598, piece: ' Rome', special: false, typedAsText: false, start: 56, end: 61, bucket: 'card:fake-news:b1' as const };
  it("names a prompt token's ID, position, characters and part for the hover card", () => {
    expect(describeToken(token, new Map([['fake-news:b1', 1]]))).toBe('ID 10598 · position 15 · characters 56 to 61 · card 1');
    expect(describeToken({ ...token, index: 0, id: 50256, special: true, start: null, end: null, bucket: 'special' }, new Map())).toBe('ID 50256 · position 0 · start token');
    expect(describeToken({ ...token, bucket: 'question', typedAsText: true }, new Map())).toBe('ID 10598 · position 15 · characters 56 to 61 · question · special token typed as text');
  });

  it('writes the change from A to B in percentage points', () => {
    expect([changeInPoints(0.004, 0.584), changeInPoints(0.081, 0.001), changeInPoints(0.3, 0.3001), changeInPoints(null, 0.2)]).toEqual([
      '+58.0 points',
      '−8.0 points',
      'no change',
      '',
    ]);
  });
});

describe('bits, fair picks and file sizes', () => {
  it('format entropy, its fair pick and model files', () => {
    expect(bits(3.6149)).toBe('3.61 bits');
    expect([4.57, 8.5, 1.5, 0].map(fairPick)).toEqual(['24', '362', '2.8', '1.0']);
    expect([497_891_156, 1_192_490_800, 210_000_000].map(fileSize)).toEqual(['498 MB', '1.2 GB', '210 MB']);
  });
});

describe('describeStatus (DESIGN.md section 13)', () => {
  const status = (change: Partial<StatusMessage>): StatusMessage => ({
    type: 'status',
    state: 'idle',
    model: 'gpt2',
    backend: null,
    receivedBytes: null,
    totalBytes: null,
    message: null,
    queueLength: 0,
    ...change,
  });

  it('names every engine state', () => {
    expect(describeStatus(null)).toBe('No model loaded');
    expect(describeStatus(status({ state: 'downloading', receivedBytes: 210e6, totalBytes: 497_891_156 }))).toBe(
      'Downloading GPT-2 small: 210 MB of 498 MB',
    );
    expect(describeStatus(status({ state: 'ready', backend: 'webgpu' }))).toBe('Ready · WebGPU');
    expect(describeStatus(status({ state: 'ready', backend: 'wasm' }))).toBe('Ready · CPU');
    expect(describeStatus(status({ state: 'ready', backend: 'wasm', message: 'WebGPU failed here' }))).toBe('Ready · CPU (WebGPU failed here)');
    expect(describeStatus(status({ state: 'busy', queueLength: 1 }))).toBe('Busy · 1 waiting');
    expect(describeStatus(status({ state: 'unavailable', model: 'qwen3-base', message: 'Qwen3-0.6B-Base needs WebGPU' }))).toBe(
      'Qwen3-0.6B-Base needs WebGPU',
    );
    expect(describeStatus(status({ state: 'failed', message: 'HTTP 404' }))).toBe('Couldn’t load GPT-2 small');
  });
});

describe('announceStatus (DESIGN.md section 13)', () => {
  const status = (change: Partial<StatusMessage>): StatusMessage => ({
    type: 'status',
    state: 'idle',
    model: 'gpt2',
    backend: null,
    receivedBytes: null,
    totalBytes: null,
    message: null,
    queueLength: 0,
    ...change,
  });

  it('says each load step once, without download progress or busy time', () => {
    expect(announceStatus(null)).toBe('');
    expect(announceStatus(status({ state: 'downloading', receivedBytes: 1e6, totalBytes: 497_891_156 }))).toBe('Downloading GPT-2 small');
    expect(announceStatus(status({ state: 'downloading', receivedBytes: 210e6, totalBytes: 497_891_156 }))).toBe('Downloading GPT-2 small');
    expect(announceStatus(status({ state: 'loading' }))).toBe('Loading GPT-2 small');
    expect(announceStatus(status({ state: 'ready', backend: 'webgpu' }))).toBe('GPT-2 small is ready');
    expect(announceStatus(status({ state: 'busy', backend: 'webgpu', queueLength: 2 }))).toBe('GPT-2 small is ready');
    expect(announceStatus(status({ state: 'failed' }))).toBe('Couldn’t load GPT-2 small');
  });
});

describe('escapeWhitespace and unescapeWhitespace', () => {
  it('write joiners on one line and read them back exactly', () => {
    expect(escapeWhitespace('\n \n\t\r\\')).toBe('\\n \\n\\t\\r\\\\');
    for (const joiner of ['\n\n', '\n \t\n', ' ', '', 'a\\nb', '\r\n\r\n']) {
      expect(unescapeWhitespace(escapeWhitespace(joiner))).toBe(joiner);
    }
  });
});

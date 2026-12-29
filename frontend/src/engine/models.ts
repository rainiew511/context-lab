/** The models the engine can load, each pinned to one commit of its Hugging Face repo. */

import type { HeadSelection } from './attention';

/** A model the page offers; its versions with fewer bits per weight share its tokenizer, layers and heads. */
export type FamilyKey = 'gpt2' | 'qwen3-base';
/** One model file: a model's original, or its 8-bit or 4-bit version (DESIGN.md section 14). */
export type ModelKey = FamilyKey | 'gpt2-8bit' | 'gpt2-4bit' | 'qwen3-base-8bit' | 'qwen3-base-4bit';
export type Backend = 'webgpu' | 'wasm';

export interface ModelEntry {
  readonly key: ModelKey;
  /** The model this file is a version of; the original's own key. */
  readonly family: FamilyKey;
  /** Bits per weight: 32 or 16 in the original, 8 or 4 in a rounded version (DESIGN.md section 14). */
  readonly bits: 32 | 16 | 8 | 4;
  readonly label: string;
  readonly repository: string;
  readonly commit: string;
  /** The model file and its check file in the repository at that commit. */
  readonly modelFile: string;
  readonly checkFile: string;
  readonly fileBytes: number;
  readonly fileSha256: string;
  /**
   * How the file stores its weights. Every file calculates in float32: float16 weights pass through a Cast to float32,
   * 8-bit ones through a Cast and a Mul by their group's scale, and ONNX Runtime's MatMulNBits reads 4-bit ones.
   */
  readonly weightPrecision: 'float32' | 'float16' | 'int8' | 'int4';
  /** ONNX Runtime graph optimizers to turn off when creating the session. */
  readonly disabledGraphOptimizers: readonly string[];
  readonly backends: readonly Backend[];
  /** Token IDs the page puts before the prompt; neither tokenizer adds any on its own. */
  readonly startTokenIds: readonly number[];
  readonly endOfTextId: number;
  readonly layers: number;
  readonly heads: number;
  /** The head the attention view opens on (DESIGN.md section 9). */
  readonly startingHead: HeadSelection;
  readonly keyValueHeads: number;
  readonly hiddenSize: number;
  /** Rows of the model's output, one per token ID. */
  readonly vocabularySize: number;
  /** Token IDs the tokenizer defines, 0 up to this; output rows past them have no token, so they are never picked, listed or accepted. */
  readonly tokenCount: number;
  /** Largest allowed difference from PyTorch float32 in next-token probabilities in the browser (DESIGN.md section 16). */
  readonly probabilityTolerance: number;
  /** The same, for runs with parts switched off (DESIGN.md section 16). */
  readonly switchedOffProbabilityTolerance: number;
}

const GPT2_SMALL: ModelEntry = {
  key: 'gpt2',
  family: 'gpt2',
  bits: 32,
  label: 'GPT-2 small',
  repository: 'rainiew511/context-lab-gpt2',
  commit: '9001919e1944729d60d24c0a4960e040dac51712',
  modelFile: 'model.onnx',
  checkFile: 'check.json',
  fileBytes: 497_906_822,
  fileSha256: '4a50afa68757f8107f12b5e73240d99467a2749963da1380cb7454b3810ed86a',
  weightPrecision: 'float32',
  disabledGraphOptimizers: [],
  backends: ['webgpu', 'wasm'],
  startTokenIds: [50_256],
  endOfTextId: 50_256,
  layers: 12,
  heads: 12,
  startingHead: { layer: 10, head: 7 },
  keyValueHeads: 12,
  hiddenSize: 768,
  vocabularySize: 50_257,
  tokenCount: 50_257,
  probabilityTolerance: 2e-5,
  switchedOffProbabilityTolerance: 2e-5,
};

const QWEN3_BASE: ModelEntry = {
  key: 'qwen3-base',
  family: 'qwen3-base',
  bits: 16,
  label: 'Qwen3-0.6B-Base',
  repository: 'rainiew511/context-lab-qwen3-0.6b-base',
  commit: '309eb07280f24a95b76bc7e2455a23445042cf99',
  modelFile: 'model.onnx',
  checkFile: 'check.json',
  fileBytes: 1_192_524_798,
  fileSha256: 'd240948519a25ec44fad804644a71bd542ba5fd1e8edd1e046e32ab8b5f6201a',
  weightPrecision: 'float16',
  // Both would replace the float16 weights with float32 copies while loading, which runs out of the 4 GiB WebAssembly memory.
  disabledGraphOptimizers: ['ConstantFolding', 'FuseFp16InitializerToFp32NodeTransformer'],
  backends: ['webgpu'],
  startTokenIds: [],
  endOfTextId: 151_643,
  layers: 28,
  heads: 16,
  startingHead: { layer: 11, head: 10 },
  keyValueHeads: 8,
  hiddenSize: 1024,
  vocabularySize: 151_936,
  // 151,643 vocabulary tokens and 22 added tokens.
  tokenCount: 151_665,
  probabilityTolerance: 1e-5,
  // With layer 0 off, the file's float16 weights alone put the check prompt 1.5e-5 from PyTorch (ONNX Runtime CPU, 22 December).
  switchedOffProbabilityTolerance: 2e-5,
};

/** A model's 8-bit or 4-bit version: its weights rounded, in its repository at the commit that added the file (DESIGN.md section 14). */
function rounded(original: ModelEntry, key: ModelKey, bits: 8 | 4, commit: string, fileBytes: number, fileSha256: string, disabledGraphOptimizers: readonly string[]): ModelEntry {
  return {
    ...original,
    key,
    bits,
    label: `${original.label} in ${bits} bits`,
    commit,
    modelFile: `model-${bits}bit.onnx`,
    checkFile: `check-${bits}bit.json`,
    fileBytes,
    fileSha256,
    weightPrecision: bits === 8 ? 'int8' : 'int4',
    disabledGraphOptimizers,
  };
}

export const MODELS: Readonly<Record<ModelKey, ModelEntry>> = {
  gpt2: GPT2_SMALL,
  'qwen3-base': QWEN3_BASE,
  // ConstantFolding would turn the 8-bit weights into float32 copies while loading: 3.6 GB in Chrome instead of 1.8 GB.
  'gpt2-8bit': rounded(GPT2_SMALL, 'gpt2-8bit', 8, 'd8dfed3ab9959c9b813e2a39baea08fd67b47a2d', 297_182_324, 'b2b0ffd81230c614fa8018c00b7c81084e638c7bd1b8289bc0357daa4f83e8fc', ['ConstantFolding']),
  'gpt2-4bit': rounded(GPT2_SMALL, 'gpt2-4bit', 4, 'd8dfed3ab9959c9b813e2a39baea08fd67b47a2d', 235_385_158, 'e59b2e381fe1ce2b4312834cde7a56d4e0da79828ac232fbaadf9e2f348f7db8', []),
  'qwen3-base-8bit': rounded(QWEN3_BASE, 'qwen3-base-8bit', 8, '88cdcf3ac5a6a2ceaf20383e43ca98512bdcfd66', 982_270_686, 'd96b27f1414e8e5d13d372378d3ea2fab1723bfaa0c9e93853ae541cef5d1a24', QWEN3_BASE.disabledGraphOptimizers),
  'qwen3-base-4bit': rounded(QWEN3_BASE, 'qwen3-base-4bit', 4, '88cdcf3ac5a6a2ceaf20383e43ca98512bdcfd66', 684_220_899, '994b779da0bcc429017ac6a74003553472564c492680d263bf4582792b78dcd0', QWEN3_BASE.disabledGraphOptimizers),
};

/** The models the page offers, and each one's versions from the most bits per weight to the fewest. */
export const FAMILIES: readonly FamilyKey[] = ['gpt2', 'qwen3-base'];
export const VERSIONS: Readonly<Record<FamilyKey, readonly ModelKey[]>> = {
  gpt2: ['gpt2', 'gpt2-8bit', 'gpt2-4bit'],
  'qwen3-base': ['qwen3-base', 'qwen3-base-8bit', 'qwen3-base-4bit'],
};

export function fileUrl(model: ModelEntry, fileName: string): string {
  return `https://huggingface.co/${model.repository}/resolve/${model.commit}/${fileName}`;
}

/** The model file's inputs, in the order the export wrote them: the token IDs, the switches and the lens's token. */
export const INPUT_NAMES: readonly string[] = ['input_ids', 'head_switches', 'attention_switches', 'feed_forward_switches', 'lens_position'];

/** The output with the logit lens at one token (DESIGN.md section 10). */
export const LENS_OUTPUT_NAME = 'lens_logits';

/** The model file's outputs, in the order the export wrote them. */
export function outputNames(model: ModelEntry): string[] {
  const names = ['logits'];
  for (let layer = 0; layer < model.layers; layer++) names.push(`attn.${layer}`);
  for (let layer = 0; layer <= model.layers; layer++) names.push(`hidden.${layer}`);
  names.push(LENS_OUTPUT_NAME);
  return names;
}

export function expectedShape(model: ModelEntry, outputName: string, sequenceLength: number): number[] {
  if (outputName === 'logits') return [1, sequenceLength, model.vocabularySize];
  if (outputName.startsWith('attn.')) return [1, model.heads, sequenceLength, sequenceLength];
  if (outputName === LENS_OUTPUT_NAME) return [model.layers + 1, model.vocabularySize];
  return [1, sequenceLength, model.hiddenSize];
}

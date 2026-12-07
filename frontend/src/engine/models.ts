/** The models the engine can load, each pinned to one commit of its Hugging Face repo. */

import type { HeadSelection } from './attention';

export type ModelKey = 'gpt2' | 'qwen3-base';
export type Backend = 'webgpu' | 'wasm';

export interface ModelEntry {
  readonly key: ModelKey;
  readonly label: string;
  readonly repository: string;
  readonly commit: string;
  readonly fileBytes: number;
  readonly fileSha256: string;
  /** How the file stores its weights. Both files calculate in float32; float16 weights pass through a Cast to float32. */
  readonly weightPrecision: 'float32' | 'float16';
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
}

export const MODELS: Readonly<Record<ModelKey, ModelEntry>> = {
  gpt2: {
    key: 'gpt2',
    label: 'GPT-2 small',
    repository: 'rainiew511/context-lab-gpt2',
    commit: '1d66787329357f0ac09ee4b17250bdba6da8e693',
    fileBytes: 497_891_156,
    fileSha256: '81a27e864d7ae906ec2cbb5ff595bb427e6b35cfd0613e6e4d08d04ef4f080be',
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
  },
  'qwen3-base': {
    key: 'qwen3-base',
    label: 'Qwen3-0.6B-Base',
    repository: 'rainiew511/context-lab-qwen3-0.6b-base',
    commit: 'aa2ddc2ddcc075ec457e32fc490a5ffdcc5f7b19',
    fileBytes: 1_192_490_800,
    fileSha256: '1422e7cb73f256155d8d6e17ba7eda764c4b7957818b17f02980581fc45a25dd',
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
  },
};

export function fileUrl(model: ModelEntry, fileName: string): string {
  return `https://huggingface.co/${model.repository}/resolve/${model.commit}/${fileName}`;
}

/** The model file's outputs, in the order the export wrote them. */
export function outputNames(model: ModelEntry): string[] {
  const names = ['logits'];
  for (let layer = 0; layer < model.layers; layer++) names.push(`attn.${layer}`);
  for (let layer = 0; layer <= model.layers; layer++) names.push(`hidden.${layer}`);
  return names;
}

export function expectedShape(model: ModelEntry, outputName: string, sequenceLength: number): number[] {
  if (outputName === 'logits') return [1, sequenceLength, model.vocabularySize];
  if (outputName.startsWith('attn.')) return [1, model.heads, sequenceLength, sequenceLength];
  return [1, sequenceLength, model.hiddenSize];
}

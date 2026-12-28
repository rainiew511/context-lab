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
  /** The same, for runs with parts switched off (DESIGN.md section 16). */
  readonly switchedOffProbabilityTolerance: number;
}

export const MODELS: Readonly<Record<ModelKey, ModelEntry>> = {
  gpt2: {
    key: 'gpt2',
    label: 'GPT-2 small',
    repository: 'rainiew511/context-lab-gpt2',
    commit: '9001919e1944729d60d24c0a4960e040dac51712',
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
  },
  'qwen3-base': {
    key: 'qwen3-base',
    label: 'Qwen3-0.6B-Base',
    repository: 'rainiew511/context-lab-qwen3-0.6b-base',
    commit: '309eb07280f24a95b76bc7e2455a23445042cf99',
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
  },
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

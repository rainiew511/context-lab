import { Tensor, type InferenceSession } from 'onnxruntime-web/webgpu';
import { expectedShape, outputNames, type ModelEntry } from './models';
import { finalPositionLogits, softmax, topTokens } from './probabilities';
import type { ModelTokenizer } from './tokenize';

/** The parts of the model's check.json the self-test uses. */
export interface CheckReport {
  readonly file_sha256: string;
  readonly self_test: {
    readonly prompt: string;
    readonly input_ids: readonly number[];
    readonly top_5: ReadonlyArray<{ readonly id: number; readonly piece: string; readonly probability: number }>;
  };
}

export interface TopTokenComparison {
  readonly piece: string;
  readonly expectedId: number;
  readonly actualId: number | null;
  readonly expectedProbability: number;
  /** This run's probability for the expected token ID. */
  readonly probability: number;
  readonly difference: number;
}

export interface SelfTestResult {
  readonly passed: boolean;
  readonly failures: readonly string[];
  readonly tokenCount: number;
  readonly outputCount: number;
  readonly attentionOutputs: number;
  readonly logitsStorage: string;
  readonly topFive: readonly TopTokenComparison[];
  readonly largestProbabilityDifference: number;
  readonly tolerance: number;
  readonly runMilliseconds: number;
}

function same(first: readonly unknown[], second: readonly unknown[]): boolean {
  return first.length === second.length && first.every((value, index) => value === second[index]);
}

/**
 * Checks a new session before it is used: the output names and shapes, one attention output per layer,
 * and the check prompt's top 5 next tokens against the values recorded at export (DESIGN.md section 10).
 */
export async function runSelfTest(
  session: InferenceSession,
  model: ModelEntry,
  tokenizer: ModelTokenizer,
  check: CheckReport,
): Promise<SelfTestResult> {
  const failures: string[] = [];
  const reference = check.self_test;

  if (check.file_sha256 !== model.fileSha256) failures.push('check.json describes a different model file');
  if (!same(session.inputNames, ['input_ids'])) failures.push(`inputs are [${session.inputNames.join(', ')}], expected [input_ids]`);
  const expectedNames = outputNames(model);
  if (!same(session.outputNames, expectedNames)) {
    failures.push(`outputs are [${session.outputNames.join(', ')}], expected the ${expectedNames.length} outputs logits, attn.*, hidden.*`);
  }

  const encoded = tokenizer.encodePrompt(reference.prompt);
  if (!encoded.ok) failures.push(`the check prompt could not be tokenized: ${encoded.reason}`);
  else if (!same(encoded.tokens.map((token) => token.id), reference.input_ids)) {
    failures.push('the check prompt tokenized differently from check.json');
  }

  const sequenceLength = reference.input_ids.length;
  const inputIds = new Tensor('int64', BigInt64Array.from(reference.input_ids, (id) => BigInt(id)), [1, sequenceLength]);
  const start = performance.now();
  const outputs = await session.run({ input_ids: inputIds });
  const runMilliseconds = performance.now() - start;

  let attentionOutputs = 0;
  for (const name of expectedNames) {
    const tensor = outputs[name];
    if (tensor === undefined) {
      failures.push(`${name} is missing`);
      continue;
    }
    const shape = expectedShape(model, name, sequenceLength);
    if (!same(tensor.dims, shape)) failures.push(`${name} has shape [${tensor.dims.join(', ')}], expected [${shape.join(', ')}]`);
    else if (name.startsWith('attn.')) attentionOutputs++;
  }
  if (attentionOutputs !== model.layers) {
    failures.push(`${attentionOutputs} attention outputs have the right shape, expected one per layer (${model.layers})`);
  }

  let topFive: TopTokenComparison[] = [];
  let largestProbabilityDifference = Infinity;
  let logitsStorage = 'missing';
  const logits = outputs.logits;
  if (logits !== undefined && same(logits.dims, expectedShape(model, 'logits', sequenceLength))) {
    const finalLogits = finalPositionLogits(logits, model.vocabularySize);
    logitsStorage = finalLogits.storage;
    const probabilities = softmax(finalLogits.values);
    const actualTop = topTokens(probabilities, reference.top_5.length);
    topFive = reference.top_5.map((expected, rank) => {
      const probability = probabilities[expected.id] as number;
      return {
        piece: expected.piece,
        expectedId: expected.id,
        actualId: actualTop[rank]?.id ?? null,
        expectedProbability: expected.probability,
        probability,
        difference: Math.abs(probability - expected.probability),
      };
    });
    largestProbabilityDifference = Math.max(...topFive.map((comparison) => comparison.difference));
    if (topFive.some((comparison) => comparison.actualId !== comparison.expectedId)) {
      failures.push('the top 5 next tokens differ from check.json');
    }
    if (!(largestProbabilityDifference <= model.probabilityTolerance)) {
      failures.push(
        `the largest probability difference, ${largestProbabilityDifference.toExponential(2)}, is above the tolerance ${model.probabilityTolerance}`,
      );
    }
  }

  for (const tensor of Object.values(outputs)) tensor.dispose();
  inputIds.dispose();

  return {
    passed: failures.length === 0,
    failures,
    tokenCount: sequenceLength,
    outputCount: Object.keys(outputs).length,
    attentionOutputs,
    logitsStorage,
    topFive,
    largestProbabilityDifference,
    tolerance: model.probabilityTolerance,
    runMilliseconds,
  };
}

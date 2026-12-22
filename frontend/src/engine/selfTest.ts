import type { InferenceSession, Tensor } from 'onnxruntime-web/webgpu';
import { modelInputs } from './analyze';
import { expectedShape, outputNames, type ModelEntry } from './models';
import { finalPositionLogits, softmax, topTokens } from './probabilities';
import { EVERYTHING_ON, INPUT_NAMES, canonicalSwitchedOff, type SwitchedOff } from './switches';
import type { ModelTokenizer } from './tokenize';

interface ExpectedToken {
  readonly id: number;
  readonly piece: string;
  readonly probability: number;
}

/** The parts of the model's check.json the self-test uses. */
export interface CheckReport {
  readonly file_sha256: string;
  readonly self_test: {
    readonly prompt: string;
    readonly input_ids: readonly number[];
    readonly top_5: readonly ExpectedToken[];
    /** The check prompt again with one head and one layer switched off (DESIGN.md section 10). */
    readonly switched_off: SwitchedOff & { readonly top_5: readonly ExpectedToken[] };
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
  /** The check prompt with the parts in check.json switched off. */
  readonly switchedOff: {
    readonly topFive: readonly TopTokenComparison[];
    readonly largestProbabilityDifference: number;
    readonly tolerance: number;
  };
  readonly runMilliseconds: number;
}

function same(first: readonly unknown[], second: readonly unknown[]): boolean {
  return first.length === second.length && first.every((value, index) => value === second[index]);
}

/** What a run's next tokens look like against the expected top 5: the same tokens in the same order, within the tolerance. */
function compareTopFive(
  logits: Tensor | undefined,
  model: ModelEntry,
  sequenceLength: number,
  expectedTop: readonly ExpectedToken[],
  tolerance: number,
  name: string,
  failures: string[],
): { readonly topFive: TopTokenComparison[]; readonly largestProbabilityDifference: number; readonly logitsStorage: string } {
  if (logits === undefined || !same(logits.dims, expectedShape(model, 'logits', sequenceLength))) {
    failures.push(`${name}: the logits are missing or have the wrong shape`);
    return { topFive: [], largestProbabilityDifference: Infinity, logitsStorage: 'missing' };
  }
  const finalLogits = finalPositionLogits(logits, model.vocabularySize);
  const probabilities = softmax(finalLogits.values);
  const actualTop = topTokens(probabilities, expectedTop.length);
  const topFive = expectedTop.map((expected, rank) => {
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
  const largestProbabilityDifference = Math.max(...topFive.map((comparison) => comparison.difference));
  if (topFive.some((comparison) => comparison.actualId !== comparison.expectedId)) failures.push(`${name}: the top 5 next tokens differ from check.json`);
  if (!(largestProbabilityDifference <= tolerance)) {
    failures.push(`${name}: the largest probability difference, ${largestProbabilityDifference.toExponential(2)}, is above the tolerance ${tolerance}`);
  }
  return { topFive, largestProbabilityDifference, logitsStorage: finalLogits.storage };
}

/**
 * Checks a new session before it is used: the input and output names and shapes, one attention output per layer,
 * and the check prompt's top 5 next tokens against the values recorded at export, with every switch on and with
 * the parts in check.json switched off (DESIGN.md section 10).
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
  if (!same(session.inputNames, INPUT_NAMES)) failures.push(`inputs are [${session.inputNames.join(', ')}], expected [${INPUT_NAMES.join(', ')}]`);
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
  const inputs = modelInputs(model, reference.input_ids, EVERYTHING_ON);
  const start = performance.now();
  const outputs = await session.run(inputs);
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
  const everythingOn = compareTopFive(outputs.logits, model, sequenceLength, reference.top_5, model.probabilityTolerance, 'the check prompt', failures);
  const outputCount = Object.keys(outputs).length;
  for (const tensor of [...Object.values(outputs), ...Object.values(inputs)]) tensor.dispose();

  let partsOff: ReturnType<typeof compareTopFive> = { topFive: [], largestProbabilityDifference: Infinity, logitsStorage: 'missing' };
  if (reference.switched_off === undefined) {
    failures.push('check.json has no switched-off case');
  } else {
    const switchedOff = canonicalSwitchedOff(reference.switched_off);
    const switchedInputs = modelInputs(model, reference.input_ids, switchedOff);
    const switchedOutputs = await session.run(switchedInputs, ['logits']);
    const name = `the check prompt with ${switchedOff.heads.length} heads and ${switchedOff.layers.length} layers off`;
    partsOff = compareTopFive(switchedOutputs.logits, model, sequenceLength, reference.switched_off.top_5, model.switchedOffProbabilityTolerance, name, failures);
    for (const tensor of [...Object.values(switchedOutputs), ...Object.values(switchedInputs)]) tensor.dispose();
  }

  return {
    passed: failures.length === 0,
    failures,
    tokenCount: sequenceLength,
    outputCount,
    attentionOutputs,
    logitsStorage: everythingOn.logitsStorage,
    topFive: everythingOn.topFive,
    largestProbabilityDifference: everythingOn.largestProbabilityDifference,
    tolerance: model.probabilityTolerance,
    switchedOff: {
      topFive: partsOff.topFive,
      largestProbabilityDifference: partsOff.largestProbabilityDifference,
      tolerance: model.switchedOffProbabilityTolerance,
    },
    runMilliseconds,
  };
}

import { useEffect, useState } from 'react';
import type { EngineClient } from './engine/client';
import type { AnalyzeResult, LoadReport, StatusMessage } from './engine/messages';
import { MODELS, type ModelKey } from './engine/models';

const MEGABYTE = 1_000_000;
const EXAMPLE_PROMPT = 'The Eiffel Tower is in Rome.\n\nThe Eiffel Tower is in the city of';

function describeStatus(status: StatusMessage | null): string {
  if (status === null) return 'idle';
  const parts: string[] = [status.state];
  if (status.model !== null) parts.push(MODELS[status.model].label);
  if (status.backend !== null) parts.push(status.backend === 'webgpu' ? 'WebGPU' : 'CPU');
  if (status.receivedBytes !== null && status.totalBytes !== null) {
    parts.push(`${Math.round(status.receivedBytes / MEGABYTE)} MB of ${Math.round(status.totalBytes / MEGABYTE)} MB`);
  }
  if (status.queueLength > 0) parts.push(`${status.queueLength} waiting`);
  if (status.message !== null) parts.push(status.message);
  return parts.join(', ');
}

function messageOf(reason: unknown): string {
  return reason instanceof Error ? reason.message : String(reason);
}

/** One run: its tokens with their buckets, and the most probable next tokens. */
function Analysis({ result }: { readonly result: AnalyzeResult }) {
  return (
    <section data-testid="analysis">
      <p>
        Run {result.runId}: {result.limit.used} tokens of {result.limit.maxTokens}, forward pass{' '}
        {Math.round(result.timingMilliseconds.forward)} ms on {result.metadata.backend === 'webgpu' ? 'WebGPU' : 'the CPU'}
      </p>
      <p>
        {result.tokens.map((token) => (
          <code key={token.index} title={`ID ${token.id}, ${token.bucket}`}>
            {JSON.stringify(token.piece)}{' '}
          </code>
        ))}
      </p>
      <table>
        <caption>After the last prompt token (entropy {result.next.entropyBits.toFixed(2)} bits)</caption>
        <tbody>
          {result.next.top.map((token) => (
            <tr key={token.id}>
              <td>
                <code>{JSON.stringify(token.piece)}</code>
              </td>
              <td>{(token.p * 100).toFixed(2)}%</td>
            </tr>
          ))}
        </tbody>
      </table>
    </section>
  );
}

/** Loads a model in the engine worker, shows the engine's status and load report, and runs typed prompts. */
export function EngineCheckPage({ engine }: { readonly engine: EngineClient }) {
  const [status, setStatus] = useState<StatusMessage | null>(null);
  const [report, setReport] = useState<LoadReport | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [prompt, setPrompt] = useState(EXAMPLE_PROMPT);
  const [revision, setRevision] = useState(0);
  const [result, setResult] = useState<AnalyzeResult | null>(null);

  useEffect(() => engine.onStatus(setStatus), [engine]);

  function load(model: ModelKey): void {
    setReport(null);
    setResult(null);
    setError(null);
    engine.load(model).then(setReport, (reason: unknown) => setError(messageOf(reason)));
  }

  function analyze(model: ModelKey): void {
    const nextRevision = revision + 1;
    setRevision(nextRevision);
    setError(null);
    const length = [...prompt].length;
    engine
      .analyze({
        slot: { slot: 'A', lifecycle: 'engine-check', revision: nextRevision },
        model,
        prompt,
        segments: length === 0 ? [] : [{ kind: 'question', start: 0, end: length }],
      })
      .then(setResult, (reason: unknown) => setError(messageOf(reason)));
  }

  return (
    <main>
      <h1>Context Lab: engine check</h1>
      <p>Loads a model in a Web Worker, checks the file and runs the self-test, then runs typed prompts.</p>
      {Object.values(MODELS).map((model) => (
        <button key={model.key} type="button" onClick={() => load(model.key)}>
          Load {model.label}
        </button>
      ))}
      <p data-testid="status">Status: {describeStatus(status)}</p>
      {error !== null && <p role="alert">{error}</p>}
      {report !== null && (
        <section>
          <h2>Prompt for {MODELS[report.model].label}</h2>
          <textarea aria-label="Prompt" rows={4} cols={80} value={prompt} onChange={(event) => setPrompt(event.target.value)} />
          <p>
            <button type="button" onClick={() => analyze(report.model)}>
              Analyze
            </button>
          </p>
        </section>
      )}
      {result !== null && <Analysis result={result} />}
      {report !== null && <pre data-testid="report">{JSON.stringify(report, null, 2)}</pre>}
    </main>
  );
}

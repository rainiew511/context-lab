import { useEffect, useState } from 'react';
import type { EngineClient } from './engine/client';
import type { LoadReport, StatusMessage } from './engine/messages';
import { MODELS, type ModelKey } from './engine/models';

const MEGABYTE = 1_000_000;

function describeStatus(status: StatusMessage | null): string {
  if (status === null) return 'idle';
  const parts: string[] = [status.state];
  if (status.model !== null) parts.push(MODELS[status.model].label);
  if (status.backend !== null) parts.push(status.backend === 'webgpu' ? 'WebGPU' : 'CPU');
  if (status.receivedBytes !== null && status.totalBytes !== null) {
    parts.push(`${Math.round(status.receivedBytes / MEGABYTE)} MB of ${Math.round(status.totalBytes / MEGABYTE)} MB`);
  }
  if (status.message !== null) parts.push(status.message);
  return parts.join(', ');
}

/** Loads a model in the engine worker and shows the engine's status and load report. */
export function EngineCheckPage({ engine }: { readonly engine: EngineClient }) {
  const [status, setStatus] = useState<StatusMessage | null>(null);
  const [report, setReport] = useState<LoadReport | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => engine.onStatus(setStatus), [engine]);

  function load(model: ModelKey): void {
    setReport(null);
    setError(null);
    engine.load(model).then(setReport, (reason: unknown) => setError(reason instanceof Error ? reason.message : String(reason)));
  }

  return (
    <main>
      <h1>Context Lab: engine check</h1>
      <p>Loads a model in a Web Worker, checks the file and runs the self-test.</p>
      {Object.values(MODELS).map((model) => (
        <button key={model.key} type="button" onClick={() => load(model.key)}>
          Load {model.label}
        </button>
      ))}
      <p data-testid="status">Status: {describeStatus(status)}</p>
      {error !== null && <p role="alert">{error}</p>}
      {report !== null && <pre data-testid="report">{JSON.stringify(report, null, 2)}</pre>}
    </main>
  );
}

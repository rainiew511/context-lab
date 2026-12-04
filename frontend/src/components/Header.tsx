import { MODELS, type ModelKey } from '../engine/models';
import { EXAMPLES, type ExampleId } from '../examples/examples';
import { usePage } from '../state/usePage';
import { describeStatus } from '../viz/status';

/** Engine status from the worker's latest status message (DESIGN.md section 13). */
export function EngineStatus() {
  const status = usePage((state) => state.engine.status);
  return (
    <p className="status" data-state={status?.state ?? 'idle'} role="status" aria-live="polite" data-testid="engine-status">
      <span className="status-dot" aria-hidden="true" />
      {describeStatus(status)}
    </p>
  );
}

export function Header() {
  const model = usePage((state) => state.model);
  const selectModel = usePage((state) => state.selectModel);
  const loadExample = usePage((state) => state.loadExample);
  return (
    <header className="topbar">
      <h1>Context Lab</h1>
      <div className="topbar-controls">
        <select
          aria-label="Load example"
          value=""
          onChange={(event) => {
            if (event.target.value !== '') void loadExample(event.target.value as ExampleId);
          }}
        >
          <option value="">Load example…</option>
          {EXAMPLES.map((example) => (
            <option key={example.id} value={example.id}>
              {example.title}: {example.summary}
            </option>
          ))}
        </select>
        <label>
          Model{' '}
          <select aria-label="Model" value={model} onChange={(event) => void selectModel(event.target.value as ModelKey)}>
            {Object.values(MODELS).map((entry) => (
              <option key={entry.key} value={entry.key}>
                {entry.label}
              </option>
            ))}
          </select>
        </label>
        <EngineStatus />
      </div>
    </header>
  );
}

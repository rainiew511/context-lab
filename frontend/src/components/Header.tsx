import { MODELS, type ModelKey } from '../engine/models';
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
  return (
    <header className="topbar">
      <h1>Context Lab</h1>
      <div className="topbar-controls">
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

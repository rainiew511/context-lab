import { FAMILIES, MODELS, type ModelKey } from '../engine/models';
import { waitsForClick } from '../state/store';
import { usePage } from '../state/usePage';
import { announceStatus, describeStatus } from '../viz/status';
import { ExamplePills } from './ExamplePills';
import { ShowSwitch } from './InspectionBar';

/** Engine status from the worker's latest status message, or that the chosen model waits for the visitor's click (DESIGN.md section 13). */
export function EngineStatus() {
  const status = usePage((state) => state.engine.status);
  const waiting = usePage(waitsForClick);
  return (
    <>
      <p className="status" data-state={waiting ? 'waiting' : (status?.state ?? 'idle')} data-testid="engine-status">
        <span className="status-dot" aria-hidden="true" />
        {waiting ? 'Not downloaded yet' : describeStatus(status)}
      </p>
      <span className="visually-hidden" role="status" data-testid="engine-announcement">
        {waiting ? 'Not downloaded yet' : announceStatus(status)}
      </span>
    </>
  );
}

/**
 * The title, the example pills with the A · B · A vs B switch beside them while the results are closed, the model and the
 * engine status (DESIGN.md section 3).
 */
export function Header({ resultsOpen }: { readonly resultsOpen: boolean }) {
  const model = usePage((state) => state.model);
  const selectModel = usePage((state) => state.selectModel);
  return (
    <header className="topbar">
      <div className="title">
        <h1>Context Lab</h1>
        <p className="tagline">how the context changes what a model predicts</p>
      </div>
      <div className="topbar-row">
        <div className="topbar-start">
          <ExamplePills />
          {!resultsOpen && <ShowSwitch />}
        </div>
        <div className="topbar-controls">
          <label className="model-choice">
            Model{' '}
            <select aria-label="Model" value={MODELS[model].family} onChange={(event) => void selectModel(event.target.value as ModelKey)}>
              {FAMILIES.map((family) => MODELS[family]).map((entry) => (
                <option key={entry.key} value={entry.key}>
                  {entry.label}
                </option>
              ))}
            </select>
          </label>
          <EngineStatus />
        </div>
      </div>
    </header>
  );
}

import { MODELS } from '../engine/models';
import { canRunHere, waitsForClick } from '../state/store';
import { usePage } from '../state/usePage';
import { fileSize } from '../viz/format';

/**
 * Below the prompts: Run both once the model is ready; until then, what the model needs first: the visitor's click to
 * download it, its download, a retry after a failed load, or another model (DESIGN.md sections 10 and 13).
 */
export function RunArea() {
  const model = usePage((state) => state.model);
  const engine = usePage((state) => state.engine);
  const runnable = usePage((state) => canRunHere(state, state.model));
  const waiting = usePage(waitsForClick);
  const hasB = usePage((state) => state.slots.B !== undefined);
  const loadModel = usePage((state) => state.loadModel);
  const selectModel = usePage((state) => state.selectModel);
  const runBoth = usePage((state) => state.runBoth);
  const entry = MODELS[model];

  if (!runnable) {
    return (
      <div className="run-area">
        <p className="note">{entry.label} needs WebGPU, which this browser doesn't offer. GPT-2 small runs on the CPU.</p>
        <button type="button" className="button" onClick={() => void selectModel('gpt2')}>
          Use GPT-2 small
        </button>
      </div>
    );
  }
  const failed = engine.loadError?.model === model && engine.loadingModel !== model ? engine.loadError : null;
  if (failed !== null) {
    return (
      <div className="run-area">
        <p className="error" role="alert">
          {failed.message}
        </p>
        <button type="button" className="button" onClick={() => void loadModel(model)}>
          Try again
        </button>
      </div>
    );
  }
  if (waiting) {
    return (
      <div className="run-area" data-waiting="">
        <button type="button" className="button live" onClick={() => void loadModel(model)}>
          Run it live in your browser ({fileSize(entry.fileBytes)}, once)
        </button>
        <p className="note">{entry.label} downloads from Hugging Face once and stays in this browser. What you type never leaves it.</p>
      </div>
    );
  }
  if (engine.loadedModel !== model) {
    const status = engine.status;
    const downloading = status?.state === 'downloading' && status.model === model && status.totalBytes ? status : null;
    const share = downloading === null ? null : (downloading.receivedBytes ?? 0) / (downloading.totalBytes ?? 1);
    return (
      <div className="run-area">
        <p className="note">
          {downloading === null
            ? `Loading ${entry.label}…`
            : `Downloading ${entry.label}: ${fileSize(downloading.receivedBytes ?? 0)} of ${fileSize(downloading.totalBytes ?? 0)}`}
        </p>
        {share !== null && (
          <div className="progress" role="progressbar" aria-label={`Downloading ${entry.label}`} aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(share * 100)}>
            <span style={{ width: `${share * 100}%` }} />
          </div>
        )}
      </div>
    );
  }
  if (!hasB) return null;
  return (
    <div className="run-area">
      <button type="button" className="button strong" onClick={() => void runBoth()}>
        Run both
      </button>
    </div>
  );
}

import { MODELS } from '../engine/models';
import { canRunHere } from '../state/store';
import { usePage } from '../state/usePage';
import { fileSize } from '../viz/format';

/** Shown until the chosen model is ready: why it can't run here, its download progress, or why loading failed and a retry. */
export function ModelLoader() {
  const model = usePage((state) => state.model);
  const engine = usePage((state) => state.engine);
  const runnable = usePage((state) => canRunHere(state, state.model));
  const loadModel = usePage((state) => state.loadModel);
  const selectModel = usePage((state) => state.selectModel);
  if (engine.loadedModel === model) return null;
  const entry = MODELS[model];

  if (!runnable) {
    return (
      <section className="panel loader" aria-label="Model">
        <p>{entry.label} needs WebGPU, which this browser doesn't offer. GPT-2 small runs on the CPU.</p>
        <button type="button" className="button" onClick={() => void selectModel('gpt2')}>
          Use GPT-2 small
        </button>
      </section>
    );
  }
  const failed = engine.loadError?.model === model && engine.loadingModel !== model ? engine.loadError : null;
  if (failed !== null) {
    return (
      <section className="panel loader" aria-label="Model">
        <p className="error" role="alert">
          {failed.message}
        </p>
        <button type="button" className="button primary" onClick={() => void loadModel(model)}>
          Try again
        </button>
      </section>
    );
  }
  const status = engine.status;
  const share = status?.state === 'downloading' && status.model === model && status.totalBytes ? (status.receivedBytes ?? 0) / status.totalBytes : null;
  return (
    <section className="panel loader" aria-label="Model">
      <p>
        {share === null
          ? `Loading ${entry.label}`
          : `Downloading ${entry.label} (${fileSize(entry.fileBytes)}) from Hugging Face. It stays in this browser, so later visits skip the download.`}
      </p>
      {share !== null && (
        <div className="progress" role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(share * 100)}>
          <span style={{ width: `${share * 100}%` }} />
        </div>
      )}
    </section>
  );
}

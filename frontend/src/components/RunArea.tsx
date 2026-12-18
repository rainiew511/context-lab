import { useRef, type ReactNode } from 'react';
import type { EngineErrorCode } from '../engine/messages';
import { MODELS } from '../engine/models';
import { canRunHere, waitsForClick } from '../state/store';
import { usePage } from '../state/usePage';
import { fileSize } from '../viz/format';

/** A failed load in plain words (DESIGN.md section 13); the technical text goes under Details. */
function plainLoadError(code: EngineErrorCode | 'unknown', label: string): string {
  switch (code) {
    case 'download-failed':
      return `Couldn’t download ${label}. Check your connection and try again.`;
    case 'out-of-memory':
      return `${label} ran out of memory in this browser. Close other tabs and try again, or use GPT-2 small.`;
    case 'self-test-failed':
      return `${label} gave wrong numbers in this browser’s self-check, so it can’t be used here.`;
    default:
      return `Couldn’t load ${label}.`;
  }
}

/**
 * Below the prompts: Run both once the model is ready; until then, what the model needs first: the visitor's click to
 * download it, its download, a retry after a failed load, or another model (DESIGN.md sections 10 and 13). The area
 * stays in place and takes keyboard focus when the button pressed in it goes away.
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
  const area = useRef<HTMLDivElement>(null);
  const entry = MODELS[model];
  /** Runs the action, then keeps keyboard focus here, since the pressed button goes away. */
  const thenFocus = (action: () => Promise<void>) => () => {
    void action();
    area.current?.focus();
  };

  let content: ReactNode = null;
  let waitingForClick = false;
  const failed = engine.loadError?.model === model && engine.loadingModel !== model ? engine.loadError : null;
  if (!runnable) {
    content = (
      <>
        <p className="note">{entry.label} needs WebGPU, which this browser doesn't offer. GPT-2 small runs on the CPU.</p>
        <button type="button" className="button" onClick={thenFocus(() => selectModel('gpt2'))}>
          Use GPT-2 small
        </button>
      </>
    );
  } else if (failed !== null) {
    content = (
      <>
        <div className="error" role="alert">
          {failed.code === 'device-lost' ? (
            failed.message
          ) : (
            <>
              <p>{plainLoadError(failed.code, entry.label)}</p>
              <details>
                <summary>Details</summary>
                <p className="error-details">{failed.message}</p>
              </details>
            </>
          )}
        </div>
        <button type="button" className="button" onClick={thenFocus(() => loadModel(model))}>
          Try again
        </button>
      </>
    );
  } else if (waiting) {
    waitingForClick = true;
    content = (
      <>
        <button type="button" className="button live" onClick={thenFocus(() => loadModel(model))}>
          Run it live in your browser ({fileSize(entry.fileBytes)}, once)
        </button>
        <p className="note">{entry.label} downloads from Hugging Face once and stays in this browser. What you type stays here too, unless you ask the help chat.</p>
      </>
    );
  } else if (engine.loadedModel !== model) {
    const status = engine.status;
    const downloading = status?.state === 'downloading' && status.model === model && status.totalBytes ? status : null;
    const share = downloading === null ? null : (downloading.receivedBytes ?? 0) / (downloading.totalBytes ?? 1);
    content = (
      <>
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
      </>
    );
  } else if (hasB) {
    content = (
      <button type="button" className="button strong" onClick={() => void runBoth()}>
        Run both
      </button>
    );
  }
  return (
    <div className="run-area" ref={area} tabIndex={-1} data-waiting={waitingForClick ? '' : undefined} data-empty={content === null ? '' : undefined}>
      {content}
    </div>
  );
}

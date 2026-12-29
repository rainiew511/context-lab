import { MODELS, VERSIONS } from '../engine/models';
import { canSwitchBits } from '../state/store';
import { usePage } from '../state/usePage';

/**
 * The bits switch in the model card, "32 · 8 · 4 bits" for GPT-2 and "16 · 8 · 4 bits" for Qwen: a click loads the
 * chosen model's version with its weights in that many bits and runs both prompts again (DESIGN.md sections 3 and 14).
 * It is dimmed while the page waits for the visitor's click to download the model.
 */
export function BitsSwitch() {
  const model = usePage((state) => state.model);
  const live = usePage(canSwitchBits);
  const selectVersion = usePage((state) => state.selectVersion);
  return (
    <div
      className="switch bits-switch"
      role="group"
      aria-label="Bits per weight"
      data-testid="bits-switch"
      data-disabled={live ? undefined : ''}
      title={live ? 'Fewer bits per weight: the same model with its weights rounded' : 'Run the model live to change its bits'}
    >
      {VERSIONS[MODELS[model].family].map((key) => (
        <button key={key} type="button" aria-pressed={key === model} disabled={!live} onClick={() => void selectVersion(key)}>
          {MODELS[key].bits}
        </button>
      ))}
      <span className="bits-unit">bits</span>
    </div>
  );
}

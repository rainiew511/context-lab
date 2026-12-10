import { MODELS } from '../engine/models';
import { shownSelection, type InspectorShow } from '../state/store';
import { usePage } from '../state/usePage';
import { withViewTransition } from '../viz/motion';
import { selectionLabel } from '../viz/format';

const SHOW_LABELS: ReadonlyArray<readonly [InspectorShow, string]> = [
  ['A', 'A'],
  ['B', 'B'],
  ['compare', 'A vs B'],
];

/** The model and the head both prompts show, "GPT-2 small · Layer 10, head 7 · one of 144", with arrows to the previous and next head (DESIGN.md section 3). */
function HeadStepper() {
  const model = usePage((state) => MODELS[state.model]);
  const shown = usePage(shownSelection);
  const selected = usePage((state) => state.inspector.selection);
  const selectHeads = usePage((state) => state.selectHeads);
  const { layers, heads } = model;
  const count = layers * heads;
  const step = (by: number) => {
    const index = (((selected.layer * heads + selected.head + by) % count) + count) % count;
    selectHeads({ layer: Math.floor(index / heads), head: index % heads });
  };
  return (
    <div className="head-stepper" role="group" aria-label="Head">
      <span className="bar-model">{model.label} ·</span>
      <span className="head-name" data-testid="bar-head">
        {selectionLabel(shown)} · one of {count}
      </span>
      <button type="button" className="step-button" aria-label="Previous head" onClick={() => step(-1)}>
        ‹
      </button>
      <button type="button" className="step-button" aria-label="Next head" onClick={() => step(1)}>
        ›
      </button>
    </div>
  );
}

/**
 * The bar that stays at the top: the A · B · A vs B switch once B exists, and, while the results are open, the head
 * (DESIGN.md section 3). Without either, there is no bar.
 */
export function InspectionBar({ showHead }: { readonly showHead: boolean }) {
  const show = usePage((state) => state.inspector.show);
  const hasB = usePage((state) => state.slots.B !== undefined);
  const showSlot = usePage((state) => state.showSlot);
  if (!hasB && !showHead) return null;
  return (
    <div className="inspection-bar" role="region" aria-label="Inspecting">
      {hasB && (
        <div className="switch" role="group" aria-label="Which prompt to inspect">
          {SHOW_LABELS.map(([key, label]) => (
            <button
              key={key}
              type="button"
              aria-pressed={show === key}
              data-which={key === 'compare' ? undefined : key.toLowerCase()}
              onClick={() => {
                if (key !== show) withViewTransition(() => showSlot(key));
              }}
            >
              {label}
            </button>
          ))}
        </div>
      )}
      {showHead && <HeadStepper />}
    </div>
  );
}

import { MODELS } from '../engine/models';
import { isShownRunOutdated, shownRun, shownSelection, type InspectorShow, type PageRun } from '../state/store';
import { usePage } from '../state/usePage';
import { withViewTransition } from '../viz/motion';
import { pairLabel, runLabel, selectionLabel } from '../viz/format';

const SHOW_LABELS: ReadonlyArray<readonly [InspectorShow, string]> = [
  ['A', 'A'],
  ['B', 'B'],
  ['compare', 'A vs B'],
];

/** A slot's run as the bar names it, "run 3 · current", or that it has none yet. */
function named(run: PageRun | null, outdated: boolean): string {
  return run === null ? 'not run yet' : runLabel(run, outdated);
}

/** The inspected prompt and its run, or both runs for A vs B: "Inspecting A vs B · runs 3 and 4 · current" (DESIGN.md section 3). */
function InspectingLabel() {
  const show = usePage((state) => state.inspector.show);
  const a = usePage((state) => shownRun(state, 'A'));
  const b = usePage((state) => shownRun(state, 'B'));
  const outdatedA = usePage((state) => isShownRunOutdated(state, 'A'));
  const outdatedB = usePage((state) => isShownRunOutdated(state, 'B'));
  let text: string;
  let outdated: boolean;
  if (show === 'compare') {
    outdated = outdatedA || outdatedB;
    const runs =
      a !== null && b !== null
        ? pairLabel(a, outdatedA, b, outdatedB)
        : a === null && b === null
          ? 'not run yet'
          : `A ${named(a, outdatedA)}, B ${named(b, outdatedB)}`;
    text = `Inspecting A vs B · ${runs}`;
  } else {
    outdated = show === 'A' ? outdatedA : outdatedB;
    text = `Inspecting ${show} · ${named(show === 'A' ? a : b, outdated)}`;
  }
  return (
    <p className="inspecting" data-testid="inspecting" data-outdated={outdated ? '' : undefined}>
      {text}
    </p>
  );
}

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
 * The bar that stays at the top: what is inspected, the A · B · A vs B switch once B exists, and, while the results are
 * open, the head (DESIGN.md section 3).
 */
export function InspectionBar({ showHead }: { readonly showHead: boolean }) {
  const show = usePage((state) => state.inspector.show);
  const hasB = usePage((state) => state.slots.B !== undefined);
  const showSlot = usePage((state) => state.showSlot);
  return (
    <div className="inspection-bar" role="region" aria-label="Inspecting">
      <InspectingLabel />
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

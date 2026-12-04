import type { InspectorShow, InspectorTab } from '../state/store';
import { usePage } from '../state/usePage';
import { withViewTransition } from '../viz/motion';

const SHOW_LABELS: ReadonlyArray<readonly [InspectorShow, string]> = [
  ['A', 'A'],
  ['B', 'B'],
  ['compare', 'A vs B'],
];

/** Which prompt the inspector shows, A, B or both compared, once B exists; and the Next token and Attention tabs. */
export function InspectorControls({ show }: { readonly show: InspectorShow }) {
  const tab = usePage((state) => state.inspector.tab);
  const showTab = usePage((state) => state.showTab);
  const hasB = usePage((state) => state.slots.B !== undefined);
  const showSlot = usePage((state) => state.showSlot);
  const open = (next: InspectorTab) => {
    if (next !== tab) withViewTransition(() => showTab(next));
  };
  return (
    <div className="inspector-controls">
      {hasB && (
        <div className="switch" role="group" aria-label="Which prompt to inspect">
          {SHOW_LABELS.map(([key, label]) => (
            <button key={key} type="button" aria-pressed={show === key} onClick={() => showSlot(key)}>
              {label}
            </button>
          ))}
        </div>
      )}
      <div className="switch" role="tablist" aria-label="What to inspect">
        <button type="button" role="tab" aria-selected={tab === 'next'} onClick={() => open('next')}>
          Next token
        </button>
        <button type="button" role="tab" aria-selected={tab === 'attention'} onClick={() => open('attention')}>
          Attention
        </button>
      </div>
    </div>
  );
}

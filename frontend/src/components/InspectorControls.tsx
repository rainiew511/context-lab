import type { InspectorTab } from '../state/store';
import { usePage } from '../state/usePage';
import { withViewTransition } from '../viz/motion';

const TABS: ReadonlyArray<readonly [InspectorTab, string]> = [
  ['tokens', 'Tokens'],
  ['next', 'Next word'],
  ['attention', 'Attention'],
];

/** The results tabs: Tokens, Next word and Attention. */
export function InspectorControls() {
  const tab = usePage((state) => state.inspector.tab);
  const showTab = usePage((state) => state.showTab);
  const open = (next: InspectorTab) => {
    if (next !== tab) withViewTransition(() => showTab(next));
  };
  return (
    <div className="inspector-controls">
      <div className="switch" role="tablist" aria-label="What to inspect">
        {TABS.map(([key, label]) => (
          <button key={key} type="button" role="tab" aria-selected={tab === key} onClick={() => open(key)}>
            {label}
          </button>
        ))}
      </div>
    </div>
  );
}

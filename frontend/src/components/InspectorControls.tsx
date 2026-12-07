import type { InspectorTab } from '../state/store';
import { usePage } from '../state/usePage';
import { withViewTransition } from '../viz/motion';

/** The Next token and Attention tabs. */
export function InspectorControls() {
  const tab = usePage((state) => state.inspector.tab);
  const showTab = usePage((state) => state.showTab);
  const open = (next: InspectorTab) => {
    if (next !== tab) withViewTransition(() => showTab(next));
  };
  return (
    <div className="inspector-controls">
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

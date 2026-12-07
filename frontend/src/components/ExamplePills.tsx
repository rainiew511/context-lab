import { EXAMPLES } from '../examples/examples';
import { heldExample } from '../state/store';
import { usePage } from '../state/usePage';

/**
 * One pill per example; the chosen one stays selected while both prompts hold it unedited (DESIGN.md sections 3 and 12).
 * Clicking the selected pill shows A vs B again instead of loading the example a second time.
 */
export function ExamplePills() {
  const held = usePage(heldExample);
  const loadExample = usePage((state) => state.loadExample);
  const showSlot = usePage((state) => state.showSlot);
  return (
    <div className="pills" role="group" aria-label="Examples">
      {EXAMPLES.map((example) => (
        <button
          key={example.id}
          type="button"
          className="pill"
          aria-pressed={held === example.id}
          title={example.summary}
          onClick={() => (held === example.id ? showSlot('compare') : void loadExample(example.id))}
        >
          {example.title}
        </button>
      ))}
    </div>
  );
}

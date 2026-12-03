import type { PageToken } from '../engine/client';
import { percent, showToken } from '../viz/format';

/** How many of the most-attended tokens the list shows. */
const SHOWN = 8;

/** The tokens the focus token attends to most, with their exact shares of its attention (DESIGN.md section 9). */
export function AttentionFocus({ row, tokens }: { readonly row: Float32Array; readonly tokens: readonly PageToken[] }) {
  const top = Array.from(row, (weight, position) => ({ weight, position }))
    .sort((first, second) => second.weight - first.weight || first.position - second.position)
    .slice(0, SHOWN);
  return (
    <ol className="bars" aria-label="Tokens the focus token attends to most" data-testid="focus-row">
      {top.map(({ weight, position }) => (
        <li key={position} className="bar-row">
          <span className="bar-token">
            {showToken(tokens[position]?.piece ?? '')} <em className="position">#{position}</em>
          </span>
          <span className="bar-track" aria-hidden="true">
            <span className="bar-fill" style={{ width: `${Math.max(weight * 100, 0.3)}%` }} />
          </span>
          <span className="bar-value">{percent(weight)}</span>
        </li>
      ))}
    </ol>
  );
}

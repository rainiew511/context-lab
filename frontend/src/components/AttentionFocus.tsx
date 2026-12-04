import { useMemo, useRef } from 'react';
import type { PageToken } from '../engine/client';
import { useFlipList } from '../viz/motion';
import { CountingPercent, TokenChip } from './TokenChip';

/** How many of the most-attended tokens the list shows. */
const SHOWN = 8;

/** The tokens the focus token attends to most, with their exact shares of its attention (DESIGN.md section 9). */
export function AttentionFocus({ row, tokens }: { readonly row: Float32Array; readonly tokens: readonly PageToken[] }) {
  const list = useRef<HTMLOListElement>(null);
  const top = useMemo(
    () =>
      Array.from(row, (weight, position) => ({ weight, position }))
        .sort((first, second) => second.weight - first.weight || first.position - second.position)
        .slice(0, SHOWN),
    [row],
  );
  useFlipList(list, top);
  return (
    <ol className="bars" aria-label="Tokens the focus token attends to most" data-testid="focus-row" ref={list}>
      {top.map(({ weight, position }) => (
        <li key={position} data-flip-key={position} className="bar-row">
          <span className="bar-token">
            <TokenChip piece={tokens[position]?.piece ?? ''} tokenId={tokens[position]?.id} position={position} />
          </span>
          <span className="bar-track" aria-hidden="true">
            <span className="bar-fill" style={{ width: `${Math.max(weight * 100, 0.3)}%` }} />
          </span>
          <span className="bar-value">
            <CountingPercent value={weight} />
          </span>
        </li>
      ))}
    </ol>
  );
}

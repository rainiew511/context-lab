import type { HTMLAttributes, ReactNode } from 'react';
import { usePage } from '../state/usePage';
import { mergeHandlers } from './handlers';
import { useCountingNumber } from '../viz/motion';
import { percent } from '../viz/format';

const MARKS: Readonly<Record<string, string>> = { ' ': '·', '\n': '⏎', '\t': '⇥', '\r': '␍' };

/** A token's text with each space, newline, tab and carriage return drawn as a faint mark; bytes shown in hex, like ⟨E6 97⟩, stay whole. */
export function TokenText({ piece }: { readonly piece: string }) {
  const parts: ReactNode[] = [];
  let last = 0;
  for (const match of piece.matchAll(/⟨[0-9A-F ]+⟩|[ \n\t\r]/g)) {
    const mark = MARKS[match[0]];
    if (mark === undefined) continue;
    if (match.index > last) parts.push(piece.slice(last, match.index));
    parts.push(
      <span key={match.index} className="whitespace-mark">
        {mark}
      </span>,
    );
    last = match.index + match[0].length;
  }
  if (last < piece.length) parts.push(piece.slice(last));
  return <>{parts}</>;
}

/** Whether the token is the one being pointed at anywhere on the page, and the handlers that point at it. */
export function usePointedToken(tokenId: number | null): {
  readonly pointed: boolean;
  readonly handlers: Pick<HTMLAttributes<HTMLElement>, 'onPointerEnter' | 'onPointerLeave'>;
} {
  const pointed = usePage((state) => tokenId !== null && state.pointedTokenId === tokenId);
  const pointToken = usePage((state) => state.pointToken);
  if (tokenId === null) return { pointed: false, handlers: {} };
  return { pointed, handlers: { onPointerEnter: () => pointToken(tokenId), onPointerLeave: () => pointToken(null) } };
}

interface TokenChipProps extends Omit<HTMLAttributes<HTMLElement>, 'children'> {
  readonly piece: string;
  /** The token's ID: pointing at the chip lights up the same token everywhere on the page. */
  readonly tokenId?: number;
  /** The token's position in its prompt, shown after its text. */
  readonly position?: number;
  readonly as?: 'span' | 'li';
}

/** A token as a chip, the same in the prompt's tokens, the charts and the sentences that explain them. */
export function TokenChip({ piece, tokenId, position, as: Element = 'span', className, ...attributes }: TokenChipProps) {
  const { pointed, handlers } = usePointedToken(tokenId ?? null);
  return (
    <Element
      className={className === undefined ? 'chip' : `chip ${className}`}
      data-pointed={pointed ? '' : undefined}
      {...attributes}
      {...mergeHandlers<HTMLAttributes<HTMLElement>>(handlers, attributes)}
    >
      <TokenText piece={piece} />
      {position !== undefined && (
        <>
          {' '}
          <span className="chip-position">#{position}</span>
        </>
      )}
    </Element>
  );
}

/** A probability or share as a percentage that counts to each new value. */
export function CountingPercent({ value }: { readonly value: number }) {
  return <>{percent(useCountingNumber(value))}</>;
}

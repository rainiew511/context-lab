import { useLayoutEffect, useMemo, useRef, useState, type CSSProperties, type HTMLAttributes, type KeyboardEvent } from 'react';
import type { AttentionRowResult } from '../engine/messages';
import type { PageRun } from '../state/store';
import { usePage } from '../state/usePage';
import { attentionColor, cssRgb, inkOn, type Tint } from '../viz/attentionColors';
import { cardColor } from '../viz/colors';
import { percent } from '../viz/format';
import { useColorScheme, useElementWidth } from '../viz/hooks';
import { useLasting } from './Fetched';
import { mergeHandlers } from './handlers';
import { useHoverCard } from './HoverCard';

/** Lines for less attention than this are not drawn. */
const SMALLEST_DRAWN = 0.005;
/** How many of the most-attended tokens show their percentage. */
const LABELED = 5;
/** Space above the first line for the lines to arch into, in CSS pixels. */
export const HEADROOM = 76;
/** Tokens whose tops differ by less than this, in CSS pixels, are on the same line. */
const SAME_LINE = 4;

/** Where a token sits in the reading view: its center and the top and bottom of its first line. */
export interface Anchor {
  readonly x: number;
  readonly top: number;
  readonly bottom: number;
}

/**
 * A curve from the focus token's top: to a token on the same line, arching above both and higher for tokens further
 * apart; to a token on an earlier line, rising to that token's bottom, so it doesn't cross that line's text; to the
 * focus itself, a small loop. All are one move and one cubic curve, so a curve can glide into another.
 */
export function arcPath(from: Anchor, to: Anchor, toSelf: boolean): string {
  const round = (value: number) => Math.round(value * 10) / 10;
  if (toSelf) {
    return `M ${round(from.x - 5)} ${round(from.top)} C ${round(from.x - 16)} ${round(from.top - 24)} ${round(from.x + 16)} ${round(from.top - 24)} ${round(from.x + 5)} ${round(from.top)}`;
  }
  if (from.top - to.top > SAME_LINE) {
    const middle = (from.top + to.bottom) / 2;
    return `M ${round(from.x)} ${round(from.top)} C ${round(from.x)} ${round(middle)} ${round(to.x)} ${round(middle)} ${round(to.x)} ${round(to.bottom)}`;
  }
  const higher = Math.min(from.top, to.top);
  const lift = Math.max(0, Math.min(16 + Math.abs(to.x - from.x) * 0.22, HEADROOM - 6, higher - 4));
  const crest = higher - lift;
  return `M ${round(from.x)} ${round(from.top)} C ${round(from.x)} ${round(crest)} ${round(to.x)} ${round(crest)} ${round(to.x)} ${round(to.top)}`;
}

/** A line's width and opacity for a share of attention: thicker and stronger for more; nothing for very little. */
export function arcStroke(share: number): { readonly width: number; readonly opacity: number } {
  if (!(share >= SMALLEST_DRAWN)) return { width: 0, opacity: 0 };
  return { width: 0.75 + 9 * share, opacity: Math.min(1, 0.18 + 1.1 * Math.sqrt(share)) };
}

/** Approximate width of one character of the percentage labels, in CSS pixels. */
const LABEL_CHARACTER_WIDTH = 6.6;

/**
 * Whole-number percentages under the most-attended tokens, largest first, skipping a label that would overlap a
 * larger one on the same line. The exact values are in the list beside the text.
 */
export function shareLabels(row: ArrayLike<number>, anchors: readonly Anchor[]): Array<{ readonly position: number; readonly text: string; readonly x: number; readonly top: number }> {
  const order = Array.from({ length: row.length }, (_, position) => ({ share: row[position] as number, position }))
    .filter(({ share }) => share >= 0.01)
    .sort((first, second) => second.share - first.share || first.position - second.position);
  const placed: Array<{ readonly position: number; readonly text: string; readonly x: number; readonly top: number }> = [];
  for (const { share, position } of order) {
    const anchor = anchors[position];
    if (placed.length === LABELED || anchor === undefined) continue;
    const label = { position, text: `${Math.round(share * 100)}%`, x: anchor.x, top: anchor.top };
    const overlaps = placed.some(
      (other) => other.top === label.top && Math.abs(other.x - label.x) < ((other.text.length + label.text.length) * LABEL_CHARACTER_WIDTH) / 2 + 4,
    );
    if (!overlaps) placed.push(label);
  }
  return placed;
}

/** How a token reads in running text: real spaces, newlines and tabs as small marks, then the newlines that end it as real line breaks. */
export function readingParts(piece: string): { readonly label: string; readonly lineBreaks: string } {
  const trailing = /[\r\n]*$/.exec(piece)?.[0] ?? '';
  const body = piece.slice(0, piece.length - trailing.length);
  const mark = (text: string) => text.replace(/\n/g, '⏎').replace(/\r/g, '␍').replace(/\t/g, '⇥');
  return { label: mark(body) + mark(trailing), lineBreaks: trailing.replace(/\r/g, '') };
}

interface ReadingViewProps {
  readonly run: PageRun;
  /** One token's attention to each token, drawn from that token; null until one is fetched. */
  readonly row: AttentionRowResult | null;
  /** True while the row is an earlier one, kept until the focus token's or head's row arrives. */
  readonly stale: boolean;
  /** The focus token, outlined; the lines come from the row's own token. */
  readonly focus: number;
  /** Whose colors: prompt A's navy or prompt B's ochre. */
  readonly tint: Tint;
  readonly onPreview: (position: number | null) => void;
  readonly onFocus: (position: number) => void;
}

/**
 * The prompt as running text with curved lines from the focus token to the tokens it attends to, thicker for more
 * attention (DESIGN.md section 9). Pointing at a token previews it as the focus; clicking keeps it.
 */
export function ReadingView({ run, row: read, stale, focus, tint, onPreview, onFocus }: ReadingViewProps) {
  const scheme = useColorScheme();
  const pointedTokenId = usePage((state) => state.pointedTokenId);
  const pointToken = usePage((state) => state.pointToken);
  const card = useHoverCard();
  const container = useRef<HTMLDivElement>(null);
  const tokenElements = useRef<Array<HTMLSpanElement | null>>([]);
  const width = useElementWidth(container);
  const [anchors, setAnchors] = useState<readonly Anchor[]>([]);
  const [height, setHeight] = useState(0);
  const tokens = run.result.tokens;
  const lineageOf = useMemo(
    () => new Map(run.segments.filter((segment) => segment.kind === 'card').map((segment) => [`card:${segment.cardId ?? ''}`, segment.lineageId ?? ''])),
    [run],
  );

  useLayoutEffect(() => {
    const element = container.current;
    if (element === null) return;
    const measure = () => {
      const origin = element.getBoundingClientRect();
      setAnchors(
        tokens.map((_, index) => {
          const token = tokenElements.current[index];
          const box = token?.getClientRects()[0] ?? token?.getBoundingClientRect();
          return box === undefined ? { x: 0, top: 0, bottom: 0 } : { x: box.left + box.width / 2 - origin.left, top: box.top - origin.top, bottom: box.bottom - origin.top };
        }),
      );
      setHeight(element.scrollHeight);
    };
    measure();
    void document.fonts.ready.then(measure);
  }, [tokens, width]);

  const row = read?.row ?? null;
  const from = read?.position ?? focus;
  const dimmed = useLasting(stale);
  const labels = useMemo(() => (row === null ? [] : shareLabels(row, anchors)), [row, anchors]);

  const source = anchors[from];
  const move = (event: KeyboardEvent<HTMLDivElement>) => {
    const position = Number((event.target as HTMLElement).dataset.position);
    if (Number.isNaN(position)) return;
    const step = event.key === 'ArrowLeft' ? -1 : event.key === 'ArrowRight' ? 1 : 0;
    if (step !== 0) {
      event.preventDefault();
      tokenElements.current[Math.min(Math.max(position + step, 0), tokens.length - 1)]?.focus();
    } else if (event.key === 'Enter' || event.key === ' ') {
      event.preventDefault();
      onFocus(position);
    } else if (event.key === 'Escape') {
      onPreview(null);
    }
  };

  return (
    <div
      className="reading"
      data-tint={tint}
      data-stale={dimmed ? '' : undefined}
      aria-busy={stale}
      ref={container}
      style={{ paddingTop: HEADROOM }}
      onPointerLeave={() => {
        onPreview(null);
        pointToken(null);
      }}
    >
      <svg className="reading-lines" width={width} height={height} aria-hidden="true">
        {source !== undefined &&
          tokens.map((token, index) => {
            const target = anchors[index];
            if (target === undefined) return null;
            const path = arcPath(source, target, index === from);
            const stroke = arcStroke(row?.[index] ?? 0);
            return (
              <path
                key={token.index}
                d={path}
                style={{ d: `path('${path}')`, strokeWidth: stroke.width, opacity: stroke.opacity } as CSSProperties}
              />
            );
          })}
        {source !== undefined && <circle className="reading-source" r={4} cx={source.x} cy={source.top} style={{ cx: source.x, cy: source.top } as CSSProperties} />}
      </svg>
      <div
        className="reading-text"
        role="group"
        aria-label="The prompt's tokens; point at one or move with the arrow keys to see where it looks"
        onKeyDown={move}
        onBlur={(event) => {
          if (!event.currentTarget.contains(event.relatedTarget)) onPreview(null);
        }}
      >
        {tokens.map((token) => {
          const share = row?.[token.index];
          const fill = share === undefined ? null : attentionColor(share, scheme, tint);
          const lineage = lineageOf.get(token.bucket);
          const style = {
            ...(lineage === undefined ? {} : { '--chip-color': cardColor(lineage) }),
            ...(fill === null ? {} : { '--attention-fill': cssRgb(fill), '--attention-ink': inkOn(fill) }),
          } as CSSProperties;
          const { label, lineBreaks } = readingParts(token.piece);
          const startToken = token.special && token.start === null;
          return (
            <span key={token.index}>
              <span
                ref={(element) => {
                  tokenElements.current[token.index] = element;
                }}
                className="reading-token"
                data-position={token.index}
                data-bucket={token.bucket.startsWith('card:') ? 'card' : token.bucket}
                data-start-token={startToken ? '' : undefined}
                data-focus={token.index === focus ? '' : undefined}
                data-pointed={token.id === pointedTokenId ? '' : undefined}
                style={style}
                role="button"
                tabIndex={token.index === focus ? 0 : -1}
                aria-label={`${label}, token ${token.index}${share === undefined ? '' : `, ${percent(share)} of token ${from}’s attention`}`}
                onClick={() => onFocus(token.index)}
                {...mergeHandlers<HTMLAttributes<HTMLElement>>(
                  {
                    onPointerEnter: () => {
                      onPreview(token.index);
                      pointToken(token.id);
                    },
                    onFocus: () => onPreview(token.index),
                  },
                  card({ kind: 'token', slot: run.slot, position: token.index, withAttention: true }),
                )}
              >
                {label}
              </span>
              {lineBreaks}
            </span>
          );
        })}
      </div>
      {labels.map((label) => (
        <span key={label.position} className="reading-share" style={{ left: label.x, top: (anchors[label.position]?.bottom ?? 0) + 2 }} aria-hidden="true">
          {label.text}
        </span>
      ))}
    </div>
  );
}

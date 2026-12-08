import { useMemo, useState } from 'react';
import { chanceBars, takeaway, type CandidateRow } from '../state/compare';
import { usePage } from '../state/usePage';
import { percent, plainWord } from '../viz/format';
import { useWidthOf } from '../viz/hooks';
import { useTweened } from '../viz/motion';
import { useComparison } from './comparison';
import { Shown, useLasting } from './Fetched';
import { moveFocusAlong } from './handlers';
import { TokenText } from './TokenChip';

/** A slice's key: a candidate's token ID, or every other token's. */
type SliceKey = number | 'other';
type Which = 'a' | 'b';

/** About how wide one character of a slice's label is, and the room around it, in CSS pixels, to tell whether a label fits. */
const CHARACTER_WIDTH = 7.2;
const LABEL_ROOM = 14;
/** The width of the "A" and "B" column left of the bars, in CSS pixels; the stylesheet's --chance-key is the same. */
const KEY_WIDTH = 28;

/** A slice as drawn: where it starts and ends in A's bar and in B's, from 0 to 1, as they slide. */
interface ShownSlice {
  readonly key: SliceKey;
  readonly row: CandidateRow | null;
  readonly a: readonly [number, number];
  readonly b: readonly [number, number];
}

/** The ribbon from a slice of A's bar down to the same token's slice of B's, in a box 1000 wide and 100 high. */
function ribbonPath(slice: ShownSlice): string {
  const [a0, a1] = slice.a.map((value) => value * 1000) as [number, number];
  const [b0, b1] = slice.b.map((value) => value * 1000) as [number, number];
  return `M${a0},0 C${a0},50 ${b0},50 ${b0},100 L${b1},100 C${b1},50 ${a1},50 ${a1},0 Z`;
}

/** What a slice says about its token in one prompt: "London 8.1% · #1", or every other token's share. */
function describe(slice: ShownSlice, which: Which): { readonly word: string; readonly value: string; readonly full: string } {
  const item = slice.row?.[which] ?? null;
  const start = slice[which][0];
  const end = slice[which][1];
  if (slice.row === null) return { word: 'every other token', value: percent(end - start), full: `every other token ${percent(end - start)}` };
  const word = plainWord(slice.row.piece);
  const value = item === null ? '…' : percent(item.p);
  return { word, value, full: item === null ? word : `${word} ${value} · #${item.rank}` };
}

interface BarProps {
  readonly which: Which;
  readonly slices: readonly ShownSlice[];
  /** The bar's width in CSS pixels, to tell which labels fit. */
  readonly width: number;
  readonly active: SliceKey | null;
  readonly onPoint: (key: SliceKey | null) => void;
  readonly onFollow: (key: SliceKey) => void;
}

/** One prompt's 100% bar: a slice per candidate, in the shared order, then every other token. Arrow keys move between slices. */
function Bar({ which, slices, width, active, onPoint, onFollow }: BarProps) {
  const name = which.toUpperCase();
  return (
    <div className="chance-bar" data-which={which} role="group" aria-label={`Prompt ${name}: where the chance of the next token went`} onKeyDown={(event) => moveFocusAlong(event, 'button')}>
      {slices.map((slice, index) => {
        const [start, end] = slice[which];
        const { word, full } = describe(slice, which);
        const label = slice.row === null ? full : `${word} ${describe(slice, which).value}`;
        const room = (end - start) * width - LABEL_ROOM;
        const shown = room >= label.length * CHARACTER_WIDTH ? label : room >= word.length * CHARACTER_WIDTH ? word : null;
        return (
          <button
            key={slice.key}
            type="button"
            className="chance-slice"
            data-other={slice.row === null ? '' : undefined}
            data-active={active === slice.key ? '' : undefined}
            data-key={slice.key}
            style={{ left: `${start * 100}%`, width: `${(end - start) * 100}%` }}
            tabIndex={index === 0 ? 0 : -1}
            aria-label={`${full}, in prompt ${name}`}
            onPointerEnter={() => onPoint(slice.key)}
            onPointerLeave={() => onPoint(null)}
            onFocus={() => onPoint(slice.key)}
            onBlur={() => onPoint(null)}
            onClick={() => onFollow(slice.key)}
          >
            {shown !== null && <span className="slice-label">{shown}</span>}
          </button>
        );
      })}
    </div>
  );
}

/** The label that names one slice above A's bar or below B's, at the slice's middle, kept inside the chart's edges. */
function Callout({ slice, which }: { readonly slice: ShownSlice | null; readonly which: Which }) {
  if (slice === null) return <div className="callout-row" data-which={which} />;
  const [start, end] = slice[which];
  const middle = (start + end) / 2;
  const align = middle < 0.12 ? 'start' : middle > 0.88 ? 'end' : 'middle';
  return (
    <div className="callout-row" data-which={which}>
      <span className="callout-tick" style={{ left: `${middle * 100}%` }} />
      <span className="callout" data-align={align} style={{ left: `${(align === 'start' ? start : align === 'end' ? end : middle) * 100}%` }} data-testid={`callout-${which}`}>
        {describe(slice, which).full}
      </span>
    </div>
  );
}

/**
 * Where the chances went (DESIGN.md section 3): two bars that each hold 100% of the model's chance for the next token,
 * A above B, with a slice per candidate in one shared order and every other token at the end. A gray ribbon joins each
 * token's two slices. Callouts name one token in both bars: the one under the pointer or keyboard focus, else the one
 * the reader follows, else the result sentence's. Values slide to new runs.
 */
export function ChanceBars() {
  const comparison = useComparison();
  const show = usePage((state) => state.inspector.show);
  const pointedTokenId = usePage((state) => state.pointedTokenId);
  const followedTokenId = usePage((state) => state.followedTokenId);
  const pointToken = usePage((state) => state.pointToken);
  const followToken = usePage((state) => state.followToken);
  const [pointingOther, setPointingOther] = useState(false);
  const [chart, setChart] = useState<HTMLDivElement | null>(null);
  const width = useWidthOf(chart);
  const waiting = useLasting(comparison?.stale ?? false);
  const rows = comparison?.rows ?? null;

  const bars = useMemo(() => (rows === null ? null : chanceBars(rows)), [rows]);
  const targets = useMemo(() => {
    const entries = new Map<SliceKey, readonly number[]>();
    if (bars === null) return entries;
    for (const slice of bars.slices) entries.set(slice.row.id, [...slice.a, ...slice.b]);
    entries.set('other', [...bars.other.a, ...bars.other.b]);
    return entries;
  }, [bars]);
  const tweened = useTweened(targets, (target) => [target[0] ?? 0, target[0] ?? 0, target[2] ?? 0, target[2] ?? 0]);
  const updating = (comparison?.fromBefore ?? false) || waiting;
  const title = (
    <div className="section-title">
      <h2 id="chances-heading">Where the chances went</h2>
      <p className="note">Each bar is all of the model’s chance for the next token, 100%, shared among its likeliest tokens. A gray band joins each token in A and in B.</p>
      {updating && <p className="note">Updating…</p>}
    </div>
  );
  if (comparison !== null && comparison.failed !== null) {
    return (
      <section className="chances" aria-labelledby="chances-heading" data-testid="chances">
        {title}
        <Shown entry={comparison.failed} result={null} what="chances to compare A and B">
          {() => null}
        </Shown>
      </section>
    );
  }
  if (comparison === null || rows === null || bars === null) return null;

  const rowById = new Map(rows.map((row) => [row.id, row] as const));
  const slices: ShownSlice[] = [...targets.keys()].map((key) => {
    const values = tweened.get(key) ?? targets.get(key) ?? [0, 0, 0, 0];
    return { key, row: key === 'other' ? null : (rowById.get(key) ?? null), a: [values[0] ?? 0, values[1] ?? 0], b: [values[2] ?? 0, values[3] ?? 0] };
  });
  const summary = takeaway(rows);
  const sentenceToken = summary === null ? null : summary.kind === 'changed' ? summary.to.id : (summary.riser ?? summary.top).id;
  const active: SliceKey | null = pointingOther
    ? 'other'
    : pointedTokenId !== null && rowById.has(pointedTokenId)
      ? pointedTokenId
      : followedTokenId !== null && rowById.has(followedTokenId)
        ? followedTokenId
        : sentenceToken;
  const activeSlice = slices.find((slice) => slice.key === active) ?? null;
  const point = (key: SliceKey | null) => {
    setPointingOther(key === 'other');
    pointToken(typeof key === 'number' ? key : null);
  };
  const follow = (key: SliceKey) => {
    if (typeof key === 'number') followToken(followedTokenId === key ? null : key);
  };
  const faded = (which: Which) => (show === 'A' && which === 'b') || (show === 'B' && which === 'a');
  const outdated = { a: comparison.outdatedA, b: comparison.outdatedB };

  return (
    <section
      className="chances"
      aria-labelledby="chances-heading"
      aria-busy={comparison.stale}
      data-stale={updating ? '' : undefined}
      data-mismatch={comparison.mismatch !== null ? '' : undefined}
      data-testid="chances"
    >
      {title}
      {comparison.mismatch !== null && <p className="flag">{comparison.mismatch}</p>}
      <div className="chance-chart" ref={setChart}>
        {(['a', 'b'] as const).map((which) => (
          <div key={which} className="chance-lane" data-which={which} data-faded={faded(which) ? '' : undefined} data-outdated={outdated[which] ? '' : undefined}>
            {which === 'a' && <Callout slice={activeSlice} which="a" />}
            <div className="chance-row">
              <span className="chance-key" data-which={which}>
                {which.toUpperCase()}
              </span>
              <Bar which={which} slices={slices} width={width - KEY_WIDTH} active={active} onPoint={point} onFollow={follow} />
            </div>
            {which === 'b' && <Callout slice={activeSlice} which="b" />}
            {which === 'a' && (
              <svg className="chance-ribbons" viewBox="0 0 1000 100" preserveAspectRatio="none" aria-hidden="true">
                {slices.map((slice) => (
                  <path
                    key={slice.key}
                    d={ribbonPath(slice)}
                    data-other={slice.row === null ? '' : undefined}
                    data-active={active === slice.key ? '' : undefined}
                    onPointerEnter={() => point(slice.key)}
                    onPointerLeave={() => point(null)}
                    onClick={() => follow(slice.key)}
                  />
                ))}
              </svg>
            )}
          </div>
        ))}
      </div>
      <div className="follow-chips" role="group" aria-label="Follow a token" onKeyDown={(event) => moveFocusAlong(event, 'button')}>
        <span className="label">Follow</span>
        {rows.map((row, index) => (
          <button
            key={row.id}
            type="button"
            tabIndex={index === Math.max(rows.findIndex((each) => each.id === followedTokenId), 0) ? 0 : -1}
            className="chip follow-chip"
            aria-pressed={followedTokenId === row.id}
            data-pointed={pointedTokenId === row.id ? '' : undefined}
            onPointerEnter={() => point(row.id)}
            onPointerLeave={() => point(null)}
            onFocus={() => point(row.id)}
            onBlur={() => point(null)}
            onClick={() => follow(row.id)}
          >
            <TokenText piece={row.piece} />
          </button>
        ))}
      </div>
    </section>
  );
}

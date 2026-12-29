import { useEffect, useLayoutEffect, useMemo, useRef, useState, type HTMLAttributes, type ReactNode } from 'react';
import { MODELS } from '../engine/models';
import { isEverythingOn } from '../engine/switches';
import { featuredCandidate, type CandidateRow } from '../state/compare';
import { isShownRunOutdated, shownRun, type SlotKey } from '../state/store';
import { usePage } from '../state/usePage';
import { percent, plainWord, switchedOffLabel } from '../viz/format';
import { prefersReducedMotion } from '../viz/motion';
import { BitsSwitch } from './BitsSwitch';
import { useComparison } from './comparison';
import { mergeHandlers, moveFocusAlong } from './handlers';
import { useHoverCard } from './HoverCard';
import { AddPromptB, PromptPanel } from './PromptPanel';
import { TurnAllOn, useEverythingOnChances } from './Switches';
import { CountingPercent, usePointedToken } from './TokenChip';

/** How many of each prompt's likeliest next tokens the flow lists. */
const LISTED = 5;
/** The ID of the button that opens the results, so focus can go back to it when they close. */
const LOOK_INSIDE_ID = 'look-inside';
/** The ID of the results section that the button opens. */
const INSIDE_ID = 'inside-the-model';

/** The candidate both lists show and the dotted line joins: the one the reader follows, else the result sentence's. */
function useFeatured(): CandidateRow | null {
  const comparison = useComparison();
  const followed = usePage((state) => state.followedTokenId);
  return useMemo(() => (comparison?.rows === null || comparison === null ? null : featuredCandidate(comparison.rows, followed)), [comparison, followed]);
}

interface NextRowProps {
  readonly slotKey: SlotKey;
  readonly id: number;
  readonly piece: string;
  readonly p: number;
  readonly rank: number;
  readonly featured: boolean;
  readonly tabStop: boolean;
  /** Its probability with every switch on, while parts are switched off. */
  readonly before: number | undefined;
}

/**
 * One next token: its word, a bar for its probability, the probability, and its rank when it ranks below the list;
 * while parts are switched off, also its probability with every switch on, as an outlined bar and a number before an
 * arrow. Clicking follows it.
 */
function NextRow({ slotKey, id, piece, p, rank, featured, tabStop, before }: NextRowProps) {
  const { pointed, handlers } = usePointedToken(id);
  const followed = usePage((state) => state.followedTokenId === id);
  const followToken = usePage((state) => state.followToken);
  const card = useHoverCard();
  const word = plainWord(piece);
  return (
    <li data-flow-row={`${slotKey}-${id}`}>
      <button
        type="button"
        className="flow-row"
        data-top={rank === 1 ? '' : undefined}
        data-featured={featured ? '' : undefined}
        data-pointed={pointed ? '' : undefined}
        aria-pressed={followed}
        aria-label={`${word}, ${percent(p)}${before === undefined ? '' : `, ${percent(before)} with everything on`}, rank ${rank} in prompt ${slotKey}`}
        tabIndex={tabStop ? 0 : -1}
        onClick={() => followToken(id)}
        {...mergeHandlers<HTMLAttributes<HTMLElement>>(handlers, card({ kind: 'candidate', tokenId: id, slot: slotKey, hint: 'Click to follow it in both lists and the chance bars' }))}
      >
        <span className="flow-word">{word}</span>
        <span className="flow-bar" aria-hidden="true">
          {before !== undefined && <span className="flow-bar-before" style={{ width: `${Math.max(before * 100, 1.5)}%` }} />}
          <span style={{ width: `${Math.max(p * 100, 1.5)}%` }} />
        </span>
        <span className="flow-value">
          {before !== undefined && <span className="flow-before">{percent(before)} → </span>}
          <CountingPercent value={p} />
          {rank > LISTED && <span className="flow-rank"> · #{rank}</span>}
        </span>
      </button>
    </li>
  );
}

/**
 * A prompt's likeliest next tokens after its shown run, then the featured token when it ranks lower; faded while the
 * other prompt is chosen (DESIGN.md section 3).
 */
function NextList({ slotKey, featured }: { readonly slotKey: SlotKey; readonly featured: CandidateRow | null }) {
  const run = usePage((state) => shownRun(state, slotKey));
  const outdated = usePage((state) => isShownRunOutdated(state, slotKey));
  const followed = usePage((state) => state.followedTokenId);
  const faded = usePage((state) => state.slots.B !== undefined && state.inspector.show !== 'compare' && state.inspector.show !== slotKey);
  const before = useEverythingOnChances(slotKey);
  if (run === null) return null;
  const top = run.result.next.top.slice(0, LISTED);
  const listed = featured !== null && top.some((token) => token.id === featured.id);
  const below = featured === null || listed ? null : slotKey === 'A' ? featured.a : featured.b;
  const ids = [...top.map((token) => token.id), ...(below === null || featured === null ? [] : [featured.id])];
  const tabStop = ids.includes(followed ?? Number.NaN) ? followed : ids[0];
  const headingId = `next-word-${slotKey}`;
  return (
    <div
      className="flow-next"
      data-slot={slotKey}
      data-tint={slotKey === 'A' ? 'a' : 'b'}
      data-faded={faded ? '' : undefined}
      data-outdated={outdated ? '' : undefined}
      data-switched={before !== null ? '' : undefined}
    >
      <p className="label" id={headingId}>
        {slotKey}’s next word
      </p>
      <ol aria-labelledby={headingId} data-testid={`flow-next-${slotKey}`} onKeyDown={(event) => moveFocusAlong(event, 'button', 'down')}>
        {top.map((token, index) => (
          <NextRow
            key={token.id}
            slotKey={slotKey}
            id={token.id}
            piece={token.piece}
            p={token.p}
            rank={index + 1}
            featured={token.id === featured?.id}
            tabStop={token.id === tabStop}
            before={before?.get(token.id)}
          />
        ))}
        {below !== null && featured !== null && (
          <>
            <li className="flow-gap" aria-hidden="true">
              ⋮
            </li>
            <NextRow slotKey={slotKey} id={featured.id} piece={featured.piece} p={below.p} rank={below.rank} featured tabStop={featured.id === tabStop} before={before?.get(featured.id)} />
          </>
        )}
      </ol>
    </div>
  );
}

/**
 * The model between the prompts and their next tokens: its name, layers and heads, its bits switch, what's switched off
 * with a button that switches everything back on, and the button that opens or hides the results.
 */
function ModelBlock({ inside, onInside }: { readonly inside: boolean; readonly onInside: (open: boolean) => void }) {
  const chosen = usePage((state) => state.model);
  const shownModel = usePage((state) => shownRun(state, 'A')?.identity.model ?? null);
  const showTab = usePage((state) => state.showTab);
  const switchedOff = usePage((state) => state.switchedOff);
  const model = MODELS[shownModel ?? chosen];
  const off = !isEverythingOn(switchedOff);
  return (
    <div className="flow-model">
      <div className="model-stack" data-flow="model" data-switched={off ? '' : undefined}>
        <span />
        <span />
        <span />
        <div className="model-text">
          <strong>{MODELS[model.family].label}</strong>
          <span>{model.layers} layers</span>
          <span>{model.layers * model.heads} attention heads</span>
          {model.family === MODELS[chosen].family && <BitsSwitch />}
          {off && <span className="model-off">{switchedOffLabel(switchedOff)}</span>}
        </div>
      </div>
      <TurnAllOn />
      <button
        type="button"
        id={LOOK_INSIDE_ID}
        className="link-button look-inside"
        aria-expanded={inside}
        aria-controls={inside ? INSIDE_ID : undefined}
        onClick={() => {
          if (!inside) showTab('attention');
          onInside(!inside);
        }}
      >
        {inside ? 'Hide attention' : 'Look inside: attention'}
      </button>
    </div>
  );
}

interface Band {
  readonly which: 'a' | 'b';
  readonly stage: 1 | 2;
  readonly path: string;
}

/** A band from a vertical span on the left to one on the right, curving between them. */
function bandPath(x1: number, top1: number, bottom1: number, x2: number, top2: number, bottom2: number): string {
  const middle = (x1 + x2) / 2;
  return `M ${x1} ${top1} C ${middle} ${top1} ${middle} ${top2} ${x2} ${top2} L ${x2} ${bottom2} C ${middle} ${bottom2} ${middle} ${bottom1} ${x1} ${bottom1} Z`;
}

/**
 * The ribbons: from each prompt's answer box into the model, from the model to the prompt's list, and a dotted line
 * joining the featured token in A's and B's lists. They are measured from the page and flow in again after each run,
 * and a prompt's ribbons fade while the other prompt is chosen.
 */
function FlowRibbons({ featured }: { readonly featured: CandidateRow | null }) {
  const svg = useRef<SVGSVGElement>(null);
  const runA = usePage((state) => shownRun(state, 'A')?.runId ?? '');
  const runB = usePage((state) => shownRun(state, 'B')?.runId ?? '');
  const show = usePage((state) => state.inspector.show);
  const [drawn, setDrawn] = useState<{ readonly bands: readonly Band[]; readonly link: string | null }>({ bands: [], link: null });

  useLayoutEffect(() => {
    const element = svg.current?.parentElement;
    if (element === null || element === undefined) return;
    const measure = () => {
      const origin = element.getBoundingClientRect();
      const box = (selector: string) => {
        const found = element.querySelector(selector)?.getBoundingClientRect();
        return found === undefined || found.width === 0 ? null : { left: found.left - origin.left, right: found.right - origin.left, top: found.top - origin.top, bottom: found.bottom - origin.top };
      };
      const model = box('[data-flow="model"]');
      const bands: Band[] = [];
      if (model !== null) {
        const part = (model.bottom - model.top) / 5;
        (['A', 'B'] as const).forEach((slot, index) => {
          const which = slot === 'A' ? 'a' : 'b';
          const panel = box(`.prompt-panel[data-tint="${which}"]`);
          const answer = box(`.prompt-panel[data-tint="${which}"] .answer`);
          const list = box(`.flow-next[data-slot="${slot}"] ol`);
          const into = model.top + part * (index === 0 ? 1 : 3);
          if (panel !== null && answer !== null) bands.push({ which, stage: 1, path: bandPath(panel.right, answer.top, answer.bottom, model.left, into, into + part) });
          if (list !== null) bands.push({ which, stage: 2, path: bandPath(model.right, into, into + part, list.left - 8, list.top, list.bottom) });
        });
      }
      let link: string | null = null;
      if (featured !== null) {
        const fromA = box(`[data-flow-row="A-${featured.id}"]`);
        const fromB = box(`[data-flow-row="B-${featured.id}"]`);
        if (fromA !== null && fromB !== null) {
          const bend = Math.max(fromA.right, fromB.right) + 42;
          const yA = (fromA.top + fromA.bottom) / 2;
          const yB = (fromB.top + fromB.bottom) / 2;
          link = `M ${fromA.right + 4} ${yA} C ${bend} ${yA} ${bend} ${yB} ${fromB.right + 4} ${yB}`;
        }
      }
      setDrawn({ bands, link });
    };
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(element);
    element.querySelectorAll('.prompt-panel, .flow-next').forEach((part) => observer.observe(part));
    return () => observer.disconnect();
  }, [featured, runA, runB]);

  return (
    <svg className="flow-ribbons" ref={svg} aria-hidden="true">
      <g key={`${runA}|${runB}`}>
        {drawn.bands.map((band) => (
          <path
            key={`${band.which}${band.stage}`}
            className="flow-band"
            data-which={band.which}
            data-stage={band.stage}
            data-faded={show !== 'compare' && band.which !== show.toLowerCase() ? '' : undefined}
            d={band.path}
          />
        ))}
      </g>
      {drawn.link !== null && <path className="flow-link" d={drawn.link} />}
    </svg>
  );
}

/**
 * The prompts, the model and each prompt's likeliest next tokens as one picture flowing left to right, joined by
 * ribbons in the prompts' colors (DESIGN.md section 3). The model's button opens the results below.
 */
export function FlowLayout({ inside, onInside }: { readonly inside: boolean; readonly onInside: (open: boolean) => void }) {
  const hasB = usePage((state) => state.slots.B !== undefined);
  const featured = useFeatured();
  return (
    <div className="flow">
      <p className="label flow-heading" data-area="prompts">
        Prompts
      </p>
      <p className="label flow-heading" data-area="model">
        The model
      </p>
      <p className="label flow-heading" data-area="next">
        Next word
      </p>
      <div className="flow-cell" data-area="prompt-a">
        <PromptPanel slotKey="A" />
      </div>
      <div className="flow-cell" data-area="prompt-b">
        {hasB ? <PromptPanel slotKey="B" /> : <AddPromptB />}
      </div>
      <div className="flow-cell" data-area="model-block">
        <ModelBlock inside={inside} onInside={onInside} />
      </div>
      <div className="flow-cell flow-list-cell" data-area="next-a">
        <NextList slotKey="A" featured={featured} />
      </div>
      <div className="flow-cell flow-list-cell" data-area="next-b">
        {hasB && <NextList slotKey="B" featured={featured} />}
      </div>
      <FlowRibbons featured={featured} />
    </div>
  );
}

/** The results tabs, opened from the model's button: they come into view below, and Close hides them and puts focus back on the button. */
export function FlowInside({ onClose, children }: { readonly onClose: () => void; readonly children: ReactNode }) {
  const section = useRef<HTMLElement>(null);
  useEffect(() => {
    section.current?.scrollIntoView({ behavior: prefersReducedMotion() ? 'auto' : 'smooth', block: 'start' });
  }, []);
  return (
    <section className="flow-inside" id={INSIDE_ID} ref={section} aria-label="Inside the model">
      <div className="flow-inside-head">
        <p className="label">Inside the model</p>
        <button
          type="button"
          className="button small"
          onClick={() => {
            onClose();
            document.getElementById(LOOK_INSIDE_ID)?.focus();
          }}
        >
          Close
        </button>
      </div>
      {children}
    </section>
  );
}

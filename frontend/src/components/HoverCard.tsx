import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type FocusEvent,
  type PointerEvent,
  type ReactNode,
} from 'react';
import { MODELS, type ModelKey } from '../engine/models';
import { shownAttentionRow, shownRun, type PageRun, type SlotKey } from '../state/store';
import { usePage } from '../state/usePage';
import { changeInPoints, describeToken, percent, selectionLabel } from '../viz/format';
import { useComparison } from './comparison';
import { TokenChip } from './TokenChip';

/**
 * What a hover card tells about: a token of a prompt's shown run, a next-token candidate, or an attention head
 * (DESIGN.md section 3). Tokens and candidates name their prompt, not a run, so an open card follows a new run.
 */
export type HoverTarget =
  | {
      readonly kind: 'token';
      readonly slot: SlotKey;
      readonly position: number;
      /** Says the token's share of the focus token's attention in the shown head, where the card opens over the reading view. */
      readonly withAttention?: boolean;
    }
  | {
      readonly kind: 'candidate';
      readonly tokenId: number;
      /** The prompt whose top list gives the candidate's probability when A and B are not both run. */
      readonly slot: SlotKey | null;
      /** What a click does, or why it can't, or what the value is: "Click to add it as the next token". */
      readonly hint?: string;
    }
  | {
      readonly kind: 'head';
      readonly layer: number;
      readonly head: number;
      /** The model of the run whose heads are drawn; the same numbers in another model are an unrelated head. */
      readonly model: ModelKey;
      readonly hint?: string;
    };

/** The handlers that open the card from an element: pointing with a mouse or pen, a tap, and keyboard focus. */
export type HoverCardHandlers = {
  readonly onPointerEnter?: (event: PointerEvent<HTMLElement>) => void;
  readonly onPointerLeave?: (event: PointerEvent<HTMLElement>) => void;
  readonly onPointerDown?: (event: PointerEvent<HTMLElement>) => void;
  readonly onFocus?: (event: FocusEvent<HTMLElement>) => void;
  readonly onBlur?: (event: FocusEvent<HTMLElement>) => void;
};

interface Shown {
  readonly anchor: HTMLElement;
  readonly target: HoverTarget;
}

interface HoverCardControls {
  show(anchor: HTMLElement, target: HoverTarget): void;
  hide(anchor: HTMLElement): void;
  /** Opens the card for a tapped element, or closes it when the element's card is open. */
  toggle(anchor: HTMLElement, target: HoverTarget): void;
}

const HoverCardContext = createContext<HoverCardControls | null>(null);

/** The card's element ID, which the element it describes names in aria-describedby while it is open. */
const CARD_ID = 'hover-card';
/** How long a card stays after the pointer leaves, in milliseconds, so moving to the next chip doesn't flicker. */
const HIDE_AFTER_MILLISECONDS = 60;
/** The space between the card and its element, and the card and the window's edges, in CSS pixels. */
const MARGIN = 8;

/**
 * Hands that open the one hover card to any element: hook them up with {...card(target)}. Without a
 * HoverCardProvider, they do nothing.
 */
export function useHoverCard(): (target: HoverTarget | null) => HoverCardHandlers {
  const controls = useContext(HoverCardContext);
  return useCallback(
    (target) => {
      if (controls === null || target === null) return {};
      return {
        onPointerEnter: (event) => {
          if (event.pointerType !== 'touch') controls.show(event.currentTarget, target);
        },
        onPointerLeave: (event) => {
          if (event.pointerType !== 'touch') controls.hide(event.currentTarget);
        },
        onPointerDown: (event) => {
          if (event.pointerType === 'touch') controls.toggle(event.currentTarget, target);
        },
        onFocus: (event) => controls.show(event.currentTarget, target),
        onBlur: (event) => controls.hide(event.currentTarget),
      };
    },
    [controls],
  );
}

/** A prompt token: its chip, then its ID, position, characters and part, and its share of the focus token's attention. */
function TokenFacts({ target }: { readonly target: Extract<HoverTarget, { kind: 'token' }> }) {
  const run = usePage((state) => shownRun(state, target.slot));
  const row = usePage((state) => (target.withAttention === true ? shownAttentionRow(state, target.slot) : null));
  const token = run?.result.tokens[target.position];
  const cardNumber = useMemo(() => cardNumbers(run), [run]);
  if (run === null || token === undefined) return null;
  const read = row?.status === 'ready' && row.result.run === run.runId ? row.result : null;
  const share = read?.row[target.position];
  return (
    <>
      <p className="hover-card-title">
        <TokenChip piece={token.piece} /> <span className="note">in prompt {run.slot}</span>
      </p>
      <p data-testid="hover-card-facts">{describeToken(token, cardNumber)}</p>
      {read !== null && share !== undefined && (
        <p>
          {percent(share)} of #{read.position}’s attention in {selectionLabel(read.selection).toLowerCase()}
        </p>
      )}
    </>
  );
}

/** Each card's number in the run, from 1, by card ID. */
function cardNumbers(run: PageRun | null): ReadonlyMap<string, number> {
  const cards = run?.segments.filter((segment) => segment.kind === 'card') ?? [];
  return new Map(cards.map((segment, index) => [segment.cardId ?? '', index + 1]));
}

/** A candidate: its probability and rank in A and in B with the change, or in its one run. */
function CandidateFacts({ target }: { readonly target: Extract<HoverTarget, { kind: 'candidate' }> }) {
  const comparison = useComparison();
  const run = usePage((state) => (target.slot === null ? null : shownRun(state, target.slot)));
  const row = comparison?.rows?.find((candidate) => candidate.id === target.tokenId) ?? null;
  const index = run?.result.next.top.findIndex((candidate) => candidate.id === target.tokenId) ?? -1;
  const single = run === null || index < 0 ? undefined : run.result.next.top[index];
  const piece = row?.piece ?? single?.piece;
  if (piece === undefined) return null;
  return (
    <>
      <p className="hover-card-title">
        <TokenChip piece={piece} /> <span className="note">as the next token</span>
      </p>
      {row !== null ? (
        <p data-testid="hover-card-facts">
          <span className="value" data-which="a">
            A {row.a === null ? '…' : `${percent(row.a.p)} · #${row.a.rank}`}
          </span>
          {' · '}
          <span className="value" data-which="b">
            B {row.b === null ? '…' : `${percent(row.b.p)} · #${row.b.rank}`}
          </span>
          {row.a !== null && row.b !== null && ` · ${changeInPoints(row.a.p, row.b.p)}`}
        </p>
      ) : (
        single !== undefined &&
        run !== null && (
          <p data-testid="hover-card-facts">
            {percent(single.p)} · #{index + 1} in prompt {run.slot}
          </p>
        )
      )}
      {target.hint !== undefined && <p className="note">{target.hint}</p>}
    </>
  );
}

/** A head: its layer and head, and which of the model's heads it is. */
function HeadFacts({ target }: { readonly target: Extract<HoverTarget, { kind: 'head' }> }) {
  const model = MODELS[target.model];
  return (
    <>
      <p className="hover-card-title">
        {selectionLabel(target)} <span className="note">of {model.label}</span>
      </p>
      <p data-testid="hover-card-facts">
        One of {model.layers * model.heads} heads: {model.layers} layers of {model.heads}
      </p>
      {target.hint !== undefined && <p className="note">{target.hint}</p>}
    </>
  );
}

/** The open card, above its element, or below it when there's no room above, inside the window's edges. */
function Card({ shown }: { readonly shown: Shown }) {
  const card = useRef<HTMLDivElement>(null);
  const [place, setPlace] = useState<{ readonly left: number; readonly top: number } | null>(null);
  useLayoutEffect(() => {
    const update = () => {
      const element = card.current;
      if (element === null) return;
      const anchor = shown.anchor.getBoundingClientRect();
      const box = element.getBoundingClientRect();
      const left = Math.min(Math.max(anchor.left + anchor.width / 2 - box.width / 2, MARGIN), window.innerWidth - box.width - MARGIN);
      const above = anchor.top - box.height - MARGIN;
      setPlace({ left, top: above >= MARGIN ? above : anchor.bottom + MARGIN });
    };
    update();
    window.addEventListener('scroll', update, { passive: true, capture: true });
    window.addEventListener('resize', update);
    return () => {
      window.removeEventListener('scroll', update, { capture: true });
      window.removeEventListener('resize', update);
    };
  }, [shown]);
  const { target } = shown;
  let content: ReactNode;
  if (target.kind === 'token') content = <TokenFacts target={target} />;
  else if (target.kind === 'candidate') content = <CandidateFacts target={target} />;
  else content = <HeadFacts target={target} />;
  return (
    <div
      ref={card}
      id={CARD_ID}
      className="hover-card"
      role="tooltip"
      data-testid="hover-card"
      style={place === null ? { visibility: 'hidden', left: 0, top: 0 } : { left: place.left, top: place.top }}
    >
      {content}
    </div>
  );
}

/**
 * The page's one hover card (DESIGN.md section 3): it opens over a token, a candidate or a head when the pointer is on
 * it, when it is tapped, and when it has keyboard focus. A tap elsewhere or Escape closes it.
 */
export function HoverCardProvider({ children }: { readonly children: ReactNode }) {
  const [shown, setShown] = useState<Shown | null>(null);
  const hideTimer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);
  const controls = useMemo<HoverCardControls>(
    () => ({
      show: (anchor, target) => {
        clearTimeout(hideTimer.current);
        setShown({ anchor, target });
      },
      hide: (anchor) => {
        clearTimeout(hideTimer.current);
        hideTimer.current = setTimeout(() => setShown((current) => (current?.anchor === anchor ? null : current)), HIDE_AFTER_MILLISECONDS);
      },
      toggle: (anchor, target) => {
        clearTimeout(hideTimer.current);
        setShown((current) => (current?.anchor === anchor ? null : { anchor, target }));
      },
    }),
    [],
  );

  useEffect(() => {
    if (shown === null) return;
    const { anchor } = shown;
    anchor.setAttribute('aria-describedby', CARD_ID);
    const closeOutside = (event: globalThis.PointerEvent) => {
      if (!(event.target instanceof Node && anchor.contains(event.target))) setShown(null);
    };
    const closeOnEscape = (event: KeyboardEvent) => {
      if (event.key === 'Escape') setShown(null);
    };
    // An element that leaves the page takes its card with it.
    const watcher = new MutationObserver(() => {
      if (!anchor.isConnected) setShown(null);
    });
    watcher.observe(document.body, { childList: true, subtree: true });
    document.addEventListener('pointerdown', closeOutside, true);
    document.addEventListener('keydown', closeOnEscape);
    return () => {
      anchor.removeAttribute('aria-describedby');
      watcher.disconnect();
      document.removeEventListener('pointerdown', closeOutside, true);
      document.removeEventListener('keydown', closeOnEscape);
    };
  }, [shown]);

  useEffect(() => () => clearTimeout(hideTimer.current), []);

  return (
    <HoverCardContext.Provider value={controls}>
      {children}
      {shown !== null && <Card shown={shown} />}
    </HoverCardContext.Provider>
  );
}

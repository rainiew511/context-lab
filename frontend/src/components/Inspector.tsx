import { useMemo, useRef, type CSSProperties, type ReactNode } from 'react';
import { selectionProblem } from '../engine/attention';
import type { PageToken } from '../engine/client';
import { MODELS } from '../engine/models';
import {
  focusOf,
  generateBlocker,
  isShownRunOutdated,
  shownAttentionRow,
  shownMatrix,
  shownRun,
  shownSelection,
  shownThumbs,
  type Fetched,
  type InspectorTab,
  type PageRun,
  type SlotKey,
} from '../state/store';
import { usePage } from '../state/usePage';
import { cardColor } from '../viz/colors';
import { bits, percent, runNumber, showToken } from '../viz/format';
import { withViewTransition } from '../viz/motion';
import { AttentionFocus } from './AttentionFocus';
import { AttentionMatrix } from './AttentionMatrix';
import { CardShares } from './CardShares';
import { HeadNavigator, selectionLabel } from './HeadNavigator';
import { ReadingView } from './ReadingView';
import { ScaleLegend } from './ScaleLegend';

/** What hovering a token tells: ID, position, offsets in characters and where it belongs (DESIGN.md section 9). */
function describeToken(token: PageToken, cardNumber: ReadonlyMap<string, number>): string {
  const parts = [`ID ${token.id}`, `position ${token.index}`];
  if (token.start !== null && token.end !== null) parts.push(`characters ${token.start} to ${token.end}`);
  if (token.bucket === 'special') parts.push('start token');
  else if (token.bucket.startsWith('card:')) parts.push(`card ${cardNumber.get(token.bucket.slice(5)) ?? '?'}`);
  else parts.push(token.bucket);
  if (token.typedAsText) parts.push('special token typed as text');
  return parts.join(' · ');
}

/** The run's tokens in order, colored by bucket; a card's color follows its lineage. */
function TokenStrip({ run }: { readonly run: PageRun }) {
  const cards = useMemo(() => run.segments.filter((segment) => segment.kind === 'card'), [run]);
  const cardNumber = useMemo(() => new Map(cards.map((segment, index) => [segment.cardId ?? '', index + 1])), [cards]);
  const lineageOf = useMemo(() => new Map(cards.map((segment) => [segment.cardId ?? '', segment.lineageId ?? ''])), [cards]);
  return (
    <div>
      <h3 className="label">Tokens ({run.result.tokens.length})</h3>
      <ol className="chips" aria-label="Tokens" data-testid="tokens">
        {run.result.tokens.map((token) => {
          const cardId = token.bucket.startsWith('card:') ? token.bucket.slice(5) : null;
          const lineage = cardId === null ? undefined : lineageOf.get(cardId);
          const style = lineage === undefined ? undefined : ({ '--chip-color': cardColor(lineage) } as CSSProperties);
          const description = describeToken(token, cardNumber);
          return (
            <li
              key={token.index}
              className="chip"
              data-bucket={cardId === null ? token.bucket : 'card'}
              data-card={cardId === null ? undefined : `card ${cardNumber.get(cardId) ?? '?'}`}
              data-card-color={lineage === undefined ? undefined : ''}
              style={style}
              title={description}
              aria-label={`${showToken(token.piece)}: ${description}`}
            >
              {showToken(token.piece)}
            </li>
          );
        })}
      </ol>
    </div>
  );
}

/**
 * The most probable next tokens after the last token, with bars and the entropy (DESIGN.md section 9). Clicking one
 * adds its ID to the generated tokens (DESIGN.md section 7).
 */
function NextTokens({ run, slotKey }: { readonly run: PageRun; readonly slotKey: SlotKey }) {
  const appendToken = usePage((state) => state.appendToken);
  const blocker = usePage((state) => generateBlocker(state, slotKey));
  const next = run.result.next;
  const last = run.result.tokens[next.position];
  return (
    <div>
      <h3 className="label">After the last {run.identity.continuationIds.length > 0 ? 'token' : 'prompt token'}</h3>
      <p className="note">
        Position {next.position}, “{showToken(last?.piece ?? '')}” · entropy {bits(next.entropyBits)}
        {blocker === null && ' · click a token to add it'}
      </p>
      <ol className="bars" aria-label="Most probable next tokens" data-testid="next-tokens">
        {next.top.map((token) => (
          <li key={token.id}>
            <button
              type="button"
              className="bar-row bar-button"
              disabled={blocker !== null}
              title={blocker ?? `Add “${showToken(token.piece)}” as the next token`}
              onClick={() => void appendToken(slotKey, token.id)}
            >
              <span className="bar-token">{showToken(token.piece)}</span>
              <span className="bar-track" aria-hidden="true">
                <span className="bar-fill" style={{ width: `${Math.max(token.p * 100, 0.3)}%` }} />
              </span>
              <span className="bar-value">{percent(token.p)}</span>
            </button>
          </li>
        ))}
      </ol>
    </div>
  );
}

/** The latest result that was ready for this run, kept while a newer one loads, so the view glides instead of flashing. */
function useLatestReady<Result>(entry: Fetched<Result> | null, runId: string): Result | null {
  const latest = useRef<{ readonly runId: string; readonly result: Result } | null>(null);
  if (entry?.status === 'ready') latest.current = { runId, result: entry.result };
  return latest.current?.runId === runId ? latest.current.result : null;
}

/** The result, or a note while it loads, or why it failed. */
function Shown<Result>({
  entry,
  result,
  what,
  children,
}: {
  readonly entry: Fetched<Result> | null;
  readonly result: Result | null;
  readonly what: string;
  readonly children: (result: Result) => ReactNode;
}) {
  if (entry?.status === 'failed') {
    const message = entry.code === 'run-dropped' ? 'This run is no longer in the engine’s memory. Run the prompt again to see it.' : entry.message;
    return <p className="error">{`Couldn’t get the ${what}: ${message}`}</p>;
  }
  if (result !== null) return children(result);
  return <p className="note">Getting the {what}…</p>;
}

/** The attention tab: the prompt with lines from the focus token, the head navigator, card shares, where the focus looks, and one head's matrix (DESIGN.md section 9). */
function AttentionView({ slotKey, run }: { readonly slotKey: SlotKey; readonly run: PageRun }) {
  const selected = usePage((state) => state.inspector.selection);
  const selection = usePage(shownSelection);
  const previewingHeads = usePage((state) => state.inspector.previewSelection !== null);
  const selectHeads = usePage((state) => state.selectHeads);
  const previewHeads = usePage((state) => state.previewHeads);
  const setFocus = usePage((state) => state.setFocus);
  const previewFocus = usePage((state) => state.previewFocus);
  const focus = usePage((state) => focusOf(state, slotKey)?.position ?? 0);
  const chosen = usePage((state) => focusOf(state, slotKey)?.chosen ?? false);
  const previewingFocus = usePage((state) => focusOf(state, slotKey)?.previewing ?? false);
  const rowEntry = usePage((state) => shownAttentionRow(state, slotKey));
  const thumbsEntry = usePage((state) => shownThumbs(state, slotKey));
  const matrixEntry = usePage((state) => shownMatrix(state, slotKey));
  const row = useLatestReady(rowEntry, run.runId);
  const thumbs = useLatestReady(thumbsEntry, run.runId);
  const matrix = useLatestReady(matrixEntry, run.runId);
  const model = MODELS[run.identity.model];
  const tokens = run.result.tokens;
  const focusText = `“${showToken(tokens[focus]?.piece ?? '')}” #${focus}`;
  const focusLabel = <span className="token-text">{focusText}</span>;
  const fits = selectionProblem(selection, model.layers, model.heads) === null;
  const recomputed = row?.recomputed === true || matrix?.recomputed === true;

  return (
    <div className="attention" role="tabpanel" aria-label="Attention">
      <div className="attention-head">
        <p className="focus-line">
          <span>
            Focus <strong className="token-text">{focusText}</strong>
            {previewingFocus ? ' (preview)' : chosen ? ', chosen' : ', the last prompt token'}
          </span>
          <span className="selection" data-testid="selection">
            {selectionLabel(selection)}
            {previewingHeads && ' (preview)'}
          </span>
          {(previewingFocus || previewingHeads) && <span className="note">Click to keep it</span>}
          {chosen && !previewingFocus && (
            <button type="button" className="link-button" onClick={() => setFocus(slotKey, null)}>
              Back to the last prompt token
            </button>
          )}
        </p>
        <p className="note">Lines run from the focus token to the tokens it attends to; thicker means more attention.</p>
      </div>

      <ReadingView
        run={run}
        row={fits ? (row?.row ?? null) : null}
        focus={focus}
        onPreview={(position) => previewFocus(slotKey, position)}
        onFocus={(position) => setFocus(slotKey, position)}
      />

      <div className="attention-grid">
        <section className="attention-section" aria-labelledby="heads-heading">
          <h3 className="label" id="heads-heading">
            Heads
          </h3>
          <Shown entry={thumbsEntry} result={thumbs} what="head pictures">
            {(result) => <HeadNavigator thumbs={result} selection={selected} onSelect={selectHeads} onPreview={previewHeads} />}
          </Shown>
          <p className="note">Each picture is one head’s pattern, averaged over blocks of tokens, so it is approximate. Point at a head to preview it; click to keep it.</p>
          <ScaleLegend />
        </section>

        <div className="attention-side">
          <section className="attention-section" aria-labelledby="shares-heading">
            <h3 className="label" id="shares-heading">
              Shares of {focusLabel}’s attention
            </h3>
            {fits ? (
              <Shown entry={rowEntry} result={row} what="attention">
                {(result) => <CardShares shares={result.shares} run={run} />}
              </Shown>
            ) : (
              <p className="note">{`${model.label} has ${model.layers} layers of ${model.heads} heads; pick one of its heads.`}</p>
            )}
          </section>

          {fits && row !== null && (
            <section className="attention-section" aria-labelledby="looks-heading">
              <h3 className="label" id="looks-heading">
                Where {focusLabel} looks
              </h3>
              <AttentionFocus row={row.row} tokens={tokens} />
            </section>
          )}

          <section className="attention-section" aria-labelledby="matrix-heading">
            <h3 className="label" id="matrix-heading">
              Pattern of layer {selection.layer}, head {selection.head}
            </h3>
            {fits ? (
              <Shown entry={matrixEntry} result={matrix} what="pattern">
                {(result) => (
                  <AttentionMatrix
                    matrix={result}
                    tokens={tokens}
                    focus={focus}
                    onPreview={(position) => previewFocus(slotKey, position)}
                    onFocus={(position) => setFocus(slotKey, position)}
                  />
                )}
              </Shown>
            ) : (
              <p className="note">{`${model.label} has ${model.layers} layers of ${model.heads} heads; pick one of its heads.`}</p>
            )}
          </section>
        </div>
      </div>

      {recomputed && <p className="note">This run’s attention had been dropped to save memory and was computed again from its tokens.</p>}
      <p className="note">Attention shows where each head reads from, not what caused the prediction.</p>
    </div>
  );
}

/** What the slot's run shows, named with its run and whether it is current (DESIGN.md sections 3 and 6). */
export function Inspector({ slotKey }: { readonly slotKey: SlotKey }) {
  const run = usePage((state) => shownRun(state, slotKey));
  const outdated = usePage((state) => isShownRunOutdated(state, slotKey));
  const tab = usePage((state) => state.inspector.tab);
  const showTab = usePage((state) => state.showTab);
  const hasB = usePage((state) => state.slots.B !== undefined);
  const showSlot = usePage((state) => state.showSlot);
  const open = (next: InspectorTab) => {
    if (next !== tab) withViewTransition(() => showTab(next));
  };
  const tabs = (
    <div className="inspector-controls">
      {hasB && (
        <div className="switch" role="group" aria-label="Which prompt to inspect">
          {(['A', 'B'] as const).map((key) => (
            <button key={key} type="button" aria-pressed={slotKey === key} onClick={() => showSlot(key)}>
              {key}
            </button>
          ))}
        </div>
      )}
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
  if (run === null) {
    return (
      <section className="panel inspector-panel" aria-labelledby="inspector">
        <div className="panel-head">
          <h2 id="inspector">Inspector</h2>
          {tabs}
        </div>
        <p className="note">Run the prompt to see its tokens, the most probable next tokens and where the model’s attention goes.</p>
      </section>
    );
  }
  const number = runNumber(run.runId);
  return (
    <section className="panel results inspector-panel" data-outdated={outdated} aria-labelledby="inspector">
      <div className="panel-head">
        <h2 id="inspector">Inspector</h2>
        {tabs}
      </div>
      <span className="inspecting" data-testid="inspecting">
        Inspecting {slotKey} · run {number} · {outdated ? 'outdated' : 'current'}
      </span>
      {outdated && <p className="flag">Outdated: the prompt changed after run {number}. Run to update.</p>}
      {tab === 'next' ? (
        <div role="tabpanel" aria-label="Next token" key={run.runId} className="appear">
          <TokenStrip run={run} />
          <NextTokens run={run} slotKey={slotKey} />
        </div>
      ) : (
        <AttentionView slotKey={slotKey} run={run} />
      )}
    </section>
  );
}

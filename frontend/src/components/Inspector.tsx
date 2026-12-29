import { useMemo, useRef, type CSSProperties } from 'react';
import { selectionProblem } from '../engine/attention';
import { MODELS, type ModelEntry } from '../engine/models';
import {
  focusOf,
  generateBlocker,
  isShownRunOutdated,
  runShares,
  sameTokenizer,
  shownAttentionRow,
  shownMatrix,
  shownRun,
  shownSelection,
  shownThumbs,
  type InspectorShow,
  type PageRun,
  type SlotKey,
} from '../state/store';
import { usePage } from '../state/usePage';
import { cardColor } from '../viz/colors';
import { bits, describeToken, fairPick, selectionLabel, showToken } from '../viz/format';
import { useFlipList } from '../viz/motion';
import { AttentionFocus } from './AttentionFocus';
import { AttentionMatrix } from './AttentionMatrix';
import { CardShares } from './CardShares';
import { CompareAttention } from './Compare';
import { Shown, useKeptRead, useLasting, useSteadyHeight } from './Fetched';
import { moveFocusAlong } from './handlers';
import { useHoverCard } from './HoverCard';
import { HeadNavigator } from './HeadNavigator';
import { LensChart, useLensColumn, useLensLanes } from './Lens';
import { InspectorControls } from './InspectorControls';
import { ReadingView } from './ReadingView';
import { ScaleLegend } from './ScaleLegend';
import { CountingPercent, TokenChip, usePointedToken } from './TokenChip';
import { SwitchEffects, useHeadSwitching } from './Switches';

/**
 * The run's tokens in order, colored by bucket; a card's color follows its lineage. Each opens the hover card; Tab
 * reaches the first and the arrow keys the others.
 */
function TokenStrip({ run }: { readonly run: PageRun }) {
  const card = useHoverCard();
  const cards = useMemo(() => run.segments.filter((segment) => segment.kind === 'card'), [run]);
  const cardNumber = useMemo(() => new Map(cards.map((segment, index) => [segment.cardId ?? '', index + 1])), [cards]);
  const lineageOf = useMemo(() => new Map(cards.map((segment) => [segment.cardId ?? '', segment.lineageId ?? ''])), [cards]);
  return (
    <ol className="chips" aria-label={`Prompt ${run.slot}'s tokens`} data-testid={`tokens-${run.slot}`} onKeyDown={(event) => moveFocusAlong(event, 'li')}>
        {run.result.tokens.map((token) => {
          const cardId = token.bucket.startsWith('card:') ? token.bucket.slice(5) : null;
          const lineage = cardId === null ? undefined : lineageOf.get(cardId);
          const style = lineage === undefined ? undefined : ({ '--chip-color': cardColor(lineage) } as CSSProperties);
          const description = describeToken(token, cardNumber);
          return (
            <TokenChip
              key={token.index}
              as="li"
              piece={token.piece}
              tokenId={token.id}
              data-bucket={cardId === null ? token.bucket : 'card'}
              data-card={cardId === null ? undefined : `card ${cardNumber.get(cardId) ?? '?'}`}
              data-card-color={lineage === undefined ? undefined : ''}
              style={style}
              tabIndex={token.index === 0 ? 0 : -1}
              aria-label={`${showToken(token.piece)}: ${description}`}
              {...card({ kind: 'token', slot: run.slot, position: token.index })}
            />
          );
        })}
    </ol>
  );
}

/** How many of the run's tokens each part holds, in prompt order: "1 start token", "16 in card 1", "10 in the sentence". */
function partCounts(run: PageRun): string[] {
  const cards = run.segments.filter((segment) => segment.kind === 'card');
  const cardNumber = new Map(cards.map((segment, index) => [segment.cardId ?? '', index + 1] as const));
  const counts = new Map<string, number>();
  for (const token of run.result.tokens) counts.set(token.bucket, (counts.get(token.bucket) ?? 0) + 1);
  return [...counts].map(([bucket, count]) => {
    if (bucket === 'special') return count === 1 ? '1 start token' : `${count} special tokens`;
    if (bucket === 'first') return 'the first token';
    if (bucket.startsWith('card:')) return `${count} in card ${cardNumber.get(bucket.slice(5)) ?? '?'}`;
    if (bucket === 'question') return `${count} in the sentence`;
    if (bucket === 'spacing') return `${count} in blank lines and spacing`;
    if (bucket === 'generated') return `${count} generated`;
    return `${count} across a boundary`;
  });
}

/** One next-token candidate: a bar that slides to new values, its chip, and its probability counting to new values. */
function NextToken({
  token,
  slot,
  blocker,
  onAdd,
}: {
  readonly token: PageRun['result']['next']['top'][number];
  readonly slot: SlotKey;
  readonly blocker: string | null;
  readonly onAdd: () => void;
}) {
  const { pointed, handlers } = usePointedToken(token.id);
  const card = useHoverCard();
  return (
    <li data-flip-key={token.id} data-pointed={pointed ? '' : undefined} {...handlers}>
      <button
        type="button"
        className="bar-row bar-button"
        disabled={blocker !== null}
        onClick={onAdd}
        {...card({ kind: 'candidate', tokenId: token.id, slot, hint: blocker ?? 'Click to add it as the next token' })}
      >
        <span className="bar-token">
          <TokenChip piece={token.piece} />
        </span>
        <span className="bar-track" aria-hidden="true">
          <span className="bar-fill" style={{ width: `${Math.max(token.p * 100, 0.3)}%` }} />
        </span>
        <span className="bar-value">
          <CountingPercent value={token.p} />
        </span>
      </button>
    </li>
  );
}

/**
 * The most probable next tokens after the last token, with bars and the entropy (DESIGN.md section 9). When the run
 * changes, each token slides to its new rank. Clicking one adds its ID to the generated tokens (DESIGN.md section 7).
 */
function NextTokens({ run, slotKey }: { readonly run: PageRun; readonly slotKey: SlotKey }) {
  const appendToken = usePage((state) => state.appendToken);
  const blocker = usePage((state) => generateBlocker(state, slotKey));
  const list = useRef<HTMLOListElement>(null);
  const next = run.result.next;
  useFlipList(list, next.top);
  const last = run.result.tokens[next.position];
  return (
    <div>
      <p className="note">
        After the last {run.identity.continuationIds.length > 0 ? 'token' : 'prompt token'}, “{showToken(last?.piece ?? '')}” #{next.position} · entropy{' '}
        {bits(next.entropyBits)}, as unsure as a fair pick among about {fairPick(next.entropyBits)} tokens
        {blocker === null && ' · click a token to add it'}
      </p>
      <ol className="bars" aria-label={`Prompt ${slotKey}'s most probable next tokens`} data-testid={`next-tokens-${slotKey}`} ref={list}>
        {next.top.map((token) => (
          <NextToken key={token.id} token={token} slot={slotKey} blocker={blocker} onAdd={() => void appendToken(slotKey, token.id)} />
        ))}
      </ol>
    </div>
  );
}

/** One prompt's attention: the prompt with lines from the focus token, the head navigator, card shares, where the focus looks, and one head's matrix (DESIGN.md section 9). */
function AttentionView({ slotKey, run }: { readonly slotKey: SlotKey; readonly run: PageRun }) {
  const selected = usePage((state) => state.inspector.selection);
  const selection = usePage(shownSelection);
  const previewingHeads = usePage((state) => state.inspector.previewSelection !== null);
  const selectHeads = usePage((state) => state.selectHeads);
  const previewHeads = usePage((state) => state.previewHeads);
  const headSwitching = useHeadSwitching();
  const lensLanes = useLensLanes([slotKey]);
  const lensColumn = useLensColumn(lensLanes, MODELS[run.identity.model].layers);
  const switchedOff = run.identity.switchedOff;
  const setFocus = usePage((state) => state.setFocus);
  const previewFocus = usePage((state) => state.previewFocus);
  const focus = usePage((state) => focusOf(state, slotKey)?.position ?? 0);
  const chosen = usePage((state) => focusOf(state, slotKey)?.chosen ?? false);
  const previewingFocus = usePage((state) => focusOf(state, slotKey)?.previewing ?? false);
  const rowEntry = usePage((state) => shownAttentionRow(state, slotKey));
  const thumbsEntry = usePage((state) => shownThumbs(state, slotKey));
  const matrixEntry = usePage((state) => shownMatrix(state, slotKey));
  const { result: row, stale: rowStale } = useKeptRead(rowEntry, run.runId);
  const { result: thumbs } = useKeptRead(thumbsEntry, run.runId);
  const { result: matrix, stale: matrixStale } = useKeptRead(matrixEntry, run.runId);
  const rowDimmed = useLasting(rowStale);
  const matrixDimmed = useLasting(matrixStale);
  const shares = useMemo(() => (row === null ? null : runShares(row.row, run)), [row, run]);
  const model = MODELS[run.identity.model];
  const tokens = run.result.tokens;
  const tint = slotKey === 'A' ? 'a' : 'b';
  const tokenLabel = (position: number) => <TokenChip piece={tokens[position]?.piece ?? ''} tokenId={tokens[position]?.id} position={position} />;
  const focusLabel = tokenLabel(focus);
  const rowLabel = tokenLabel(row?.position ?? focus);
  const rowHead = selectionLabel(row?.selection ?? selection).toLowerCase();
  const fits = selectionProblem(selection, model.layers, model.heads) === null;
  const recomputed = row?.recomputed === true || matrix?.recomputed === true;
  const side = useRef<HTMLDivElement>(null);
  useSteadyHeight(side, previewingHeads || previewingFocus);

  return (
    <div className="attention">
      <div className="attention-head">
        <p className="focus-line">
          <span>
            Focus {focusLabel}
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
          {(rowDimmed || matrixDimmed) && <span className="note">Updating…</span>}
        </p>
        <p className="note">Lines run from the focus token to the tokens it attends to; thicker means more attention.</p>
      </div>

      <ReadingView
        run={run}
        row={fits ? row : null}
        stale={rowStale}
        focus={focus}
        tint={tint}
        onPreview={(position) => previewFocus(slotKey, position)}
        onFocus={(position) => setFocus(slotKey, position)}
      />

      <div className="attention-grid">
        <section className="attention-section" aria-labelledby="heads-heading">
          <h3 className="label" id="heads-heading">
            Heads
          </h3>
          <SwitchEffects />
          <LensChart lanes={lensLanes} />
          <Shown entry={thumbsEntry} result={thumbs} what="head pictures">
            {(result) => (
              <HeadNavigator
                thumbs={result}
                model={run.identity.model}
                selection={selected}
                tint={tint}
                onSelect={selectHeads}
                onPreview={previewHeads}
                switchedOff={switchedOff}
                beside={lensColumn}
                {...headSwitching}
              />
            )}
          </Shown>
          <p className="note">Each picture is one head’s pattern, averaged over blocks of tokens, so it is approximate. Point at a head to preview it; {headSwitching.onSwitchHead === undefined ? 'click to keep it.' : 'click it to switch it off or on.'}</p>
          <ScaleLegend tints={[tint]} />
        </section>

        <div className="attention-side" ref={side}>
          <section className="attention-section" aria-labelledby="shares-heading" data-stale={rowDimmed ? '' : undefined}>
            <h3 className="label" id="shares-heading">
              Shares of {rowLabel}’s attention in {rowHead}
            </h3>
            {fits ? (
              <Shown entry={rowEntry} result={shares} what="attention">
                {(result) => <CardShares shares={result} run={run} />}
              </Shown>
            ) : (
              <p className="note">{`${model.label} has ${model.layers} layers of ${model.heads} heads; pick one of its heads.`}</p>
            )}
          </section>

          {fits && row !== null && (
            <section className="attention-section" aria-labelledby="looks-heading" data-stale={rowDimmed ? '' : undefined}>
              <h3 className="label" id="looks-heading">
                Where {rowLabel} looks in {rowHead}
              </h3>
              <AttentionFocus row={row.row} tokens={tokens} />
            </section>
          )}

          <section className="attention-section" aria-labelledby="matrix-heading" data-stale={matrixDimmed ? '' : undefined}>
            <h3 className="label" id="matrix-heading">
              Pattern of layer {matrix?.layer ?? selection.layer}, head {matrix?.head ?? selection.head}
            </h3>
            {fits ? (
              <Shown entry={matrixEntry} result={matrix} what="pattern">
                {(result) => (
                  <AttentionMatrix
                    matrix={result}
                    tokens={tokens}
                    focus={focus}
                    tint={tint}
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

/** Which shown prompts couldn't run, so what the results show is from before the change (DESIGN.md section 6); null when none. */
function failureNote(
  compare: boolean,
  key: SlotKey,
  runs: Readonly<Record<SlotKey, PageRun | null>>,
  failed: Readonly<Record<SlotKey, boolean>>,
): string | null {
  const keys: readonly SlotKey[] = compare ? ['A', 'B'] : [key];
  const stuck = keys.filter((slot) => failed[slot]);
  if (stuck.length === 0) return null;
  const named = compare ? `Prompt ${stuck.join(' and prompt ')}` : 'This prompt';
  const shown = keys.some((slot) => runs[slot] !== null) ? ' What shows here is from before the change.' : '';
  return `${named} couldn’t run: see the message in the prompt.${shown}`;
}

/** One prompt's column in the Tokens or Next word tab. */
function Lane({ slotKey, run, outdated, tab }: { readonly slotKey: SlotKey; readonly run: PageRun | null; readonly outdated: boolean; readonly tab: 'tokens' | 'next' }) {
  return (
    <div className="lane" data-tint={slotKey === 'A' ? 'a' : 'b'} data-outdated={outdated ? '' : undefined}>
      <h3 className="lane-name">Prompt {slotKey}</h3>
      {run === null ? (
        <p className="note">Run the prompt to see {tab === 'tokens' ? 'its tokens' : 'its most likely next tokens'}.</p>
      ) : tab === 'tokens' ? (
        <>
          <p className="note">
            {run.result.tokens.length} tokens: {partCounts(run).join(', ')}.
          </p>
          <TokenStrip run={run} />
        </>
      ) : (
        <NextTokens run={run} slotKey={slotKey} />
      )}
    </div>
  );
}

/** The attention tab: one prompt's attention, or A's and B's compared. */
function AttentionTab({
  compare,
  slotKey,
  runs,
  outdated,
}: {
  readonly compare: boolean;
  readonly slotKey: SlotKey;
  readonly runs: Readonly<Record<SlotKey, PageRun | null>>;
  readonly outdated: Readonly<Record<SlotKey, boolean>>;
}) {
  const chosen = usePage((state) => state.model);
  const shown = compare ? runs.A : runs[slotKey];
  // The selected head belongs to the chosen model; the same numbers in another model's run are an unrelated head, but
  // the same head in another version of the chosen model.
  if (shown !== null && !sameTokenizer(shown.identity.model, chosen)) {
    return (
      <p className="note">
        These results are from {MODELS[shown.identity.model].label}. Run {compare ? 'both prompts' : 'the prompt'} with {MODELS[chosen].label} to see its attention heads.
      </p>
    );
  }
  if (compare) {
    const { A: a, B: b } = runs;
    if (a === null || b === null) return <p className="note">Run both prompts to compare where their attention goes.</p>;
    if (a.identity.model !== b.identity.model) return <p className="note">A and B were run with different models. Run both again to compare them.</p>;
    return (
      <CompareAttention a={a} b={b} outdated={outdated} />
    );
  }
  const run = runs[slotKey];
  if (run === null) return <p className="note">Run the prompt to see where the model’s attention goes.</p>;
  return (
    <div className="results" data-tint={slotKey === 'A' ? 'a' : 'b'} data-outdated={outdated[slotKey]}>
      <AttentionView slotKey={slotKey} run={run} />
    </div>
  );
}

/** One plain sentence on what the tab shows, defining its words where they first appear (DESIGN.md section 3). */
function Definition({ tab, model }: { readonly tab: 'tokens' | 'next' | 'attention'; readonly model: ModelEntry }) {
  if (tab === 'tokens') {
    return (
      <p className="definition">
        <strong>Tokens</strong> are the pieces the model reads: whole words, parts of words, spaces and punctuation.
        {model.startTokenIds.length > 0 && ` ${model.label} reads each prompt after a start token.`}
      </p>
    );
  }
  if (tab === 'next') {
    return (
      <p className="definition">
        For every token it knows, the model gives a <strong>chance</strong> (probability) of coming next; the bars show the 10 likeliest. <strong>Entropy</strong> says
        how unsure it is.
      </p>
    );
  }
  return (
    <p className="definition">
      {model.label} has <strong>{model.layers} layers</strong>, each with <strong>{model.heads} attention heads</strong>. A head looks back over the earlier tokens and
      weighs how much each one matters; the lines show where one head looks from one token, the last one unless you click another.
      {model.startTokenIds.length === 0 && ' Many heads park attention on the first token, so it is counted on its own.'}
    </p>
  );
}

/**
 * The results below the chance bars (DESIGN.md section 3): three tabs, Tokens, Next word and Attention. In A vs B, the
 * Tokens and Next word tabs show A and B side by side, and Attention compares them; otherwise they show the inspected
 * prompt.
 */
export function Inspector({ show }: { readonly show: InspectorShow }) {
  const tab = usePage((state) => state.inspector.tab);
  const hasB = usePage((state) => state.slots.B !== undefined);
  const a = usePage((state) => shownRun(state, 'A'));
  const b = usePage((state) => shownRun(state, 'B'));
  const outdatedA = usePage((state) => isShownRunOutdated(state, 'A'));
  const outdatedB = usePage((state) => isShownRunOutdated(state, 'B'));
  const failedA = usePage((state) => state.slots.A.error !== null);
  const failedB = usePage((state) => (state.slots.B?.error ?? null) !== null);
  const compare = show === 'compare' && hasB;
  const chosenModel = usePage((state) => state.model);
  const key: SlotKey = show === 'compare' ? 'A' : show;
  const runs = { A: a, B: b };
  const outdated = { A: outdatedA, B: outdatedB };
  const flag = failureNote(compare, key, runs, { A: failedA, B: failedB });
  const lanes: readonly SlotKey[] = compare ? ['A', 'B'] : [key];
  return (
    <section className="panel inspector-panel" aria-label="Results">
      <InspectorControls />
      {flag !== null && <p className="flag">{flag}</p>}
      <Definition tab={tab} model={MODELS[(compare ? a : runs[key])?.identity.model ?? chosenModel]} />
      {tab === 'attention' ? (
        <div role="tabpanel" aria-label="Attention">
          <AttentionTab compare={compare} slotKey={key} runs={runs} outdated={outdated} />
        </div>
      ) : (
        <div role="tabpanel" aria-label={tab === 'tokens' ? 'Tokens' : 'Next word'}>
          <div className="lanes" data-count={lanes.length}>
            {lanes.map((lane) => (
              <Lane key={lane} slotKey={lane} run={runs[lane]} outdated={outdated[lane]} tab={tab} />
            ))}
          </div>
          {tab === 'tokens' && (
            <p className="note">
              <span className="whitespace-mark">·</span> marks a space and <span className="whitespace-mark">⏎</span> a line break.
            </p>
          )}
        </div>
      )}
    </section>
  );
}

import { useMemo, useRef, type CSSProperties, type ReactNode } from 'react';
import { selectionProblem } from '../engine/attention';
import { MODELS } from '../engine/models';
import { candidateRows, candidateUnion, shareRows, takeaway, type CandidateRow, type ShareRow } from '../state/compare';
import { focusOf, isShownRunOutdated, probabilitiesKey, runShares, shownAttentionRow, shownRun, shownSelection, shownThumbs, type PageRun } from '../state/store';
import { usePage } from '../state/usePage';
import { cardColor } from '../viz/colors';
import { runLabel, showToken } from '../viz/format';
import { useFlipList } from '../viz/motion';
import { BUCKET_NAMES } from './CardShares';
import { Shown, useKeptRead, useLastShown, useLasting } from './Fetched';
import { HeadNavigator, selectionLabel } from './HeadNavigator';
import { InspectorControls } from './InspectorControls';
import { MatchBadge } from './MatchBadge';
import { ReadingView } from './ReadingView';
import { ScaleLegend } from './ScaleLegend';
import { CountingPercent, TokenChip, usePointedToken } from './TokenChip';

/** The change from A to B in percentage points: "+12.3 points", "−0.4 points"; empty when either is missing. */
function change(a: number | null, b: number | null): string {
  if (a === null || b === null) return '';
  const points = (b - a) * 100;
  if (Math.abs(points) < 0.05) return 'no change';
  return `${points > 0 ? '+' : '−'}${Math.abs(points).toFixed(1)} points`;
}

/** Where a value from 0 to 1 sits along the picture's axis, as a CSS length. */
const along = (value: number) => `${Math.min(Math.max(value, 0), 1) * 100}%`;

/** One row of the A vs B picture: a navy dot at A's value and an ochre dot at B's, joined by a gray line. */
function Dumbbell({ a, b }: { readonly a: number | null; readonly b: number | null }) {
  return (
    <span className="dumbbell" aria-hidden="true">
      {a !== null && b !== null && (
        <span className="dumbbell-line" style={{ left: along(Math.min(a, b)), width: along(Math.abs(b - a)) }} />
      )}
      {a !== null && <span className="dumbbell-dot" data-which="a" style={{ left: along(a) }} />}
      {b !== null && <span className="dumbbell-dot" data-which="b" style={{ left: along(b) }} />}
    </span>
  );
}

/** A value in A's navy or B's ochre, counting to each new value, with its rank when it has one. */
function Value({ value, which, rank, missing }: { readonly value: number | null; readonly which: 'a' | 'b'; readonly rank?: number; readonly missing: string }) {
  return (
    <span className="compare-value" data-which={which}>
      {value === null ? (
        <span className="note">{missing}</span>
      ) : (
        <>
          <span className="value">
            <CountingPercent value={value} />
          </span>
          {rank !== undefined && <span className="rank"> rank {rank}</span>}
        </>
      )}
    </span>
  );
}

/** The picture's heading: which dot is which, and the axis from 0% to 100%. */
function DumbbellHead({ what }: { readonly what: string }) {
  return (
    <div className="compare-row compare-head" aria-hidden="true">
      <span className="compare-name">{what}</span>
      <span className="dumbbell-axis">
        <span>0%</span>
        <span>50%</span>
        <span>100%</span>
      </span>
      <span className="compare-value" data-which="a">
        <i className="key-dot" data-which="a" /> A
      </span>
      <span className="compare-value" data-which="b">
        <i className="key-dot" data-which="b" /> B
      </span>
      <span className="change" />
    </div>
  );
}

function CandidateLine({ row }: { readonly row: CandidateRow }) {
  const { pointed, handlers } = usePointedToken(row.id);
  const a = row.a?.p ?? null;
  const b = row.b?.p ?? null;
  return (
    <li
      className="compare-row"
      data-flip-key={row.id}
      data-pointed={pointed ? '' : undefined}
      aria-label={`${showToken(row.piece)}: A ${a === null ? '…' : `${(a * 100).toFixed(1)}%`}, B ${b === null ? '…' : `${(b * 100).toFixed(1)}%`}`}
      {...handlers}
    >
      <span className="compare-name">
        <TokenChip piece={row.piece} />
      </span>
      <Dumbbell a={a} b={b} />
      <Value value={a} which="a" rank={row.a?.rank} missing="…" />
      <Value value={b} which="b" rank={row.b?.rank} missing="…" />
      <span className="change">{change(a, b)}</span>
    </li>
  );
}

/** A percentage inside the takeaway sentence, in its prompt's color. */
function Said({ value, which }: { readonly value: number; readonly which: 'a' | 'b' }) {
  return (
    <span className="value" data-which={which}>
      <CountingPercent value={value} />
    </span>
  );
}

/** One sentence from the exact numbers: how the top guess changes from A to B, or what rises most when it stays the same. */
function Takeaway({ rows }: { readonly rows: readonly CandidateRow[] }) {
  const summary = takeaway(rows);
  if (summary === null) return null;
  const chip = (row: CandidateRow) => <TokenChip piece={row.piece} tokenId={row.id} />;
  let sentence: ReactNode;
  if (summary.kind === 'changed') {
    const { from, to } = summary;
    sentence = (
      <>
        The top guess changes from {chip(from)} <Said value={from.a?.p ?? 0} which="a" /> in A to {chip(to)} <Said value={to.b?.p ?? 0} which="b" /> in B, which A gave{' '}
        <Said value={to.a?.p ?? 0} which="a" />.
      </>
    );
  } else if (summary.riser === null) {
    const { top } = summary;
    sentence = (
      <>
        Both guess {chip(top)} first: <Said value={top.a?.p ?? 0} which="a" /> in A, <Said value={top.b?.p ?? 0} which="b" /> in B.
      </>
    );
  } else {
    const { top, riser } = summary;
    sentence = (
      <>
        Both guess {chip(top)} first (<Said value={top.a?.p ?? 0} which="a" /> in A, <Said value={top.b?.p ?? 0} which="b" /> in B); {chip(riser)} rises the most, from{' '}
        <Said value={riser.a?.p ?? 0} which="a" /> to <Said value={riser.b?.p ?? 0} which="b" />.
      </>
    );
  }
  return (
    <p className="takeaway" data-testid="takeaway">
      {sentence}
    </p>
  );
}

/** The tokens in either run's top 10, each with its exact probability and rank in both runs, never a zero for a missing one (DESIGN.md section 8). */
function CompareNextTokens({ a, b }: { readonly a: PageRun; readonly b: PageRun }) {
  const ids = useMemo(() => candidateUnion(a.result.next.top, b.result.next.top), [a, b]);
  const aEntry = usePage((state) => state.fetched.probabilities[probabilitiesKey(a.runId, ids)] ?? null);
  const bEntry = usePage((state) => state.fetched.probabilities[probabilitiesKey(b.runId, ids)] ?? null);
  const fresh = useMemo(
    () => (aEntry?.status === 'ready' && bEntry?.status === 'ready' ? candidateRows(ids, aEntry.result, bEntry.result) : null),
    [ids, aEntry, bEntry],
  );
  const { value: rows, stale } = useLastShown(fresh);
  const list = useRef<HTMLOListElement>(null);
  useFlipList(list, rows);
  const failed = aEntry?.status === 'failed' ? aEntry : bEntry?.status === 'failed' ? bEntry : null;
  if (failed !== null) return <Shown entry={failed} result={null} what="probabilities">{() => null}</Shown>;
  if (rows === null) return <p className="note">Getting both runs’ probabilities…</p>;
  return (
    <div className="compare" data-stale={stale ? '' : undefined}>
      <Takeaway rows={rows} />
      <h3 className="label">Next token in A and in B</h3>
      <DumbbellHead what="Token" />
      <ol className="compare-rows" data-testid="compare-next" ref={list}>
        {rows.map((row) => (
          <CandidateLine key={row.id} row={row} />
        ))}
      </ol>
      <p className="note">Every token in either prompt’s top 10, with its exact probability and rank in both; the line runs from A’s dot to B’s.</p>
    </div>
  );
}

/** How a row of the shares comparison reads: a card family by its card numbers, or the bucket. */
function partName(row: ShareRow): string {
  if (row.bucket !== null) return BUCKET_NAMES[row.bucket] ?? row.bucket;
  if (row.cardA !== null && row.cardB !== null) return row.cardA === row.cardB ? `card ${row.cardA}` : `card ${row.cardA} in A, card ${row.cardB} in B`;
  return row.cardA !== null ? `card ${row.cardA} in A` : `card ${row.cardB ?? '?'} in B`;
}

/** The color key of a shares row: a card family's color, or the bucket's. */
function partColor(row: ShareRow): string {
  if (row.key.startsWith('lineage:')) return cardColor(row.key.slice('lineage:'.length));
  if (row.bucket !== null) return `var(--share-${row.bucket})`;
  return 'var(--line-strong)';
}

function FocusName({ run, position }: { readonly run: PageRun; readonly position: number }) {
  const token = run.result.tokens[position];
  return <TokenChip piece={token?.piece ?? ''} tokenId={token?.id} position={position} />;
}

/** The shared head, each run's focus, the focus tokens' attention compared card by card through lineage, and both reading views (DESIGN.md section 8). */
function CompareAttention({ a, b }: { readonly a: PageRun; readonly b: PageRun }) {
  const selected = usePage((state) => state.inspector.selection);
  const selection = usePage(shownSelection);
  const previewingHeads = usePage((state) => state.inspector.previewSelection !== null);
  const selectHeads = usePage((state) => state.selectHeads);
  const previewHeads = usePage((state) => state.previewHeads);
  const setFocus = usePage((state) => state.setFocus);
  const previewFocus = usePage((state) => state.previewFocus);
  const focusA = usePage((state) => focusOf(state, 'A')?.position ?? 0);
  const focusB = usePage((state) => focusOf(state, 'B')?.position ?? 0);
  const chosen = usePage((state) => (focusOf(state, 'A')?.chosen ?? false) || (focusOf(state, 'B')?.chosen ?? false));
  const rowAEntry = usePage((state) => shownAttentionRow(state, 'A'));
  const rowBEntry = usePage((state) => shownAttentionRow(state, 'B'));
  const thumbsEntry = usePage((state) => shownThumbs(state, 'A'));
  const rowA = useKeptRead(rowAEntry, a.runId);
  const rowB = useKeptRead(rowBEntry, b.runId);
  const { result: thumbs } = useKeptRead(thumbsEntry, a.runId);
  const model = MODELS[a.identity.model];
  const fits = selectionProblem(selection, model.layers, model.heads) === null;
  const readyA = rowA.stale ? null : rowA.result;
  const readyB = rowB.stale ? null : rowB.result;
  const freshRows = useMemo(
    () => (readyA === null || readyB === null ? null : shareRows({ run: a, shares: runShares(readyA.row, a) }, { run: b, shares: runShares(readyB.row, b) })),
    [a, b, readyA, readyB],
  );
  const { value: rows, stale } = useLastShown(fits ? freshRows : null);
  const dimmed = useLasting(stale);
  const failed = rowAEntry?.status === 'failed' ? rowAEntry : rowBEntry?.status === 'failed' ? rowBEntry : null;
  const list = useRef<HTMLOListElement>(null);
  useFlipList(list, rows);

  return (
    <div className="attention" role="tabpanel" aria-label="Attention, A vs B">
      <div className="attention-head">
        <p className="focus-line">
          <span>
            Focus A <FocusName run={a} position={focusA} />, B <FocusName run={b} position={focusB} />
          </span>
          <span className="selection" data-testid="selection">
            {selectionLabel(selection)}
            {previewingHeads && ' (preview)'}
          </span>
          {dimmed && <span className="note">Updating…</span>}
        </p>
        {chosen && <p className="flag">A focus token was changed, so A and B may be showing the attention of different tokens.</p>}
      </div>

      <section className="attention-section" aria-labelledby="compare-shares-heading">
        <h3 className="label" id="compare-shares-heading">
          Shares of each focus token’s attention, by card
        </h3>
        {!fits ? (
          <p className="note">{`${model.label} has ${model.layers} layers of ${model.heads} heads; pick one of its heads.`}</p>
        ) : failed !== null || rows === null ? (
          <Shown entry={failed ?? rowAEntry ?? rowBEntry} result={null} what="attention">
            {() => null}
          </Shown>
        ) : (
          <>
            <DumbbellHead what="Part" />
            <ol className="compare-rows" data-testid="compare-shares" data-stale={dimmed ? '' : undefined} aria-busy={stale} ref={list}>
              {rows.map((row) => (
                <li key={row.key} className="compare-row" data-flip-key={row.key}>
                  <span className="compare-name">
                    <i className="share-key" style={{ background: partColor(row) } as CSSProperties} aria-hidden="true" />
                    {partName(row)} {row.match !== null && <MatchBadge match={row.match} />}
                  </span>
                  <Dumbbell a={row.a} b={row.b} />
                  <Value value={row.a} which="a" missing="not in A" />
                  <Value value={row.b} which="b" missing="not in B" />
                  <span className="change">{change(row.a, row.b)}</span>
                </li>
              ))}
            </ol>
          </>
        )}
      </section>

      <div className="compare-readings">
        {(['A', 'B'] as const).map((key) => {
          const run = key === 'A' ? a : b;
          const row = key === 'A' ? rowA : rowB;
          return (
            <section key={key} className="attention-section" aria-label={`Prompt ${key}'s text`}>
              <h3 className="label">
                Prompt {key}, focus <FocusName run={run} position={key === 'A' ? focusA : focusB} />
              </h3>
              <ReadingView
                run={run}
                row={fits ? row.result : null}
                stale={row.stale}
                focus={key === 'A' ? focusA : focusB}
                tint={key === 'A' ? 'a' : 'b'}
                onPreview={(position) => previewFocus(key, position)}
                onFocus={(position) => setFocus(key, position)}
              />
            </section>
          );
        })}
      </div>

      <section className="attention-section" aria-labelledby="compare-heads-heading">
        <h3 className="label" id="compare-heads-heading">
          Heads, shared by A and B
        </h3>
        <Shown entry={thumbsEntry} result={thumbs} what="head pictures">
          {(result) => <HeadNavigator thumbs={result} selection={selected} tint="a" onSelect={selectHeads} onPreview={previewHeads} />}
        </Shown>
        <p className="note">The pictures are A’s run. Point at a head to preview it in both prompts; click to keep it.</p>
        <ScaleLegend tints={['a', 'b']} />
      </section>
      <p className="note">Cards are compared through their lineage, never by position; an ambiguous card is not paired.</p>
    </div>
  );
}

/** A's and B's runs compared: next-token probabilities for the union of their top 10, and attention shares by card (DESIGN.md section 8). */
export function Compare() {
  const a = usePage((state) => shownRun(state, 'A'));
  const b = usePage((state) => shownRun(state, 'B'));
  const outdatedA = usePage((state) => isShownRunOutdated(state, 'A'));
  const outdatedB = usePage((state) => isShownRunOutdated(state, 'B'));
  const tab = usePage((state) => state.inspector.tab);
  const past = a?.past === true || b?.past === true;
  return (
    <section className="panel inspector-panel compare-panel" data-outdated={outdatedA || outdatedB} aria-labelledby="inspector">
      <div className="panel-head">
        <h2 id="inspector">Inspector</h2>
        <InspectorControls show="compare" />
      </div>
      {a === null || b === null ? (
        <p className="note">Run both prompts to compare them.</p>
      ) : a.identity.model !== b.identity.model ? (
        <p className="note">A and B were run with different models. Run both again to compare them.</p>
      ) : (
        <>
          <span className="inspecting" data-testid="inspecting">
            Comparing A · {runLabel(a, outdatedA)} with B · {runLabel(b, outdatedB)}
          </span>
          {(outdatedA || outdatedB) && <p className="flag">A prompt changed after its run. Run both to compare the prompts as they are now.</p>}
          {past && !(outdatedA || outdatedB) && <p className="flag">Past results: the GPU was reset after these runs. Run both to see them live.</p>}
          {tab === 'next' ? <CompareNextTokens a={a} b={b} /> : <CompareAttention a={a} b={b} />}
        </>
      )}
    </section>
  );
}

import { useMemo, useRef, type CSSProperties } from 'react';
import { selectionProblem } from '../engine/attention';
import { MODELS } from '../engine/models';
import { shareRows, type ShareRow } from '../state/compare';
import { focusOf, runShares, shownAttentionRow, shownSelection, shownThumbs, type PageRun } from '../state/store';
import { usePage } from '../state/usePage';
import { cardColor } from '../viz/colors';
import { changeInPoints, selectionLabel } from '../viz/format';
import { useFlipList } from '../viz/motion';
import { BUCKET_NAMES } from './CardShares';
import { Shown, useKeptRead, useLastShown, useLasting, useSteadyHeight } from './Fetched';
import { HeadNavigator } from './HeadNavigator';
import { MatchBadge } from './MatchBadge';
import { ReadingView } from './ReadingView';
import { ScaleLegend } from './ScaleLegend';
import { CountingPercent, TokenChip } from './TokenChip';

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
export function CompareAttention({
  a,
  b,
  outdated,
}: {
  readonly a: PageRun;
  readonly b: PageRun;
  /** Whether each prompt changed after its run: its own reading dims, and the shares, which use both, dim for either. */
  readonly outdated: Readonly<Record<'A' | 'B', boolean>>;
}) {
  const selected = usePage((state) => state.inspector.selection);
  const selection = usePage(shownSelection);
  const previewingHeads = usePage((state) => state.inspector.previewSelection !== null);
  const selectHeads = usePage((state) => state.selectHeads);
  const previewHeads = usePage((state) => state.previewHeads);
  const setFocus = usePage((state) => state.setFocus);
  const previewFocus = usePage((state) => state.previewFocus);
  const focusA = usePage((state) => focusOf(state, 'A')?.position ?? 0);
  const focusB = usePage((state) => focusOf(state, 'B')?.position ?? 0);
  const previewingFocus = usePage((state) => (focusOf(state, 'A')?.previewing ?? false) || (focusOf(state, 'B')?.previewing ?? false));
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
  const fresh = useMemo(
    () =>
      readyA === null || readyB === null
        ? null
        : {
            rows: shareRows({ run: a, shares: runShares(readyA.row, a) }, { run: b, shares: runShares(readyB.row, b) }),
            focusA: a.result.tokens[readyA.position],
            focusB: b.result.tokens[readyB.position],
            head: selectionLabel(readyA.selection).toLowerCase(),
          },
    [a, b, readyA, readyB],
  );
  const { value: shown, stale, fromBefore } = useLastShown(fits ? fresh : null, `${a.runId}|${b.runId}`);
  const rows = shown?.rows ?? null;
  const lasting = useLasting(stale);
  const failed = rowAEntry?.status === 'failed' ? rowAEntry : rowBEntry?.status === 'failed' ? rowBEntry : null;
  const dimmed = failed === null && (lasting || fromBefore);
  const list = useRef<HTMLOListElement>(null);
  const sharesSection = useRef<HTMLElement>(null);
  useSteadyHeight(sharesSection, previewingHeads || previewingFocus);
  useFlipList(list, rows);

  return (
    <div className="attention">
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

      <section className="attention-section" aria-labelledby="compare-shares-heading" ref={sharesSection}>
        <h3 className="label" id="compare-shares-heading">
          {shown === null || failed !== null || !fits ? (
            'Shares of each focus token’s attention, by card'
          ) : (
            <>
              Shares of A’s <TokenChip piece={shown.focusA?.piece ?? ''} tokenId={shown.focusA?.id} position={shown.focusA?.index} /> and B’s{' '}
              <TokenChip piece={shown.focusB?.piece ?? ''} tokenId={shown.focusB?.id} position={shown.focusB?.index} /> attention in {shown.head}, by card
            </>
          )}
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
            <ol
              className="compare-rows"
              data-testid="compare-shares"
              data-stale={dimmed ? '' : undefined}
              data-outdated={outdated.A || outdated.B ? '' : undefined}
              aria-busy={stale}
              ref={list}
            >
              {rows.map((row) => (
                <li key={row.key} className="compare-row" data-flip-key={row.key}>
                  <span className="compare-name">
                    <i className="share-key" style={{ background: partColor(row) } as CSSProperties} aria-hidden="true" />
                    {partName(row)} {row.match !== null && <MatchBadge match={row.match} />}
                  </span>
                  <Dumbbell a={row.a} b={row.b} />
                  <Value value={row.a} which="a" missing="not in A" />
                  <Value value={row.b} which="b" missing="not in B" />
                  <span className="change">{changeInPoints(row.a, row.b)}</span>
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
            <section key={key} className="attention-section" aria-label={`Prompt ${key}'s text`} data-outdated={outdated[key] ? '' : undefined}>
              <h3 className="label">
                Prompt {key}, focus <FocusName run={run} position={row.result?.position ?? (key === 'A' ? focusA : focusB)} />
                {fits && ` in ${selectionLabel(row.result?.selection ?? selection).toLowerCase()}`}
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

      <section className="attention-section" aria-labelledby="compare-heads-heading" data-outdated={outdated.A ? '' : undefined}>
        <h3 className="label" id="compare-heads-heading">
          Heads, shared by A and B
        </h3>
        <Shown entry={thumbsEntry} result={thumbs} what="head pictures">
          {(result) => <HeadNavigator thumbs={result} model={a.identity.model} selection={selected} tint="a" onSelect={selectHeads} onPreview={previewHeads} />}
        </Shown>
        <p className="note">The pictures are A’s run. Point at a head to preview it in both prompts; click to keep it.</p>
        <ScaleLegend tints={['a', 'b']} />
      </section>
      <p className="note">Cards are compared through their lineage, never by position; an ambiguous card is not paired.</p>
    </div>
  );
}

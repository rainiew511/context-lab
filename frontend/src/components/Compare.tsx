import { useMemo } from 'react';
import { selectionProblem } from '../engine/attention';
import { MODELS } from '../engine/models';
import { candidateRows, candidateUnion, shareRows, type ShareRow } from '../state/compare';
import { focusOf, isShownRunOutdated, probabilitiesKey, shownAttentionRow, shownRun, shownSelection, shownThumbs, type PageRun } from '../state/store';
import { usePage } from '../state/usePage';
import { percent, runNumber, showToken } from '../viz/format';
import { BUCKET_NAMES } from './CardShares';
import { Shown, useLatestReady } from './Fetched';
import { HeadNavigator, selectionLabel } from './HeadNavigator';
import { InspectorControls } from './InspectorControls';
import { MatchBadge } from './MatchBadge';
import { ReadingView } from './ReadingView';
import { ScaleLegend } from './ScaleLegend';

/** The change from A to B in percentage points: "+12.3 points", "−0.4 points"; empty when either is missing. */
function change(a: number | null, b: number | null): string {
  if (a === null || b === null) return '';
  const points = (b - a) * 100;
  if (Math.abs(points) < 0.05) return 'no change';
  return `${points > 0 ? '+' : '−'}${Math.abs(points).toFixed(1)} points`;
}

/** A share or probability as a small bar and its percentage; the bar's color tells A from B. */
function Value({ value, which, missing }: { readonly value: number | null; readonly which: 'a' | 'b'; readonly missing: string }) {
  if (value === null) return <span className="note">{missing}</span>;
  return (
    <span className="compare-value">
      <span className="compare-bar" data-which={which} aria-hidden="true">
        <span style={{ width: `${Math.max(value * 100, 0.3)}%` }} />
      </span>
      <span className="value">{percent(value)}</span>
    </span>
  );
}

/** The tokens in either run's top 10, each with its exact probability and rank in both runs, never a zero for a missing one (DESIGN.md section 8). */
function CompareNextTokens({ a, b }: { readonly a: PageRun; readonly b: PageRun }) {
  const ids = useMemo(() => candidateUnion(a.result.next.top, b.result.next.top), [a, b]);
  const aEntry = usePage((state) => state.fetched.probabilities[probabilitiesKey(a.runId, ids)] ?? null);
  const bEntry = usePage((state) => state.fetched.probabilities[probabilitiesKey(b.runId, ids)] ?? null);
  const failed = aEntry?.status === 'failed' ? aEntry : bEntry?.status === 'failed' ? bEntry : null;
  if (failed !== null) return <Shown entry={failed} result={null} what="probabilities">{() => null}</Shown>;
  if (aEntry?.status !== 'ready' || bEntry?.status !== 'ready') return <p className="note">Getting both runs’ probabilities…</p>;
  const rows = candidateRows(ids, aEntry.result, bEntry.result);
  return (
    <div className="compare">
      <h3 className="label">Next token in A and in B</h3>
      <p className="note">Every token in either prompt’s top 10, with its exact probability and rank in both.</p>
      <table className="compare-table" data-testid="compare-next">
        <thead>
          <tr>
            <th scope="col">Token</th>
            <th scope="col">A</th>
            <th scope="col">B</th>
            <th scope="col">A to B</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => (
            <tr key={row.id}>
              <th scope="row" className="token-text">
                {showToken(row.piece)}
              </th>
              <td>
                <Value value={row.a?.p ?? null} which="a" missing="…" />{' '}
                <span className="rank">rank {row.a?.rank}</span>
              </td>
              <td>
                <Value value={row.b?.p ?? null} which="b" missing="…" />{' '}
                <span className="rank">rank {row.b?.rank}</span>
              </td>
              <td className="change">{change(row.a?.p ?? null, row.b?.p ?? null)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** How a row of the shares comparison reads: a card family by its card numbers, or the bucket. */
function partName(row: ShareRow): string {
  if (row.bucket !== null) return BUCKET_NAMES[row.bucket] ?? row.bucket;
  if (row.cardA !== null && row.cardB !== null) return row.cardA === row.cardB ? `card ${row.cardA}` : `card ${row.cardA} in A, card ${row.cardB} in B`;
  return row.cardA !== null ? `card ${row.cardA} in A` : `card ${row.cardB ?? '?'} in B`;
}

function FocusName({ run, position }: { readonly run: PageRun; readonly position: number }) {
  return <strong className="token-text">{`“${showToken(run.result.tokens[position]?.piece ?? '')}” #${position}`}</strong>;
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
  const rowA = useLatestReady(rowAEntry, a.runId);
  const rowB = useLatestReady(rowBEntry, b.runId);
  const thumbs = useLatestReady(thumbsEntry, a.runId);
  const model = MODELS[a.identity.model];
  const fits = selectionProblem(selection, model.layers, model.heads) === null;
  const rows = useMemo(
    () => (rowA === null || rowB === null ? null : shareRows({ run: a, shares: rowA.shares }, { run: b, shares: rowB.shares })),
    [a, b, rowA, rowB],
  );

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
        </p>
        {chosen && <p className="flag">A focus token was changed, so A and B may be showing the attention of different tokens.</p>}
      </div>

      <div className="attention-grid">
        <section className="attention-section" aria-labelledby="compare-heads-heading">
          <h3 className="label" id="compare-heads-heading">
            Heads, shared by A and B
          </h3>
          <Shown entry={thumbsEntry} result={thumbs} what="head pictures">
            {(result) => <HeadNavigator thumbs={result} selection={selected} onSelect={selectHeads} onPreview={previewHeads} />}
          </Shown>
          <p className="note">The pictures are A’s run. Point at a head to preview it in both prompts; click to keep it.</p>
          <ScaleLegend />
        </section>

        <section className="attention-section" aria-labelledby="compare-shares-heading">
          <h3 className="label" id="compare-shares-heading">
            Shares of each focus token’s attention, by card
          </h3>
          {!fits ? (
            <p className="note">{`${model.label} has ${model.layers} layers of ${model.heads} heads; pick one of its heads.`}</p>
          ) : rows === null ? (
            <Shown entry={rowAEntry?.status === 'failed' ? rowAEntry : rowBEntry} result={null} what="attention">
              {() => null}
            </Shown>
          ) : (
            <table className="compare-table" data-testid="compare-shares">
              <thead>
                <tr>
                  <th scope="col">Part</th>
                  <th scope="col">A</th>
                  <th scope="col">B</th>
                  <th scope="col">A to B</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((row) => (
                  <tr key={row.key}>
                    <th scope="row">
                      {partName(row)} {row.match !== null && <MatchBadge match={row.match} />}
                    </th>
                    <td>
                      <Value value={row.a} which="a" missing="not in A" />
                    </td>
                    <td>
                      <Value value={row.b} which="b" missing="not in B" />
                    </td>
                    <td className="change">{change(row.a, row.b)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </section>
      </div>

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
              row={fits ? (row?.row ?? null) : null}
              focus={key === 'A' ? focusA : focusB}
              onPreview={(position) => previewFocus(key, position)}
              onFocus={(position) => setFocus(key, position)}
            />
          </section>
        );
      })}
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
  const state = (outdated: boolean) => (outdated ? 'outdated' : 'current');
  return (
    <section className="panel inspector-panel" aria-labelledby="inspector">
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
            Comparing A · run {runNumber(a.runId)} · {state(outdatedA)} with B · run {runNumber(b.runId)} · {state(outdatedB)}
          </span>
          {(outdatedA || outdatedB) && <p className="flag">A prompt changed after its run. Run both to compare the prompts as they are now.</p>}
          {tab === 'next' ? <CompareNextTokens a={a} b={b} /> : <CompareAttention a={a} b={b} />}
        </>
      )}
    </section>
  );
}

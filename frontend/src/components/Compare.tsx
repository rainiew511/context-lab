import { selectionProblem } from '../engine/attention';
import { MODELS } from '../engine/models';
import { focusOf, shownAttentionRow, shownSelection, shownThumbs, type PageRun } from '../state/store';
import { usePage } from '../state/usePage';
import { selectionLabel } from '../viz/format';
import { Shown, useKeptRead, useLasting } from './Fetched';
import { HeadNavigator } from './HeadNavigator';
import { LensChart, useLensColumn, useLensLanes } from './Lens';
import { ReadingView } from './ReadingView';
import { ScaleLegend } from './ScaleLegend';
import { TokenChip } from './TokenChip';
import { SwitchEffects, useHeadSwitching } from './Switches';

function FocusName({ run, position }: { readonly run: PageRun; readonly position: number }) {
  const token = run.result.tokens[position];
  return <TokenChip piece={token?.piece ?? ''} tokenId={token?.id} position={position} />;
}

/** The shared head, each run's focus, both reading views side by side and the shared head's pictures (DESIGN.md section 8). */
export function CompareAttention({
  a,
  b,
  outdated,
}: {
  readonly a: PageRun;
  readonly b: PageRun;
  /** Whether each prompt changed after its run: its own reading dims. */
  readonly outdated: Readonly<Record<'A' | 'B', boolean>>;
}) {
  const selected = usePage((state) => state.inspector.selection);
  const selection = usePage(shownSelection);
  const previewingHeads = usePage((state) => state.inspector.previewSelection !== null);
  const selectHeads = usePage((state) => state.selectHeads);
  const previewHeads = usePage((state) => state.previewHeads);
  const headSwitching = useHeadSwitching();
  const lensLanes = useLensLanes(['A', 'B']);
  const lensColumn = useLensColumn(lensLanes, MODELS[a.identity.model].layers);
  const switchedOff = a.identity.switchedOff;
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
  const updating = useLasting(rowA.stale || rowB.stale);
  const model = MODELS[a.identity.model];
  const fits = selectionProblem(selection, model.layers, model.heads) === null;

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
          {updating && <span className="note">Updating…</span>}
        </p>
        {chosen && <p className="flag">A focus token was changed, so A and B may be showing the attention of different tokens.</p>}
        {!fits && <p className="note">{`${model.label} has ${model.layers} layers of ${model.heads} heads; pick one of its heads.`}</p>}
      </div>

      <div className="compare-readings">
        {(['A', 'B'] as const).map((key) => {
          const run = key === 'A' ? a : b;
          const row = key === 'A' ? rowA : rowB;
          const entry = key === 'A' ? rowAEntry : rowBEntry;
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
              {fits && (
                <Shown entry={entry} result={row.result} what="attention">
                  {() => null}
                </Shown>
              )}
            </section>
          );
        })}
      </div>

      <section className="attention-section" aria-labelledby="compare-heads-heading" data-outdated={outdated.A ? '' : undefined}>
        <h3 className="label" id="compare-heads-heading">
          Heads, shared by A and B
        </h3>
        <SwitchEffects />
        <LensChart lanes={lensLanes} />
        <Shown entry={thumbsEntry} result={thumbs} what="head pictures">
          {(result) => (
            <HeadNavigator
              thumbs={result}
              model={a.identity.model}
              selection={selected}
              tint="a"
              onSelect={selectHeads}
              onPreview={previewHeads}
              switchedOff={switchedOff}
              beside={lensColumn}
              {...headSwitching}
            />
          )}
        </Shown>
        <p className="note">The pictures are A’s run. Point at a head to preview it in both prompts; {headSwitching.onSwitchHead === undefined ? 'click to keep it.' : 'click it to switch it off or on.'}</p>
        <ScaleLegend tints={['a', 'b']} />
      </section>
    </div>
  );
}

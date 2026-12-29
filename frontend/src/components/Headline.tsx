import { MODELS } from '../engine/models';
import { isEverythingOn } from '../engine/switches';
import { resultSentence, takeaway, type CandidateRow } from '../state/compare';
import { plainWord, switchedOffPhrase } from '../viz/format';
import { useComparison } from './comparison';
import { Shown, useLasting } from './Fetched';
import { mergeHandlers } from './handlers';
import { useHoverCard } from './HoverCard';
import { CountingPercent, usePointedToken } from './TokenChip';

/** A candidate inside the sentence, as a plain word; pointing at it lights up the same token everywhere on the page. */
function Word({ row }: { readonly row: CandidateRow }) {
  const { pointed, handlers } = usePointedToken(row.id);
  const card = useHoverCard();
  return (
    <strong className="said-word" data-pointed={pointed ? '' : undefined} {...mergeHandlers(handlers, card({ kind: 'candidate', tokenId: row.id, slot: null }))}>
      {plainWord(row.piece)}
    </strong>
  );
}

/**
 * The A vs B result in one sentence from the exact numbers, above the prompts (DESIGN.md sections 3 and 8). While new
 * numbers load it keeps its last ones, dimmed and marked updating: at once when they belong to earlier runs. After a
 * failed read, only the failure shows. It is dimmed while either prompt changed after its run, and under a note when
 * A's and B's generated tokens differ. With the weights in fewer bits, or parts of the model switched off, it starts by
 * saying so: "In 4 bits, with layer 11 off:".
 */
export function Headline() {
  const comparison = useComparison();
  const waiting = useLasting(comparison?.stale ?? false);
  const rows = comparison?.rows ?? null;
  const summary = rows === null ? null : takeaway(rows);
  if (comparison !== null && comparison.failed !== null) {
    return (
      <div className="headline-failed">
        <Shown entry={comparison.failed} result={null} what="chances to compare A and B">
          {() => null}
        </Shown>
      </div>
    );
  }
  if (comparison === null || summary === null) return null;
  const parts = resultSentence(summary);
  const switchedOff = comparison.a.identity.switchedOff;
  const off = switchedOff !== undefined && !isEverythingOn(switchedOff) ? `${switchedOffPhrase(switchedOff)} off` : null;
  const version = MODELS[comparison.a.identity.model];
  const bits = version.key === version.family ? null : `${version.bits} bits`;
  const condition = bits !== null && off !== null ? `In ${bits}, with ${off}: ` : bits !== null ? `In ${bits}: ` : off !== null ? `With ${off}: ` : null;
  const outdated = comparison.outdatedA || comparison.outdatedB;
  const updating = comparison.fromBefore || waiting;
  return (
    <div className="headline-block">
      <p
        className="headline"
        data-testid="headline"
        data-outdated={outdated || comparison.mismatch !== null ? '' : undefined}
        data-stale={updating ? '' : undefined}
        aria-busy={comparison.stale}
      >
        {condition !== null && <span className="headline-off">{condition}</span>}
        {parts.map((part, index) =>
          part.kind === 'text' ? (
            part.text
          ) : part.kind === 'token' ? (
            <Word key={index} row={part.row} />
          ) : (
            <span key={index} className="value" data-which={part.which}>
              <CountingPercent value={part.value} />
            </span>
          ),
        )}
        {updating && <span className="headline-updating"> Updating…</span>}
      </p>
      {comparison.mismatch !== null && (
        <p className="flag" data-testid="mismatch">
          {comparison.mismatch}
        </p>
      )}
    </div>
  );
}

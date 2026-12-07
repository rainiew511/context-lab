import { resultSentence, takeaway, type CandidateRow } from '../state/compare';
import { plainWord } from '../viz/format';
import { useComparison } from './comparison';
import { useLasting } from './Fetched';
import { mergeHandlers } from './handlers';
import { useHoverCard } from './HoverCard';
import { CountingPercent, usePointedToken } from './TokenChip';

/** A candidate inside the sentence, as a plain word; pointing at it lights up the same token everywhere on the page. */
function Word({ row }: { readonly row: CandidateRow }) {
  const { pointed, handlers } = usePointedToken(row.id);
  const card = useHoverCard();
  return (
    <strong className="said-word" data-pointed={pointed ? '' : undefined} {...mergeHandlers(handlers, card({ kind: 'candidate', tokenId: row.id, runId: null }))}>
      {plainWord(row.piece)}
    </strong>
  );
}

/**
 * The A vs B result in one sentence from the exact numbers, above the prompts (DESIGN.md sections 3 and 8). It keeps
 * its last numbers, dimmed, while new ones load, and is dimmed while either prompt changed after its run.
 */
export function Headline() {
  const comparison = useComparison();
  const dimmed = useLasting(comparison?.stale ?? false);
  const rows = comparison?.rows ?? null;
  const summary = rows === null ? null : takeaway(rows);
  if (comparison === null || summary === null) return null;
  const parts = resultSentence(summary);
  const outdated = comparison.outdatedA || comparison.outdatedB;
  return (
    <p className="headline" data-testid="headline" data-outdated={outdated ? '' : undefined} data-stale={dimmed ? '' : undefined}>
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
    </p>
  );
}

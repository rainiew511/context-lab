import type { Correspondence } from '../state/store';

/** How each correspondence reads, and what it means (DESIGN.md section 8). */
const MATCH_LABELS: Readonly<Record<Correspondence, { readonly label: string; readonly meaning: string }>> = {
  matched: { label: 'matched', meaning: 'The same card, with the same text, is in the other prompt.' },
  edited: { label: 'edited', meaning: 'This card is in the other prompt with different text.' },
  'only-in-a': { label: 'only in A', meaning: 'Prompt B has no copy of this card.' },
  'only-in-b': { label: 'only in B', meaning: 'Prompt A has no copy of this card.' },
  ambiguous: { label: 'ambiguous', meaning: 'This card appears more than once in a prompt, so it is not matched.' },
};

/** A card's correspondence to the other prompt, as a small label with its meaning on hover. */
export function MatchBadge({ match }: { readonly match: Correspondence }) {
  return (
    <span className="match-badge" data-match={match} title={MATCH_LABELS[match].meaning}>
      {MATCH_LABELS[match].label}
    </span>
  );
}

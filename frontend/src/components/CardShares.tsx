import { useMemo } from 'react';
import type { BucketShare } from '../engine/attention';
import { shareNamer, type PageRun } from '../state/store';
import { cardColor } from '../viz/colors';
import { CountingPercent } from './TokenChip';

/** The bucket's color: a card's follows its lineage, the others come from the stylesheet. */
function bucketColor(share: BucketShare): string {
  return share.lineageId === undefined ? `var(--share-${share.bucket})` : cardColor(share.lineageId);
}

/** The focus token's attention added up by part of the prompt, from the exact row (DESIGN.md sections 5 and 9). */
export function CardShares({ shares, run }: { readonly shares: readonly BucketShare[]; readonly run: PageRun }) {
  const name = useMemo(() => shareNamer(run), [run]);
  return (
    <div className="shares">
      <div className="share-bar" aria-hidden="true">
        {shares.map((share) => (
          <span key={share.bucket} style={{ width: `${share.share * 100}%`, background: bucketColor(share) }} />
        ))}
      </div>
      <ul className="share-list" data-testid="card-shares">
        {shares.map((share) => (
          <li key={share.bucket} data-bucket={share.bucket.startsWith('card:') ? 'card' : share.bucket}>
            <i className="share-key" style={{ background: bucketColor(share) }} aria-hidden="true" />
            <span className="share-name">{name(share)}</span>
            <span className="share-value">
              <CountingPercent value={share.share} />
            </span>
          </li>
        ))}
      </ul>
    </div>
  );
}

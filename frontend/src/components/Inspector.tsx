import { useMemo, type CSSProperties } from 'react';
import type { PageToken } from '../engine/client';
import { isShownRunOutdated, shownRun, type PageRun, type SlotKey } from '../state/store';
import { usePage } from '../state/usePage';
import { cardColor } from '../viz/colors';
import { bits, percent, runNumber, showToken } from '../viz/format';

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

/** The most probable next tokens after the last prompt token, with bars and the entropy (DESIGN.md section 9). */
function NextTokens({ run }: { readonly run: PageRun }) {
  const next = run.result.next;
  const last = run.result.tokens[next.position];
  return (
    <div>
      <h3 className="label">After the last prompt token</h3>
      <p className="note">
        Position {next.position}, “{showToken(last?.piece ?? '')}” · entropy {bits(next.entropyBits)}
      </p>
      <ol className="bars" aria-label="Most probable next tokens" data-testid="next-tokens">
        {next.top.map((token) => (
          <li key={token.id} className="bar-row">
            <span className="bar-token">{showToken(token.piece)}</span>
            <span className="bar-track" aria-hidden="true">
              <span className="bar-fill" style={{ width: `${Math.max(token.p * 100, 0.3)}%` }} />
            </span>
            <span className="bar-value">{percent(token.p)}</span>
          </li>
        ))}
      </ol>
    </div>
  );
}

/** What the slot's run shows, named with its run and whether it is current (DESIGN.md sections 3 and 6). */
export function Inspector({ slotKey }: { readonly slotKey: SlotKey }) {
  const run = usePage((state) => shownRun(state, slotKey));
  const outdated = usePage((state) => isShownRunOutdated(state, slotKey));
  if (run === null) {
    return (
      <section className="panel" aria-labelledby="inspector">
        <h2 id="inspector">Next token</h2>
        <p className="note">Run the prompt to see its tokens and the most probable next tokens.</p>
      </section>
    );
  }
  const number = runNumber(run.runId);
  return (
    <section className="panel results" data-outdated={outdated} aria-labelledby="inspector">
      <div className="panel-head">
        <h2 id="inspector">Next token</h2>
        <span className="inspecting" data-testid="inspecting">
          Inspecting {slotKey} · run {number} · {outdated ? 'outdated' : 'current'}
        </span>
      </div>
      {outdated && <p className="flag">Outdated: the prompt changed after run {number}. Run to update.</p>}
      <TokenStrip run={run} />
      <NextTokens run={run} />
    </section>
  );
}

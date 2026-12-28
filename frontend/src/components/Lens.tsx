/**
 * The logit lens in the Attention tab (DESIGN.md section 14): what the model would guess if it stopped after each layer,
 * at the focus token. A chart above the head pictures shows one word's chance after each layer, and a column beside the
 * pictures shows each layer's top guess. While parts are switched off, the chart also shows the run with every switch
 * on as a dashed line, and a guess that differs from that run's is outlined.
 */

import { useRef } from 'react';
import type { LensResult } from '../engine/lens';
import type { TokenProbability } from '../engine/messages';
import { everythingOnLens, lensWord, shownLens, shownRun, type Fetched, type SlotKey } from '../state/store';
import { usePage } from '../state/usePage';
import { percent, plainWord } from '../viz/format';
import { useElementWidth } from '../viz/hooks';
import { useKeptRead, useLasting } from './Fetched';

/** How wide one prompt's guess is in the column beside the head pictures, in pixels. */
const GUESS_WIDTH = 124;
/** The space between the pictures and the column, in pixels. */
const COLUMN_GAP = 18;
/** The chart's drawing height and widest width, in pixels. */
const CHART_HEIGHT = 128;
const CHART_MAX_WIDTH = 560;

interface LensLane {
  readonly key: SlotKey;
  readonly entry: Fetched<LensResult> | null;
  /** The lens to show: the one for the focus token, or while it loads, the last one shown. */
  readonly lens: LensResult | null;
  readonly stale: boolean;
  /** The lens of the run with every switch on, while parts are switched off. */
  readonly everythingOn: LensResult | null;
}

function useLensLane(key: SlotKey): LensLane {
  const runId = usePage((state) => shownRun(state, key)?.runId ?? '');
  const entry = usePage((state) => shownLens(state, key));
  const twin = usePage((state) => everythingOnLens(state, key));
  const { result, stale } = useKeptRead(entry, runId);
  return { key, entry, lens: result, stale, everythingOn: twin?.status === 'ready' ? twin.result : null };
}

/** The lanes of the prompts shown: A and B in A vs B, else the one inspected. */
export function useLensLanes(keys: readonly SlotKey[]): readonly LensLane[] {
  const a = useLensLane('A');
  const b = useLensLane('B');
  return keys.map((key) => (key === 'A' ? a : b));
}

const rowName = (row: number) => (row === 0 ? 'start' : String(row - 1));

/** The guess as it reads on the page: the word and its chance. */
const guessText = (guess: TokenProbability | undefined) => (guess === undefined ? '' : `${plainWord(guess.piece)} ${percent(guess.p)}`);

/** One word's chance after each layer, a line per prompt, above the head pictures. */
export function LensChart({ lanes }: { readonly lanes: readonly LensLane[] }) {
  const figure = useRef<HTMLElement>(null);
  const width = Math.min(useElementWidth(figure), CHART_MAX_WIDTH);
  const wordId = usePage((state) => lensWord(state, lanes[0]?.key ?? 'A')?.id ?? null);
  const wordPiece = usePage((state) => lensWord(state, lanes[0]?.key ?? 'A')?.piece ?? null);
  const word = wordId === null || wordPiece === null ? null : { id: wordId, piece: wordPiece };
  const stale = useLasting(lanes.some((lane) => lane.stale));
  const shown = lanes.filter((lane): lane is LensLane & { readonly lens: LensResult } => lane.lens !== null);
  const failed = lanes.map((lane) => lane.entry).find((entry) => entry?.status === 'failed');
  const switchedOff = lanes.some((lane) => lane.everythingOn !== null);
  const rows = shown[0]?.lens.rows.length ?? 0;
  const left = 36;
  const right = 10;
  const top = 8;
  const bottom = 20;
  const x = (row: number) => left + (row / Math.max(rows - 1, 1)) * (width - left - right);
  const y = (p: number) => top + (1 - p) * (CHART_HEIGHT - top - bottom);
  const every = rows > 16 ? 4 : width < 380 ? 2 : 1;
  const chances = (lens: LensResult | null) => (word === null ? null : (lens?.tokens.find((token) => token.id === word.id)?.p ?? null));
  return (
    <figure className="lens-chart" ref={figure} data-stale={stale ? '' : undefined} data-testid="lens-chart">
      <figcaption>
        {word === null ? 'The logit lens' : <>Chance of <strong>{plainWord(word.piece)}</strong></>} if the model stopped after each layer, at the focus token
        <span className="note" style={{ visibility: switchedOff ? 'visible' : 'hidden' }}>
          {' '}
          · dashed: with everything on
        </span>
      </figcaption>
      {failed?.status === 'failed' && shown.length === 0 ? (
        <p className="note lens-note">{failed.code === 'recorded-only' || failed.code === 'past-result' ? failed.message : `Couldn’t get the logit lens: ${failed.message}`}</p>
      ) : shown.length === 0 || width === 0 ? (
        <p className="note lens-note">Getting the logit lens…</p>
      ) : (
        <svg width={width} height={CHART_HEIGHT} role="img" aria-label={`Chance of ${word === null ? 'the word' : plainWord(word.piece)} after each layer`}>
          {[0, 0.5, 1].map((p) => (
            <g key={p}>
              <line className="lens-grid" x1={left} x2={width - right} y1={y(p)} y2={y(p)} />
              <text className="lens-axis" x={left - 6} y={y(p) + 3} textAnchor="end">
                {p * 100}%
              </text>
            </g>
          ))}
          {Array.from({ length: rows }, (_, row) =>
            row === 0 || row === rows - 1 || (row > 1 && (row - 1) % every === 0) || (every === 1 && row === 1) ? (
              <text key={row} className="lens-axis" x={x(row)} y={CHART_HEIGHT - 5} textAnchor="middle">
                {rowName(row)}
              </text>
            ) : null,
          )}
          {shown.map((lane) => {
            const values = chances(lane.lens);
            const before = chances(lane.everythingOn);
            return (
              <g key={lane.key} data-slot={lane.key}>
                {before !== null && <polyline className="lens-line lens-before" points={before.map((p, row) => `${x(row)},${y(p)}`).join(' ')} />}
                {values !== null && (
                  <>
                    <polyline className="lens-line" points={values.map((p, row) => `${x(row)},${y(p)}`).join(' ')} />
                    {values.map((p, row) => (
                      <circle key={row} className="lens-dot" cx={x(row)} cy={y(p)} r={2.2} />
                    ))}
                  </>
                )}
              </g>
            );
          })}
        </svg>
      )}
    </figure>
  );
}

/** Each prompt's top guess after one layer, outlined when it differs from the run with every switch on. */
function LayerGuesses({ lanes, layer }: { readonly lanes: readonly LensLane[]; readonly layer: number }) {
  return (
    <span className="lens-guesses" data-count={lanes.length} data-testid={`lens-layer-${layer}`}>
      {lanes.map((lane) => {
        const guess = lane.lens?.rows[layer + 1]?.top[0];
        const before = lane.everythingOn?.rows[layer + 1]?.top[0];
        const changed = before !== undefined && guess !== undefined && guessText(before) !== guessText(guess);
        return (
          <span
            key={lane.key}
            className="lens-guess"
            data-slot={lane.key}
            data-changed={changed ? '' : undefined}
            title={changed ? `With everything on: ${guessText(before)}` : undefined}
          >
            {guess !== undefined && (
              <>
                <span className="lens-word">{plainWord(guess.piece)}</span>
                <span className="lens-p">{percent(guess.p)}</span>
              </>
            )}
          </span>
        );
      })}
    </span>
  );
}

/** The heading of the column of guesses: what it shows, and in A vs B, whose guess is whose; one prompt's column has room for less. */
function GuessesHeading({ lanes }: { readonly lanes: readonly LensLane[] }) {
  return (
    <span className="lens-heading" title="Each layer’s top guess, if the model stopped after it">
      {lanes.length > 1 ? 'Top guess after the layer' : 'Top guess'}
      {lanes.length > 1 && (
        <>
          {': '}
          {lanes.map((lane, index) => (
            <span key={lane.key} data-slot={lane.key}>
              {index > 0 && ' · '}
              {lane.key}
            </span>
          ))}
        </>
      )}
    </span>
  );
}

/** The column of guesses for the head pictures: beside each layer's row when it fits, else a list below the pictures. */
export function useLensColumn(lanes: readonly LensLane[], layers: number) {
  const stale = useLasting(lanes.some((lane) => lane.stale));
  if (lanes.every((lane) => lane.lens === null)) return undefined;
  return {
    width: COLUMN_GAP + lanes.length * GUESS_WIDTH + (lanes.length - 1) * 12,
    heading: <GuessesHeading lanes={lanes} />,
    layer: (layer: number) => <LayerGuesses lanes={lanes} layer={layer} />,
    stale,
    below: (
      <div className="lens-list" data-stale={stale ? '' : undefined} data-testid="lens-list">
        <GuessesHeading lanes={lanes} />
        {Array.from({ length: layers }, (_, layer) => (
          <div key={layer} className="lens-list-row">
            <span className="lens-layer">{layer}</span>
            <LayerGuesses lanes={lanes} layer={layer} />
          </div>
        ))}
      </div>
    ),
  };
}

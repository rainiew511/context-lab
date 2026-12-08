/** Number and token formatting for display, after the demo's (DESIGN.md section 12). */

import type { HeadSelection } from '../engine/attention';
import type { AnalyzedToken } from '../engine/messages';
import { recordedDate } from '../examples/recording';

/** A probability as a percentage with one decimal: 100%, 65.9%, 0.3%, <0.1% or 0%. */
export function percent(probability: number): string {
  if (Number.isNaN(probability)) return '–';
  const value = probability * 100;
  if (value >= 99.95) return '100%';
  if (value >= 0.1) return `${value.toFixed(1)}%`;
  if (value > 0) return '<0.1%';
  return '0%';
}

const VISIBLE_WHITESPACE: Readonly<Record<string, string>> = { ' ': '·', '\n': '⏎', '\t': '⇥', '\r': '␍' };

/**
 * A token's text with its whitespace visible: a space as ·, a newline as ⏎, a tab as ⇥, a carriage return as ␍.
 * Bytes shown in hex, like ⟨E6 97⟩, stay as they are.
 */
export function showToken(piece: string): string {
  return piece.replace(/⟨[0-9A-F ]+⟩|[ \n\t\r]/g, (match) => VISIBLE_WHITESPACE[match] ?? match);
}

/**
 * A token written as a plain word inside a sentence (DESIGN.md section 3): without the spaces around it, in quotes when
 * it doesn't start with a letter or digit, and named when it is only whitespace. plainWord(' Rome') is "Rome", while
 * chips keep "·Rome".
 */
export function plainWord(piece: string): string {
  const trimmed = piece.trim();
  if (trimmed === '') {
    const lineBreaks = piece.split('\n').length - 1;
    if (lineBreaks > 0) return lineBreaks === 1 ? 'a line break' : 'a blank line';
    return piece.includes('\t') ? 'a tab' : 'a space';
  }
  return /^[\p{L}\p{N}]/u.test(trimmed) ? trimmed : `“${trimmed}”`;
}

/**
 * What the hover card tells about a prompt token (DESIGN.md section 3): its ID, position, the characters it covers
 * and the part it belongs to, "ID 10598 · position 15 · characters 56 to 61 · card 1".
 */
export function describeToken(token: AnalyzedToken, cardNumber: ReadonlyMap<string, number>): string {
  const parts = [`ID ${token.id}`, `position ${token.index}`];
  if (token.start !== null && token.end !== null) parts.push(`characters ${token.start} to ${token.end}`);
  if (token.bucket === 'special') parts.push('start token');
  else if (token.bucket.startsWith('card:')) parts.push(`card ${cardNumber.get(token.bucket.slice(5)) ?? '?'}`);
  else parts.push(token.bucket);
  if (token.typedAsText) parts.push('special token typed as text');
  return parts.join(' · ');
}

/** The change from A to B in percentage points: "+12.3 points", "−0.4 points", "no change"; empty when either is missing. */
export function changeInPoints(a: number | null, b: number | null): string {
  if (a === null || b === null) return '';
  const points = (b - a) * 100;
  if (Math.abs(points) < 0.05) return 'no change';
  return `${points > 0 ? '+' : '−'}${Math.abs(points).toFixed(1)} points`;
}

/** How a head reads: "Layer 8, head 5". */
export function selectionLabel(selection: HeadSelection): string {
  return `Layer ${selection.layer}, head ${selection.head}`;
}

/** A file size in decimal units: 498 MB, 1.2 GB. */
export function fileSize(bytes: number): string {
  return bytes >= 1e9 ? `${(bytes / 1e9).toFixed(1)} GB` : `${Math.round(bytes / 1e6)} MB`;
}

export function bits(value: number): string {
  return `${value.toFixed(2)} bits`;
}

/**
 * How many equally likely tokens an entropy in bits is as unsure as, for "a fair pick among about 24 tokens"
 * (DESIGN.md section 3): one decimal below 10, else a whole number.
 */
export function fairPick(entropyBits: number): string {
  const count = 2 ** entropyBits;
  return count < 10 ? count.toFixed(1) : String(Math.round(count));
}

/** The number in an engine run ID such as r_12, for "run 12". */
export function runNumber(runId: string): string {
  return runId.replace(/^r_/, '');
}

/** A run as its label needs it: its ID, and whether it is a recording or a past result. */
interface LabeledRun {
  readonly runId: string;
  readonly recorded?: { readonly on: string };
  readonly past?: true;
}

/** Whether a run is current, outdated, a past result or not live. */
function runState(run: LabeledRun, outdated: boolean): string {
  return outdated ? 'outdated' : run.recorded !== undefined ? 'not live' : run.past === true ? 'past result' : 'current';
}

/** How a run is named on screen: "run 3 · current", "run 3 · past result" or "recorded on 4 December 2026 · not live" (DESIGN.md section 13). */
export function runLabel(run: LabeledRun, outdated: boolean): string {
  const state = runState(run, outdated);
  return run.recorded === undefined ? `run ${runNumber(run.runId)} · ${state}` : `recorded on ${recordedDate(run.recorded.on)} · ${state}`;
}

/**
 * How A's and B's runs are named together: "runs 3 and 4 · current" or "recorded on 4 December 2026 · not live" when
 * they agree, otherwise each on its own: "A run 3 · current, B run 4 · outdated" (DESIGN.md section 3).
 */
export function pairLabel(a: LabeledRun, outdatedA: boolean, b: LabeledRun, outdatedB: boolean): string {
  const state = runState(a, outdatedA);
  if (state === runState(b, outdatedB)) {
    if (a.recorded === undefined && b.recorded === undefined) {
      return `runs ${runNumber(a.runId)} and ${runNumber(b.runId)} · ${state === 'past result' ? 'past results' : state}`;
    }
    if (a.recorded !== undefined && b.recorded !== undefined && a.recorded.on === b.recorded.on) return `recorded on ${recordedDate(a.recorded.on)} · ${state}`;
  }
  return `A ${runLabel(a, outdatedA)}, B ${runLabel(b, outdatedB)}`;
}

/** Writes whitespace with \n, \t, \r and \\ escapes, so a joiner can be shown and typed in one line. */
export function escapeWhitespace(text: string): string {
  return text.replace(/\\/g, '\\\\').replace(/\n/g, '\\n').replace(/\t/g, '\\t').replace(/\r/g, '\\r');
}

/** Reads back what escapeWhitespace wrote. */
export function unescapeWhitespace(typed: string): string {
  return typed.replace(/\\([\\ntr])/g, (_, character: string) => ({ '\\': '\\', n: '\n', t: '\t', r: '\r' })[character] ?? character);
}

/** Number and token formatting for display, after the demo's (DESIGN.md section 12). */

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

/** A file size in decimal units: 498 MB, 1.2 GB. */
export function fileSize(bytes: number): string {
  return bytes >= 1e9 ? `${(bytes / 1e9).toFixed(1)} GB` : `${Math.round(bytes / 1e6)} MB`;
}

export function bits(value: number): string {
  return `${value.toFixed(2)} bits`;
}

/** The number in an engine run ID such as r_12, for "run 12". */
export function runNumber(runId: string): string {
  return runId.replace(/^r_/, '');
}

/** How a run is named on screen: "run 3 · current", "run 3 · past result" or "recorded on 4 December 2026 · not live" (DESIGN.md section 13). */
export function runLabel(run: { readonly runId: string; readonly recorded?: { readonly on: string }; readonly past?: true }, outdated: boolean): string {
  const state = outdated ? 'outdated' : run.recorded !== undefined ? 'not live' : run.past === true ? 'past result' : 'current';
  return run.recorded === undefined ? `run ${runNumber(run.runId)} · ${state}` : `recorded on ${recordedDate(run.recorded.on)} · ${state}`;
}

/** Writes whitespace with \n, \t, \r and \\ escapes, so a joiner can be shown and typed in one line. */
export function escapeWhitespace(text: string): string {
  return text.replace(/\\/g, '\\\\').replace(/\n/g, '\\n').replace(/\t/g, '\\t').replace(/\r/g, '\\r');
}

/** Reads back what escapeWhitespace wrote. */
export function unescapeWhitespace(typed: string): string {
  return typed.replace(/\\([\\ntr])/g, (_, character: string) => ({ '\\': '\\', n: '\n', t: '\t', r: '\r' })[character] ?? character);
}

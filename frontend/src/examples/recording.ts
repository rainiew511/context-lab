/** Recorded results of the examples, made by running this page on WebGPU (DESIGN.md section 13). */

import type { AnalyzeResult, ProbabilitiesResult } from '../engine/messages';
import type { ModelKey } from '../engine/models';
import type { Segment } from '../engine/ownership';
import type { ExampleId } from './examples';

export interface RecordedRun {
  readonly result: AnalyzeResult;
  readonly segments: readonly Segment[];
  /** The position the rows are for: the last prompt token. */
  readonly position: number;
  /** Every head's attention row at that position, [layer][head][column]. */
  readonly rows: ReadonlyArray<ReadonlyArray<readonly number[]>>;
  /** The starting head's full matrix, row by row. */
  readonly matrix: { readonly layer: number; readonly head: number; readonly values: readonly number[] };
  /** Small head pictures as the engine draws them, the bytes in base64. */
  readonly thumbs: { readonly layers: number; readonly heads: number; readonly size: number; readonly data: string };
}

export interface Recording {
  readonly example: ExampleId;
  readonly model: ModelKey;
  /** The model file the recording ran; the page shows a recording only for the file it loads. */
  readonly fileSha256: string;
  /** The day it was recorded, as YYYY-MM-DD. */
  readonly recordedOn: string;
  readonly runs: { readonly A: RecordedRun; readonly B: RecordedRun };
  /** Both runs' probabilities for the candidates in either run's top list (DESIGN.md section 8). */
  readonly union: { readonly ids: readonly number[]; readonly A: ProbabilitiesResult; readonly B: ProbabilitiesResult };
}

/** Where a recording is published, relative to the page. */
export function recordingPath(model: ModelKey, example: ExampleId): string {
  return `examples/${model}/${example}.json`;
}

/** The SHA-256 of a prompt's UTF-8 bytes, in hex, as the engine records it in a run's identity. */
export async function promptSha256(prompt: string): Promise<string> {
  const digest = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(prompt));
  return Array.from(new Uint8Array(digest), (byte) => byte.toString(16).padStart(2, '0')).join('');
}

/** True when the recording was made from exactly these prompts, checked by their SHA-256. */
export async function recordingMatches(recording: Recording, prompts: { readonly A: string; readonly B: string }): Promise<boolean> {
  const [a, b] = await Promise.all([promptSha256(prompts.A), promptSha256(prompts.B)]);
  return recording.runs.A.result.identity.promptSha256 === a && recording.runs.B.result.identity.promptSha256 === b;
}

export function decodeBase64(text: string): Uint8Array {
  const binary = atob(text);
  return Uint8Array.from(binary, (character) => character.charCodeAt(0));
}

/** A date like 2026-12-04 as "4 December 2026". */
export function recordedDate(day: string): string {
  const [year, month, date] = day.split('-').map(Number);
  if (year === undefined || month === undefined || date === undefined) return day;
  return new Date(Date.UTC(year, month - 1, date)).toLocaleDateString('en-GB', { day: 'numeric', month: 'long', year: 'numeric', timeZone: 'UTC' });
}

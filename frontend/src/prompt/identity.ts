/** Run identity, the outdated check, and how a slot treats an arriving result (DESIGN.md section 6). */

import type { ModelEntry, ModelKey } from '../engine/models';
import { EVERYTHING_ON, sameSwitchedOff, type SwitchedOff } from '../engine/switches';

/** What a run computes; the same identity gives the same numbers within the model's tolerance. */
export interface PromptIdentity {
  readonly model: ModelKey;
  readonly fileSha256: string;
  readonly startTokenIds: readonly number[];
  /** The exact prompt text; the engine records its SHA-256. */
  readonly prompt: string;
  readonly continuationIds: readonly number[];
  /** The parts of the model switched off (DESIGN.md section 14). */
  readonly switchedOff: SwitchedOff;
}

/** What a slot's request carried when it was sent. */
export interface SentRequest {
  /** The page's request number, increasing per page. */
  readonly id: number;
  readonly lifecycle: string;
  readonly revision: number;
}

/** A slot as the rules see it: its lifetime, its edit count and its latest request of one kind. */
export interface SlotClock {
  readonly lifecycleId: string;
  readonly revision: number;
  readonly latestRequestId: number;
}

/**
 * - discard: the slot was removed or re-created since the request was sent
 * - history: a newer request of the same kind was sent; kept as a snapshot, never shown as the slot's result
 * - outdated: the slot was edited since; shown as the slot's result, and the identity check decides the label
 * - current: becomes the slot's current run
 */
export type Acceptance = 'discard' | 'history' | 'outdated' | 'current';

export function identityOf(model: ModelEntry, prompt: string, continuationIds: readonly number[], switchedOff: SwitchedOff = EVERYTHING_ON): PromptIdentity {
  return { model: model.key, fileSha256: model.fileSha256, startTokenIds: model.startTokenIds, prompt, continuationIds, switchedOff };
}

function sameNumbers(first: readonly number[], second: readonly number[]): boolean {
  return first.length === second.length && first.every((value, index) => value === second[index]);
}

export function sameIdentity(first: PromptIdentity, second: PromptIdentity): boolean {
  return (
    first.model === second.model &&
    first.fileSha256 === second.fileSha256 &&
    first.prompt === second.prompt &&
    sameNumbers(first.startTokenIds, second.startTokenIds) &&
    sameNumbers(first.continuationIds, second.continuationIds) &&
    sameSwitchedOff(first.switchedOff, second.switchedOff)
  );
}

/** A result is outdated when the slot's current identity differs from its run's; undoing back makes it current again. */
export function isOutdated(current: PromptIdentity, run: PromptIdentity): boolean {
  return !sameIdentity(current, run);
}

/** How a slot treats an arriving result, by the rules of DESIGN.md section 6, checked in this order. */
export function acceptResult(slot: SlotClock, request: SentRequest): Acceptance {
  if (request.lifecycle !== slot.lifecycleId) return 'discard';
  if (request.id < slot.latestRequestId) return 'history';
  if (request.revision !== slot.revision) return 'outdated';
  return 'current';
}

/** A generated token is applied only if the slot's lifecycle and revision still match, never to an edited prompt (DESIGN.md section 6). */
export function acceptGenerated(slot: Pick<SlotClock, 'lifecycleId' | 'revision'>, request: SentRequest): boolean {
  return request.lifecycle === slot.lifecycleId && request.revision === slot.revision;
}

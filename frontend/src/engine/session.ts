/** Opening a model's session on a backend, with its self-test, and falling back to the next backend (DESIGN.md section 10). */

import { describeError } from './modelFiles';
import type { Backend } from './models';
import type { SelfTestResult } from './selfTest';

/** A session that passed its self-test, or, when the self-test failed, its report; that session is already released. */
export type Opened<Session> =
  | {
      readonly passed: true;
      readonly session: Session;
      readonly selfTest: SelfTestResult;
      readonly sessionMilliseconds: number;
      readonly selfTestMilliseconds: number;
    }
  | { readonly passed: false; readonly selfTest: SelfTestResult; readonly sessionMilliseconds: number; readonly selfTestMilliseconds: number };

/**
 * Creates a session and runs the self-test on it. The session is released when the self-test fails or anything
 * after creating it throws, so a failed load never keeps a session.
 */
export async function openChecked<Session extends { release(): Promise<void> }>(
  create: () => Promise<Session>,
  check: (session: Session) => Promise<SelfTestResult>,
): Promise<Opened<Session>> {
  let start = performance.now();
  const session = await create();
  const sessionMilliseconds = performance.now() - start;
  start = performance.now();
  let selfTest: SelfTestResult;
  try {
    selfTest = await check(session);
  } catch (error) {
    await session.release().catch(() => undefined);
    throw error;
  }
  const selfTestMilliseconds = performance.now() - start;
  if (!selfTest.passed) {
    await session.release();
    return { passed: false, selfTest, sessionMilliseconds, selfTestMilliseconds };
  }
  return { passed: true, session, selfTest, sessionMilliseconds, selfTestMilliseconds };
}

/** Why a backend was given up for the next one. */
export interface Fallback {
  readonly from: Backend;
  readonly to: Backend;
  readonly reason: string;
}

/**
 * Opens the model on the first backend that works, in the order given: a backend whose session can't be created,
 * or whose self-test throws or fails, gives way to the next one. The last backend's result or error is passed on.
 */
export async function openOnFirstWorking<Session>(
  backends: readonly Backend[],
  open: (backend: Backend) => Promise<Opened<Session>>,
): Promise<{ readonly backend: Backend; readonly opened: Opened<Session>; readonly fallback: Fallback | null }> {
  let fallback: Fallback | null = null;
  for (const [index, backend] of backends.entries()) {
    const next = backends[index + 1];
    let opened: Opened<Session>;
    try {
      opened = await open(backend);
    } catch (error) {
      if (next === undefined) throw error;
      fallback = { from: backend, to: next, reason: describeError(error) };
      continue;
    }
    if (opened.passed || next === undefined) return { backend, opened, fallback };
    fallback = { from: backend, to: next, reason: `its self-test failed: ${opened.selfTest.failures.join('; ')}` };
  }
  throw new Error('there is no backend to open the model on');
}

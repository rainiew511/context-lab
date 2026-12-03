import type { TokenLimit } from './limits';
import type { EngineErrorCode, LoadReport } from './messages';

/** An error the engine reports to the page with its code (DESIGN.md section 11). */
export class EngineFailure extends Error {
  constructor(
    readonly code: EngineErrorCode,
    message: string,
    readonly report: LoadReport | null = null,
    readonly limit: TokenLimit | null = null,
  ) {
    super(message);
  }
}

/** True for ONNX Runtime's and the browser's out-of-memory errors. */
export function isOutOfMemory(error: unknown): boolean {
  const message = error instanceof Error ? error.message : String(error);
  return /bad_alloc|out of memory|Array buffer allocation failed|Maximum memory size exceeded|Could not allocate/i.test(message);
}

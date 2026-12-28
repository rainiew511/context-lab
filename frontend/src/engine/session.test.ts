import { describe, expect, it } from 'vitest';
import type { Backend } from './models';
import type { SelfTestResult } from './selfTest';
import { openChecked, openOnFirstWorking, type Opened } from './session';

/** A self-test report that passed, or failed with these reasons. */
function selfTest(...failures: string[]): SelfTestResult {
  return {
    passed: failures.length === 0,
    failures,
    tokenCount: 0,
    outputCount: 0,
    attentionOutputs: 0,
    logitsStorage: 'Float32Array',
    topFive: [],
    largestProbabilityDifference: 0,
    tolerance: 0,
    switchedOff: { topFive: [], largestProbabilityDifference: 0, tolerance: 0 },
    lens: { lastRowDifference: 0, row: null, topFive: [], largestProbabilityDifference: 0, tolerance: 0 },
    runMilliseconds: 0,
  };
}

/** A session that records whether it was released. */
function fakeSession(backend: Backend) {
  return { backend, released: false, async release() { this.released = true; } };
}

describe('openChecked', () => {
  it('keeps a session that passes its self-test', async () => {
    const session = fakeSession('webgpu');
    const opened = await openChecked(async () => session, async () => selfTest());
    expect(opened.passed).toBe(true);
    expect(session.released).toBe(false);
  });

  it('releases the session when the self-test fails, and returns the report', async () => {
    const session = fakeSession('webgpu');
    const opened = await openChecked(async () => session, async () => selfTest('top 5 differ'));
    expect(opened).toMatchObject({ passed: false, selfTest: { failures: ['top 5 differ'] } });
    expect(session.released).toBe(true);
  });

  it('releases the session when the self-test throws, and passes the error on', async () => {
    const session = fakeSession('webgpu');
    const outOfMemory = new Error('failed to call OrtRun(). ERROR_CODE: 6, ERROR_MESSAGE: std::bad_alloc');
    await expect(openChecked(async () => session, async () => Promise.reject(outOfMemory))).rejects.toBe(outOfMemory);
    expect(session.released).toBe(true);
  });
});

describe('openOnFirstWorking (DESIGN.md section 10)', () => {
  const passing = (backend: Backend): Opened<{ readonly backend: Backend }> => ({ passed: true, session: { backend }, selfTest: selfTest(), sessionMilliseconds: 0, selfTestMilliseconds: 0 });
  const failing: Opened<{ readonly backend: Backend }> = { passed: false, selfTest: selfTest('top 5 differ'), sessionMilliseconds: 0, selfTestMilliseconds: 0 };

  it('uses the first backend when it works', async () => {
    const tried: Backend[] = [];
    const result = await openOnFirstWorking(['webgpu', 'wasm'], async (backend) => {
      tried.push(backend);
      return passing(backend);
    });
    expect(tried).toEqual(['webgpu']);
    expect(result).toMatchObject({ backend: 'webgpu', fallback: null });
  });

  it("goes to the CPU when the WebGPU session can't be created, and says why", async () => {
    const result = await openOnFirstWorking(['webgpu', 'wasm'], async (backend) => {
      if (backend === 'webgpu') throw new Error('no available backend found');
      return passing(backend);
    });
    expect(result).toMatchObject({ backend: 'wasm', opened: { passed: true }, fallback: { from: 'webgpu', to: 'wasm', reason: 'Error: no available backend found' } });
  });

  it('goes to the CPU when the WebGPU self-test fails', async () => {
    const result = await openOnFirstWorking(['webgpu', 'wasm'], async (backend) => (backend === 'webgpu' ? failing : passing(backend)));
    expect(result).toMatchObject({ backend: 'wasm', fallback: { from: 'webgpu', to: 'wasm', reason: 'its self-test failed: top 5 differ' } });
  });

  it("passes on the last backend's error or failed self-test", async () => {
    const lost = new Error('device lost');
    await expect(openOnFirstWorking(['webgpu'], async () => Promise.reject(lost))).rejects.toBe(lost);
    await expect(openOnFirstWorking(['webgpu', 'wasm'], async () => Promise.reject(lost))).rejects.toBe(lost);
    const result = await openOnFirstWorking(['webgpu'], async () => failing);
    expect(result).toMatchObject({ backend: 'webgpu', opened: { passed: false }, fallback: null });
  });
});

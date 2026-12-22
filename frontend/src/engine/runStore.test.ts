import { describe, expect, it } from 'vitest';
import { ATTENTION_BUDGET_BYTES, MAX_RUNS, RunStore, type RunRecord } from './runStore';

function run(runId: string, attentionBytes: number): RunRecord {
  return { runId, attention: attentionBytes === 0 ? null : [new Float32Array(attentionBytes / 4)] };
}

describe('RunStore', () => {
  it('has the limits of DESIGN.md section 10', () => {
    expect([MAX_RUNS, ATTENTION_BUDGET_BYTES]).toEqual([256, 256 * 1024 * 1024]);
  });

  it('drops the oldest run beyond its size, and then reports that run as dropped', () => {
    const store = new RunStore(3, 1000);
    for (const runId of ['r1', 'r2', 'r3']) expect(store.add(run(runId, 0)).droppedRunIds).toEqual([]);
    expect(store.add(run('r4', 0)).droppedRunIds).toEqual(['r1']);
    expect(store.size).toBe(3);
    expect(store.use('r1')).toBe('dropped');
    expect(store.use('r9')).toBeUndefined();
    expect(store.use('r4')).toMatchObject({ runId: 'r4' });
  });

  it('finds the newest run that matches and marks it as just used', () => {
    const store = new RunStore(10, 1000);
    store.add(run('r1', 400));
    store.add(run('r2', 400));
    store.add(run('r3', 0));
    expect(store.findNewest((candidate) => candidate.runId !== 'r3')?.runId).toBe('r2');
    expect(store.findNewest((candidate) => candidate.runId === 'r1')?.runId).toBe('r1');
    expect(store.findNewest(() => false)).toBeUndefined();
    expect(store.add(run('r4', 400)).attentionDroppedRunIds).toEqual(['r2']);
  });

  it('drops attention of the least recently used run when over the budget, and keeps the run', () => {
    const store = new RunStore(10, 1000);
    store.add(run('r1', 400));
    store.add(run('r2', 400));
    expect(store.add(run('r3', 400)).attentionDroppedRunIds).toEqual(['r1']);
    expect(store.retainedAttentionBytes()).toBe(800);
    expect(store.use('r1')).toMatchObject({ runId: 'r1', attention: null });
  });

  it('counts reading a run as using it', () => {
    const store = new RunStore(10, 1000);
    store.add(run('r1', 400));
    store.add(run('r2', 400));
    store.use('r1');
    expect(store.add(run('r3', 400)).attentionDroppedRunIds).toEqual(['r2']);
  });

  it('gives a run its recomputed attention back as the most recently used run', () => {
    const store = new RunStore(10, 1000);
    const first = run('r1', 400);
    store.add(first);
    store.add(run('r2', 400));
    store.add(run('r3', 400));
    expect(first.attention).toBeNull();
    expect(store.restoreAttention(first, [new Float32Array(100)])).toEqual({ droppedRunIds: [], attentionDroppedRunIds: ['r2'] });
    expect(first.attention).not.toBeNull();
    expect(store.retainedAttentionBytes()).toBe(800);
  });

  it('drops recomputed attention again when that alone is over the budget', () => {
    const store = new RunStore(10, 1000);
    const only = run('r1', 0);
    store.add(only);
    expect(store.restoreAttention(only, [new Float32Array(300)])).toEqual({ droppedRunIds: [], attentionDroppedRunIds: ['r1'] });
    expect(only.attention).toBeNull();
  });

  it("drops only the new run's attention when that alone is over the budget", () => {
    const store = new RunStore(10, 1000);
    store.add(run('r1', 400));
    expect(store.add(run('r2', 1200)).attentionDroppedRunIds).toEqual(['r2']);
    expect(store.retainedAttentionBytes()).toBe(400);
  });
});

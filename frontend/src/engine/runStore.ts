/** The engine's run records and the budget for the attention they keep (DESIGN.md section 10). */

/** The most runs kept; beyond that the oldest is dropped. */
export const MAX_RUNS = 256;
/** One budget for all retained attention; over it, the least recently used run drops its attention first. */
export const ATTENTION_BUDGET_BYTES = 256 * 1024 * 1024;

export interface RunRecord {
  readonly runId: string;
  /** Each layer's attention, while it fits the budget; null after it was dropped. */
  attention: readonly Float32Array[] | null;
}

export interface StoreChanges {
  /** Runs dropped from the store, oldest first. */
  readonly droppedRunIds: readonly string[];
  /** Runs that kept everything but their attention. */
  readonly attentionDroppedRunIds: readonly string[];
}

function attentionBytes(run: RunRecord): number {
  return run.attention === null ? 0 : run.attention.reduce((sum, layer) => sum + layer.byteLength, 0);
}

export class RunStore<Run extends RunRecord> {
  /** Runs in the order they were added. */
  private readonly runs = new Map<string, Run>();
  private readonly lastUse = new Map<string, number>();
  private readonly droppedRunIds = new Set<string>();
  private useCount = 0;

  constructor(
    readonly maxRuns: number = MAX_RUNS,
    readonly attentionBudgetBytes: number = ATTENTION_BUDGET_BYTES,
  ) {}

  get size(): number {
    return this.runs.size;
  }

  retainedAttentionBytes(): number {
    let total = 0;
    for (const run of this.runs.values()) total += attentionBytes(run);
    return total;
  }

  /** Adds a run as the most recently used one, then drops the oldest runs and the least recently used attention over the limits. */
  add(run: Run): StoreChanges {
    this.runs.set(run.runId, run);
    this.lastUse.set(run.runId, ++this.useCount);

    const droppedRunIds: string[] = [];
    for (const runId of this.runs.keys()) {
      if (this.runs.size <= this.maxRuns) break;
      this.runs.delete(runId);
      this.lastUse.delete(runId);
      this.droppedRunIds.add(runId);
      droppedRunIds.push(runId);
    }

    return { droppedRunIds, attentionDroppedRunIds: this.keepWithinBudget(run) };
  }

  /** Gives a run back its attention, recomputed after it was dropped, as the most recently used run. */
  restoreAttention(run: Run, attention: readonly Float32Array[]): StoreChanges {
    run.attention = attention;
    this.lastUse.set(run.runId, ++this.useCount);
    return { droppedRunIds: [], attentionDroppedRunIds: this.keepWithinBudget(run) };
  }

  /** Drops attention over the budget: the given run's own when that alone is over it, then the least recently used. */
  private keepWithinBudget(newest: Run): string[] {
    const dropped: string[] = [];
    if (attentionBytes(newest) > this.attentionBudgetBytes) {
      newest.attention = null;
      dropped.push(newest.runId);
    }
    while (this.retainedAttentionBytes() > this.attentionBudgetBytes) {
      let leastRecent: Run | null = null;
      for (const candidate of this.runs.values()) {
        if (candidate.attention === null) continue;
        if (leastRecent === null || (this.lastUse.get(candidate.runId) ?? 0) < (this.lastUse.get(leastRecent.runId) ?? 0)) {
          leastRecent = candidate;
        }
      }
      if (leastRecent === null) break;
      leastRecent.attention = null;
      dropped.push(leastRecent.runId);
    }
    return dropped;
  }

  /** The most recently added run that matches, marked as just used; undefined when none does. */
  findNewest(matches: (run: Run) => boolean): Run | undefined {
    const added = [...this.runs.values()];
    for (let index = added.length - 1; index >= 0; index--) {
      const run = added[index] as Run;
      if (!matches(run)) continue;
      this.lastUse.set(run.runId, ++this.useCount);
      return run;
    }
    return undefined;
  }

  /** The run, marked as just used; "dropped" for a run the store let go, undefined for an ID it never had. */
  use(runId: string): Run | 'dropped' | undefined {
    const run = this.runs.get(runId);
    if (run === undefined) return this.droppedRunIds.has(runId) ? 'dropped' : undefined;
    this.lastUse.set(runId, ++this.useCount);
    return run;
  }
}

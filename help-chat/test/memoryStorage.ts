import { QuestionLimits } from '../src/questionLimits';

/** The most keys one storage call takes in Cloudflare's runtime. */
const STORAGE_BATCH = 128;

/** An in-memory stand-in for a Durable Object's storage: the key-value methods and the alarm that QuestionLimits uses. */
export class MemoryStorage {
  readonly entries = new Map<string, unknown>();
  alarm: number | null = null;

  async get<T>(key: string): Promise<T | undefined> {
    return structuredClone(this.entries.get(key)) as T | undefined;
  }

  async put<T>(entries: Record<string, T>): Promise<void> {
    if (Object.keys(entries).length > STORAGE_BATCH) throw new Error(`put takes at most ${STORAGE_BATCH} entries`);
    for (const [key, value] of Object.entries(entries)) this.entries.set(key, structuredClone(value));
  }

  async delete(keys: string[]): Promise<number> {
    if (keys.length > STORAGE_BATCH) throw new Error(`delete takes at most ${STORAGE_BATCH} keys`);
    return keys.filter((key) => this.entries.delete(key)).length;
  }

  async list<T>(options: { readonly prefix?: string } = {}): Promise<Map<string, T>> {
    const keys = [...this.entries.keys()].filter((key) => key.startsWith(options.prefix ?? '')).sort();
    return new Map(keys.map((key) => [key, structuredClone(this.entries.get(key)) as T]));
  }

  async getAlarm(): Promise<number | null> {
    return this.alarm;
  }

  async setAlarm(time: number | Date): Promise<void> {
    this.alarm = typeof time === 'number' ? time : time.getTime();
  }
}

/** QuestionLimits over a MemoryStorage, as the Worker's QUESTION_LIMITS namespace returns it. */
export function memoryLimits(): { readonly storage: MemoryStorage; readonly limits: QuestionLimits; readonly namespace: DurableObjectNamespace<QuestionLimits> } {
  const storage = new MemoryStorage();
  const limits = new QuestionLimits({ storage } as unknown as DurableObjectState, {});
  const namespace = { getByName: () => limits } as unknown as DurableObjectNamespace<QuestionLimits>;
  return { storage, limits, namespace };
}

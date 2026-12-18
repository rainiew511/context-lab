import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { HOUR_MILLISECONDS } from '../src/questionLimits';
import { memoryLimits } from './memoryStorage';

const START = Date.UTC(2026, 11, 18, 10, 0, 0);
const SETTINGS = { questionsPerVisitorPerHour: 2, questionsPerDay: 100 };

beforeEach(() => vi.useFakeTimers({ toFake: ['Date'], now: START }));
afterEach(() => vi.useRealTimers());

describe('the question limits', () => {
  it('starts a visitor’s hour at their first question and sets the alarm for its end', async () => {
    const { storage, limits } = memoryLimits();
    expect(await limits.recordQuestion('visitor-a', START, SETTINGS)).toEqual({ allowed: true });
    expect(await limits.recordQuestion('visitor-a', START + 1_000, SETTINGS)).toEqual({ allowed: true });
    expect(await limits.recordQuestion('visitor-a', START + 2_000, SETTINGS)).toEqual({ allowed: false, reason: 'visitor-hour', retryAt: START + HOUR_MILLISECONDS });
    expect(storage.alarm).toBe(START + HOUR_MILLISECONDS);
    expect(storage.entries.get('day')).toEqual({ day: '2026-12-18', count: 2 });
  });

  it('erases the counts of visitors whose hour is over, and sets the alarm for the next hour to end', async () => {
    const { storage, limits } = memoryLimits();
    await limits.recordQuestion('visitor-a', START, SETTINGS);
    await limits.recordQuestion('visitor-b', START + 20 * 60_000, SETTINGS);
    vi.setSystemTime(START + HOUR_MILLISECONDS);
    await limits.alarm();
    expect([...storage.entries.keys()].sort()).toEqual(['day', 'visitor:visitor-b']);
    expect(storage.alarm).toBe(START + 20 * 60_000 + HOUR_MILLISECONDS);
    vi.setSystemTime(START + 20 * 60_000 + HOUR_MILLISECONDS);
    storage.alarm = null;
    await limits.alarm();
    expect([...storage.entries.keys()]).toEqual(['day']);
    expect(storage.alarm).toBeNull();
  });

  it('erases more ended counts than one storage call takes', async () => {
    const { storage, limits } = memoryLimits();
    const many = { questionsPerVisitorPerHour: 2, questionsPerDay: 1_000 };
    for (let index = 0; index < 300; index += 1) await limits.recordQuestion(`visitor-${index}`, START, many);
    vi.setSystemTime(START + HOUR_MILLISECONDS);
    await limits.alarm();
    expect([...storage.entries.keys()]).toEqual(['day']);
  });

  it('tries again in a minute when erasing fails', async () => {
    const { storage, limits } = memoryLimits();
    await limits.recordQuestion('visitor-a', START, SETTINGS);
    vi.setSystemTime(START + HOUR_MILLISECONDS);
    const errors = vi.spyOn(console, 'error').mockImplementation(() => undefined);
    vi.spyOn(storage, 'list').mockRejectedValueOnce(new Error('storage busy'));
    await limits.alarm();
    expect(storage.alarm).toBe(START + HOUR_MILLISECONDS + 60_000);
    expect(errors).toHaveBeenCalledTimes(1);
    errors.mockRestore();
  });
});

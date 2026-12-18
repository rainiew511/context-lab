import { DurableObject } from 'cloudflare:workers';

/** One hour, in milliseconds. */
export const HOUR_MILLISECONDS = 60 * 60 * 1000;
/** The most keys one storage call may take. */
const STORAGE_BATCH = 128;
const VISITOR_PREFIX = 'visitor:';
const DAY_KEY = 'day';

export interface QuestionLimitSettings {
  readonly questionsPerVisitorPerHour: number;
  readonly questionsPerDay: number;
}

export type LimitDecision =
  | { readonly allowed: true }
  /** The visitor asked their hourly number of questions; retryAt is when their hour ends, in milliseconds since 1970. */
  | { readonly allowed: false; readonly reason: 'visitor-hour'; readonly retryAt: number }
  /** All visitors together asked the day's number of questions; retryAt is the next midnight, UTC. */
  | { readonly allowed: false; readonly reason: 'day'; readonly retryAt: number };

/** A visitor's questions in their current hour, which starts at their first question. */
interface VisitorCount {
  readonly count: number;
  readonly hourStart: number;
}

interface DayCount {
  /** The UTC day, as YYYY-MM-DD. */
  readonly day: string;
  readonly count: number;
}

const utcDay = (time: number) => new Date(time).toISOString().slice(0, 10);

function nextUtcMidnight(time: number): number {
  const date = new Date(time);
  return Date.UTC(date.getUTCFullYear(), date.getUTCMonth(), date.getUTCDate() + 1);
}

/**
 * The help chat's question counts (DESIGN.md section 14): each visitor's questions in their current hour, and all
 * visitors' questions today. One object keeps them all, so each question is checked and counted in one step. An alarm
 * erases each visitor's count once their hour is over.
 */
export class QuestionLimits extends DurableObject {
  /** Counts the question, or says which limit it is over; a question over a limit is not counted. */
  async recordQuestion(visitor: string, now: number, settings: QuestionLimitSettings): Promise<LimitDecision> {
    const today = utcDay(now);
    const stored = await this.ctx.storage.get<DayCount>(DAY_KEY);
    const askedToday = stored?.day === today ? stored.count : 0;
    if (askedToday >= settings.questionsPerDay) return { allowed: false, reason: 'day', retryAt: nextUtcMidnight(now) };
    const key = VISITOR_PREFIX + visitor;
    const previous = await this.ctx.storage.get<VisitorCount>(key);
    const current = previous !== undefined && now - previous.hourStart < HOUR_MILLISECONDS ? previous : { count: 0, hourStart: now };
    if (current.count >= settings.questionsPerVisitorPerHour) {
      return { allowed: false, reason: 'visitor-hour', retryAt: current.hourStart + HOUR_MILLISECONDS };
    }
    await this.ctx.storage.put<DayCount | VisitorCount>({
      [DAY_KEY]: { day: today, count: askedToday + 1 },
      [key]: { count: current.count + 1, hourStart: current.hourStart },
    });
    if ((await this.ctx.storage.getAlarm()) === null) await this.ctx.storage.setAlarm(current.hourStart + HOUR_MILLISECONDS);
    return { allowed: true };
  }

  /** Erases the counts of visitors whose hour is over, then sets the alarm for the next hour to end. */
  override async alarm(): Promise<void> {
    const now = Date.now();
    try {
      const visitors = await this.ctx.storage.list<VisitorCount>({ prefix: VISITOR_PREFIX });
      const ended: string[] = [];
      let nextEnd = Number.POSITIVE_INFINITY;
      for (const [key, count] of visitors) {
        const end = count.hourStart + HOUR_MILLISECONDS;
        if (end <= now) ended.push(key);
        else nextEnd = Math.min(nextEnd, end);
      }
      for (let start = 0; start < ended.length; start += STORAGE_BATCH) await this.ctx.storage.delete(ended.slice(start, start + STORAGE_BATCH));
      if (Number.isFinite(nextEnd)) await this.ctx.storage.setAlarm(nextEnd);
    } catch (error) {
      console.error('Erasing ended visitor counts failed; trying again in a minute.', error instanceof Error ? error.message : error);
      await this.ctx.storage.setAlarm(now + 60_000);
    }
  }
}

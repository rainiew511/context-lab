/** "Normalize to NFC" and "Tidy whitespace": edits that list their exact changes before they are made (DESIGN.md section 4.1). */

import { serialize, type PromptParts } from './text';

/** A prompt after a cleanup, and each change said in plain words; no changes means the cleanup would do nothing. */
export interface Cleanup {
  readonly parts: PromptParts;
  readonly changes: readonly string[];
}

/** A base character with the combining marks after it, or marks with no base. */
const CHARACTER_WITH_MARKS = /\P{M}\p{M}*|\p{M}+/gsu;

/** A character's code points, a combining mark drawn on a dotted circle: "e + ◌́". */
function spelledOut(text: string): string {
  return [...text].map((character) => (/\p{M}/u.test(character) ? `◌${character}` : character)).join(' + ');
}

/** Each change NFC makes in one part of the prompt, with how many times it happens there. */
function nfcChanges(text: string, where: string): string[] {
  const counts = new Map<string, number>();
  for (const piece of text.match(CHARACTER_WITH_MARKS) ?? []) {
    const joined = piece.normalize('NFC');
    if (joined !== piece) {
      const change = `${spelledOut(piece)} becomes ${joined}`;
      counts.set(change, (counts.get(change) ?? 0) + 1);
    }
  }
  if (counts.size === 0 && text.normalize('NFC') !== text) return [`${where}: some characters join`];
  return [...counts].map(([change, count]) => `${where}: ${change}${count > 1 ? `, ${count} times` : ''}`);
}

/** Combining marks and the Hangul vowels and final consonants: the characters NFC can join to the character before them. */
const JOINS_PREVIOUS = /^[\p{M}\u1161-\u1175\u11A8-\u11C2]+/u;

/** One part of the prompt: its text, the label its changes start with and how a sentence names it. */
interface NamedPart {
  text: string;
  readonly where: string;
  readonly name: string;
}

/**
 * Every part of the prompt in NFC, the form Qwen's tokenizer reads, so the text runs as written (DESIGN.md section
 * 4.1). Marks at the start of a part that join the last character of the part before move to that part first.
 */
export function nfcCleanup(parts: PromptParts): Cleanup {
  const { context, question } = parts;
  const lead: NamedPart = { text: context.lead, where: 'Before the first card', name: 'the text before the first card' };
  const cards = context.cards.map((card, index): NamedPart => ({ text: card.text, where: `Card ${index + 1}`, name: `card ${index + 1}` }));
  const joiners = context.joiners.map(
    (joiner, index): NamedPart => ({ text: joiner, where: `Between card ${index + 1} and card ${index + 2}`, name: `the text between card ${index + 1} and card ${index + 2}` }),
  );
  const tail: NamedPart = { text: context.tail, where: 'After the last card', name: 'the text after the last card' };
  const questionJoiner: NamedPart = { text: parts.questionJoiner, where: 'Before the question', name: 'the text before the question' };
  const questionPart: NamedPart = { text: question, where: 'Question', name: 'the question' };
  const inPromptOrder = [
    lead,
    ...cards.flatMap((card, index) => (index < cards.length - 1 && joiners[index] !== undefined ? [card, joiners[index]] : [card])),
    tail,
    ...(serialize(context) !== '' && question !== '' ? [questionJoiner] : []),
    questionPart,
  ];

  const changes: string[] = [];
  let previous: NamedPart | null = null;
  for (const part of inPromptOrder) {
    const marks = JOINS_PREVIOUS.exec(part.text)?.[0];
    if (previous !== null && marks !== undefined && (previous.text + marks).normalize('NFC') !== previous.text.normalize('NFC') + marks.normalize('NFC')) {
      changes.push(`${part.where}: ${spelledOut(marks)} at its start moves to the end of ${previous.name}`);
      previous.text += marks;
      part.text = part.text.slice(marks.length);
    }
    if (part.text !== '') previous = part;
  }
  const normalized = (part: NamedPart) => {
    changes.push(...nfcChanges(part.text, part.where));
    return part.text.normalize('NFC');
  };
  return {
    parts: {
      context: {
        lead: normalized(lead),
        cards: context.cards.map((card, index) => ({ ...card, text: normalized(cards[index]!) })),
        joiners: joiners.map(normalized),
        tail: normalized(tail),
      },
      questionJoiner: normalized(questionJoiner),
      question: normalized(questionPart),
    },
    changes,
  };
}

/** What tidying did to one part of the prompt, as counts of each kind of change. */
interface Tidied {
  readonly text: string;
  readonly windowsBreaks: number;
  readonly lineEnds: number;
  readonly blankRuns: number;
}

/**
 * One part of the prompt with plain line breaks, no spaces or tabs at line ends and at most one blank line in a row.
 * lineBreakAfter says the part is followed by a line break, so spaces at its end are at a line end too.
 */
function tidyPart(text: string, lineBreakAfter: boolean): Tidied {
  const windowsBreaks = text.match(/\r\n/g)?.length ?? 0;
  let result = text.replace(/\r\n/g, '\n');
  let lineEnds = result.match(/[ \t]+(?=\n)/g)?.length ?? 0;
  result = result.replace(/[ \t]+(?=\n)/g, '');
  if (lineBreakAfter && /[ \t]+$/.test(result)) {
    lineEnds++;
    result = result.replace(/[ \t]+$/, '');
  }
  const blankRuns = result.match(/\n{3,}/g)?.length ?? 0;
  result = result.replace(/\n{3,}/g, '\n\n');
  return { text: result, windowsBreaks, lineEnds, blankRuns };
}

/** Each change tidying made in one part, starting with where it is. */
function describe(where: string, tidied: Tidied): string[] {
  const changes: string[] = [];
  const { windowsBreaks, lineEnds, blankRuns } = tidied;
  if (windowsBreaks > 0) changes.push(`${where}: ${windowsBreaks === 1 ? '1 Windows line break becomes a plain one' : `${windowsBreaks} Windows line breaks become plain ones`}`);
  if (lineEnds > 0) changes.push(`${where}: spaces or tabs at the end of ${lineEnds === 1 ? '1 line go' : `${lineEnds} lines go`}`);
  if (blankRuns > 0) changes.push(`${where}: ${blankRuns === 1 ? '1 run of blank lines becomes one blank line' : `${blankRuns} runs of blank lines become one blank line each`}`);
  return changes;
}

/** True when the text starts with a line break, plain or Windows. */
const startsWithBreak = (text: string) => text.startsWith('\n') || text.startsWith('\r\n');

/**
 * The prompt with tidy whitespace, part by part, so every card, joiner and card ID stays: plain line breaks, no spaces
 * or tabs at line ends, at most one blank line in a row, no whitespace before the first card or after the last one,
 * and none at the start or end of the question. The changes are listed in prompt order (DESIGN.md section 4.1).
 */
export function whitespaceCleanup(parts: PromptParts): Cleanup {
  const { context, questionJoiner, question } = parts;
  const changes: string[] = [];
  const last = context.cards.length - 1;
  const questionFollows = question !== '' && startsWithBreak(questionJoiner);
  const cards = context.cards.map((card, index) => {
    const lineBreakAfter = index < last ? startsWithBreak(context.joiners[index] ?? '') : questionFollows;
    return { card, tidied: tidyPart(card.text, lineBreakAfter) };
  });
  const joiners = context.joiners.map((joiner) => tidyPart(joiner, false));

  // Whitespace at the context's edges goes: before the first card, and after the last one.
  const firstText = cards[0]?.tidied.text ?? '';
  const leading = /^\s*/.exec(firstText)?.[0] ?? '';
  const lastText = cards[last]?.tidied.text ?? '';
  const trailing = last >= 0 ? (/\s*$/.exec(lastText)?.[0] ?? '') : '';
  const texts = cards.map(({ tidied }, index) => {
    let cardText = tidied.text;
    if (index === 0) cardText = cardText.slice(leading.length);
    if (index === last) cardText = cardText.slice(0, cardText.length - trailing.length);
    return cardText;
  });

  if (context.lead !== '' || leading !== '') changes.push('Before the first card: whitespace goes');
  cards.forEach(({ tidied }, index) => {
    changes.push(...describe(`Card ${index + 1}`, tidied));
    const joiner = joiners[index];
    if (index < last && joiner !== undefined) changes.push(...describe(`Between card ${index + 1} and card ${index + 2}`, joiner));
  });
  if (context.tail !== '' || trailing !== '') changes.push('After the last card: whitespace goes');
  const joinerTidied = tidyPart(questionJoiner, false);
  changes.push(...describe('Before the question', joinerTidied));
  const questionTidied = tidyPart(question, false);
  changes.push(...describe('Question', questionTidied));
  const trimmed = questionTidied.text.trim();
  if (trimmed !== questionTidied.text) changes.push('Question: spaces or line breaks at its start or end go');

  return {
    parts: {
      context: { lead: '', cards: cards.map(({ card }, index) => ({ ...card, text: texts[index] ?? card.text })), joiners: joiners.map((joiner) => joiner.text), tail: '' },
      questionJoiner: joinerTidied.text,
      question: trimmed,
    },
    changes,
  };
}

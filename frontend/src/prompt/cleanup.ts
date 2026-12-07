/** "Normalize to NFC" and "Tidy whitespace": edits that list their exact changes before they are made (DESIGN.md section 4.1). */

import { contextFromText, serialize, type PromptParts } from './text';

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

/** Every part of the prompt in NFC, the form Qwen's tokenizer reads, so the text runs as written (DESIGN.md section 4.1). */
export function nfcCleanup(parts: PromptParts): Cleanup {
  const changes: string[] = [];
  const normalized = (text: string, where: string) => {
    changes.push(...nfcChanges(text, where));
    return text.normalize('NFC');
  };
  const { context } = parts;
  return {
    parts: {
      context: {
        lead: normalized(context.lead, 'Before the first card'),
        cards: context.cards.map((card, index) => ({ ...card, text: normalized(card.text, `Card ${index + 1}`) })),
        joiners: context.joiners.map((joiner, index) => normalized(joiner, `Between card ${index + 1} and card ${index + 2}`)),
        tail: normalized(context.tail, 'After the last card'),
      },
      questionJoiner: normalized(parts.questionJoiner, 'Before the question'),
      question: normalized(parts.question, 'Question'),
    },
    changes,
  };
}

/** One tidying rule: what it matches, what it becomes, and how a change reads. */
interface Rule {
  readonly pattern: RegExp;
  readonly replacement: string;
  readonly describe: (count: number) => string;
}

/** The rules for text inside the context or the question; the edges of each are trimmed after them. */
const RULES: readonly Rule[] = [
  { pattern: /\r\n/g, replacement: '\n', describe: (count) => (count === 1 ? '1 Windows line break becomes a plain one' : `${count} Windows line breaks become plain ones`) },
  { pattern: /[ \t]+(?=\n)/g, replacement: '', describe: (count) => `spaces or tabs at the end of ${count === 1 ? '1 line go' : `${count} lines go`}` },
  { pattern: /\n{3,}/g, replacement: '\n\n', describe: (count) => (count === 1 ? '1 run of blank lines becomes one blank line' : `${count} runs of blank lines become one blank line each`) },
];

/** The text with the rules applied and its edges trimmed, and the changes, each starting with where it is; edges says what trimming removes. */
function tidied(text: string, where: string, edges: string): { readonly text: string; readonly changes: readonly string[] } {
  const changes: string[] = [];
  let result = text;
  for (const rule of RULES) {
    const count = result.match(rule.pattern)?.length ?? 0;
    if (count === 0) continue;
    result = result.replace(rule.pattern, rule.replacement);
    changes.push(`${where}: ${rule.describe(count)}`);
  }
  const trimmed = result.trim();
  if (trimmed !== result) changes.push(`${where}: ${edges}`);
  return { text: trimmed, changes };
}

/**
 * The prompt with tidy whitespace: plain line breaks, no spaces or tabs at line ends, at most one blank line in a
 * row, and no whitespace at the start or end of the context or the question. Cards keep their IDs where the text
 * matches them (DESIGN.md section 4.3).
 */
export function whitespaceCleanup(parts: PromptParts, newId: (kind: 'card' | 'lineage') => string): Cleanup {
  const context = tidied(serialize(parts.context), 'Context', 'whitespace before the first card or after the last one goes');
  const question = tidied(parts.question, 'Question', 'spaces or line breaks at its start or end go');
  return {
    parts: { context: contextFromText(context.text, parts.context, newId), questionJoiner: parts.questionJoiner, question: question.text },
    changes: [...context.changes, ...question.changes],
  };
}

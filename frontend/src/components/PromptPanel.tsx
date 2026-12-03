import { useMemo, useState, type KeyboardEvent } from 'react';
import { MODELS } from '../engine/models';
import { codePointLength, serialize } from '../prompt/text';
import { isShownRunOutdated, promptOf, shownRun, type Slot, type SlotKey } from '../state/store';
import { usePage } from '../state/usePage';
import { runNumber } from '../viz/format';

/** Whitespace drawn visibly: a space as ·, a tab as ⇥, a carriage return as ␍, and a newline as ⏎ before the line break. */
function visibleWhitespace(text: string): string {
  return text.replace(/[ \t\r\n]/g, (character) => ({ ' ': '·', '\t': '⇥', '\r': '␍', '\n': '⏎\n' })[character] ?? character);
}

/** The context as one exact text; while the textarea has focus its own value is shown, so the caret never jumps (DESIGN.md section 4.5). */
function ContextText({ slot }: { readonly slot: Slot }) {
  const setContextText = usePage((state) => state.setContextText);
  const text = useMemo(() => serialize(slot.context), [slot.context]);
  const [focusedText, setFocusedText] = useState<string | null>(null);
  const id = `context-${slot.key}`;
  return (
    <div className="field">
      <label className="label" htmlFor={id}>
        Context
      </label>
      <textarea
        id={id}
        rows={7}
        spellCheck={false}
        value={focusedText ?? text}
        onFocus={() => setFocusedText(text)}
        onBlur={() => setFocusedText(null)}
        onChange={(event) => {
          setFocusedText(event.target.value);
          setContextText(slot.key, event.target.value);
        }}
      />
      <p className="note">
        {slot.context.cards.length === 1 ? '1 card' : `${slot.context.cards.length} cards`}; a blank line starts a new card.
      </p>
    </div>
  );
}

function QuestionField({ slot }: { readonly slot: Slot }) {
  const setQuestion = usePage((state) => state.setQuestion);
  const id = `question-${slot.key}`;
  return (
    <div className="field">
      <label className="label" htmlFor={id}>
        Question
      </label>
      <textarea id={id} rows={2} spellCheck={false} value={slot.question} onChange={(event) => setQuestion(slot.key, event.target.value)} />
      {slot.question.endsWith(' ') && (
        <p className="flag">The question ends with a space. The next token usually brings its own leading space, so this often changes what comes next.</p>
      )}
    </div>
  );
}

/** The full prompt string with joiners and edge whitespace made visible, a copy button and the token count (DESIGN.md section 4.5). */
function ExactPrompt({ slot, tokenCount }: { readonly slot: Slot; readonly tokenCount: number | null }) {
  const prompt = useMemo(() => promptOf(slot), [slot]);
  const characters = useMemo(() => [...prompt.text], [prompt]);
  const [copied, setCopied] = useState(false);
  const last = prompt.segments.length - 1;
  return (
    <details className="exact-prompt">
      <summary>
        Exact prompt ({codePointLength(prompt.text)} characters{tokenCount === null ? '' : `, ${tokenCount} tokens`})
      </summary>
      <pre data-testid="exact-prompt">
        {prompt.segments.map((segment, index) => {
          const text = characters.slice(segment.start, segment.end).join('');
          if (segment.kind === 'card' || segment.kind === 'question') {
            const leading = index === 0 ? (/^\s*/.exec(text)?.[0] ?? '') : '';
            const trailing = index === last ? (/\s*$/.exec(text)?.[0] ?? '') : '';
            const middle = text.slice(leading.length, text.length - trailing.length);
            return (
              <span key={index}>
                {leading !== '' && <span className="shown-space">{visibleWhitespace(leading)}</span>}
                {middle}
                {trailing !== '' && <span className="shown-space">{visibleWhitespace(trailing)}</span>}
              </span>
            );
          }
          return (
            <span key={index} className="shown-space joiner" title={segment.kind.replace('-', ' ')}>
              {visibleWhitespace(text)}
            </span>
          );
        })}
      </pre>
      <p>
        <button
          type="button"
          className="button"
          onClick={() => void navigator.clipboard.writeText(prompt.text).then(() => setCopied(true), () => setCopied(false))}
        >
          {copied ? 'Copied' : 'Copy exact prompt'}
        </button>
      </p>
    </details>
  );
}

/** Run, and the state of the run the slot shows (DESIGN.md sections 3 and 6). */
function RunBar({ slotKey }: { readonly slotKey: SlotKey }) {
  const run = usePage((state) => state.run);
  const ready = usePage((state) => state.engine.loadedModel === state.model);
  const model = usePage((state) => state.model);
  const shown = usePage((state) => shownRun(state, slotKey));
  const outdated = usePage((state) => isShownRunOutdated(state, slotKey));
  let description = `${slotKey}: not run yet`;
  if (shown !== null) {
    const number = runNumber(shown.runId);
    const reason = shown.identity.model === model ? 'edited' : `model changed from ${MODELS[shown.identity.model].label}`;
    description = outdated ? `${slotKey}: outdated (${reason} after run ${number})` : `${slotKey}: current (run ${number})`;
  }
  return (
    <div className="run-bar">
      <button type="button" className="button primary" disabled={!ready} onClick={() => void run(slotKey)}>
        Run
      </button>
      <span className="run-state" data-outdated={outdated} data-testid={`run-state-${slotKey}`}>
        {description}
      </span>
    </div>
  );
}

/** One prompt: context, question, errors, Run and the exact prompt; Cmd+Enter or Ctrl+Enter runs it. */
export function PromptPanel({ slotKey }: { readonly slotKey: SlotKey }) {
  const slot = usePage((state) => state.slots[slotKey]);
  const run = usePage((state) => state.run);
  const ready = usePage((state) => state.engine.loadedModel === state.model);
  const shown = usePage((state) => shownRun(state, slotKey));
  const outdated = usePage((state) => isShownRunOutdated(state, slotKey));
  if (slot === undefined) return null;
  const onKeyDown = (event: KeyboardEvent) => {
    if (event.key === 'Enter' && (event.metaKey || event.ctrlKey) && ready) {
      event.preventDefault();
      void run(slotKey);
    }
  };
  return (
    <section className="panel" aria-labelledby={`prompt-${slotKey}`} onKeyDown={onKeyDown}>
      <div className="panel-head">
        <h2 id={`prompt-${slotKey}`}>Prompt {slotKey}</h2>
      </div>
      <ContextText slot={slot} />
      <QuestionField slot={slot} />
      {slot.error !== null && (
        <p className="error" role="alert">
          {slot.error.message}
        </p>
      )}
      <RunBar slotKey={slotKey} />
      <ExactPrompt slot={slot} tokenCount={shown !== null && !outdated ? shown.result.limit.used : null} />
    </section>
  );
}

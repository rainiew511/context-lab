import { useEffect, useMemo, useRef, useState, type CSSProperties, type KeyboardEvent } from 'react';
import { MODELS } from '../engine/models';
import { codePointLength, serialize } from '../prompt/text';
import { isShownRunOutdated, promptOf, shownRun, type Slot, type SlotKey } from '../state/store';
import { usePage } from '../state/usePage';
import { runNumber } from '../viz/format';
import { ContextCards } from './ContextCards';
import { Continuation } from './Continuation';

/** Whitespace drawn visibly: a space as ·, a tab as ⇥, a carriage return as ␍, and a newline as ⏎ before the line break. */
function visibleWhitespace(text: string): string {
  return text.replace(/[ \t\r\n]/g, (character) => ({ ' ': '·', '\t': '⇥', '\r': '␍', '\n': '⏎\n' })[character] ?? character);
}

/**
 * The context as one exact text; while the textarea has focus its own value is shown, so the caret never jumps,
 * unless the text changes from elsewhere, as with undo (DESIGN.md section 4.5).
 */
function ContextText({ slot }: { readonly slot: Slot }) {
  const setContextText = usePage((state) => state.setContextText);
  const text = useMemo(() => serialize(slot.context), [slot.context]);
  const [focusedText, setFocusedText] = useState<string | null>(null);
  const lastTyped = useRef<string | null>(null);
  useEffect(() => {
    if (focusedText !== null && text !== lastTyped.current) {
      lastTyped.current = text;
      setFocusedText(text);
    }
  }, [text]);
  return (
    <>
      <textarea
        aria-label="Context"
        rows={7}
        spellCheck={false}
        value={focusedText ?? text}
        onFocus={() => {
          lastTyped.current = text;
          setFocusedText(text);
        }}
        onBlur={() => setFocusedText(null)}
        onChange={(event) => {
          lastTyped.current = event.target.value;
          setFocusedText(event.target.value);
          setContextText(slot.key, event.target.value);
        }}
      />
      <p className="note">
        {slot.context.cards.length === 1 ? '1 card' : `${slot.context.cards.length} cards`}; a blank line starts a new card.
      </p>
    </>
  );
}

/** The context in the card view or the text view; switching keeps the prompt exactly as it is (DESIGN.md section 4). */
function ContextField({ slot }: { readonly slot: Slot }) {
  const setView = usePage((state) => state.setView);
  return (
    <div className="field">
      <div className="field-head">
        <span className="label">Context</span>
        <div className="switch" role="group" aria-label="Context view">
          <button type="button" aria-pressed={slot.view === 'cards'} onClick={() => setView(slot.key, 'cards')}>
            Cards
          </button>
          <button type="button" aria-pressed={slot.view === 'text'} onClick={() => setView(slot.key, 'text')}>
            Text
          </button>
        </div>
      </div>
      {slot.view === 'cards' ? <ContextCards slot={slot} /> : <ContextText slot={slot} />}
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

/** Run, Run both when B exists, and the state of the run the slot shows (DESIGN.md sections 3 and 6). */
function RunBar({ slotKey }: { readonly slotKey: SlotKey }) {
  const run = usePage((state) => state.run);
  const runBoth = usePage((state) => state.runBoth);
  const hasB = usePage((state) => state.slots.B !== undefined);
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
      {slotKey === 'A' && hasB && (
        <button type="button" className="button" disabled={!ready} onClick={() => void runBoth()}>
          Run both
        </button>
      )}
      <span className="run-state" data-outdated={outdated} data-testid={`run-state-${slotKey}`}>
        {description}
      </span>
    </div>
  );
}

/** One prompt: context, question, errors, Run and the exact prompt. Cmd+Enter or Ctrl+Enter runs it; Cmd+Z or Ctrl+Z undoes its last edit. */
export function PromptPanel({ slotKey }: { readonly slotKey: SlotKey }) {
  const slot = usePage((state) => state.slots[slotKey]);
  const run = usePage((state) => state.run);
  const undo = usePage((state) => state.undo);
  const ready = usePage((state) => state.engine.loadedModel === state.model);
  const shown = usePage((state) => shownRun(state, slotKey));
  const outdated = usePage((state) => isShownRunOutdated(state, slotKey));
  const hasB = usePage((state) => state.slots.B !== undefined);
  const duplicateAsB = usePage((state) => state.duplicateAsB);
  const removeSlot = usePage((state) => state.removeSlot);
  if (slot === undefined) return null;
  const onKeyDown = (event: KeyboardEvent) => {
    const command = event.metaKey || event.ctrlKey;
    if (event.key === 'Enter' && command && ready) {
      event.preventDefault();
      void run(slotKey);
    }
    // The prompt's own undo replaces the text fields' undo, which would get out of step with it.
    if (command && (event.key.toLowerCase() === 'z' || event.key.toLowerCase() === 'y')) {
      event.preventDefault();
      if (event.key.toLowerCase() === 'z' && !event.shiftKey) undo(slotKey);
    }
  };
  return (
    <section
      className="panel prompt-panel"
      aria-labelledby={`prompt-${slotKey}`}
      onKeyDown={onKeyDown}
      style={{ viewTransitionName: `prompt-${slotKey}` } as CSSProperties}
    >
      <div className="panel-head">
        <h2 id={`prompt-${slotKey}`}>Prompt {slotKey}</h2>
        {slotKey === 'A' && !hasB && (
          <button type="button" className="button small" onClick={duplicateAsB} title="Copy this prompt as prompt B, without its generated tokens">
            Duplicate as B
          </button>
        )}
        {slotKey === 'B' && (
          <button type="button" className="button small" onClick={() => removeSlot('B')}>
            Remove B
          </button>
        )}
      </div>
      <ContextField slot={slot} />
      <QuestionField slot={slot} />
      <Continuation slot={slot} />
      {slot.error !== null && (
        <p className="error" role="alert">
          {slot.error.message}
        </p>
      )}
      <RunBar slotKey={slotKey} />
      <ExactPrompt slot={slot} tokenCount={shown !== null && !outdated ? shown.result.limit.used - shown.identity.continuationIds.length : null} />
    </section>
  );
}

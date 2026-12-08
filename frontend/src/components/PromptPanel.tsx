import { useEffect, useMemo, useRef, useState, type CSSProperties, type KeyboardEvent } from 'react';
import { flushSync } from 'react-dom';
import { MODELS } from '../engine/models';
import { nfcCleanup, whitespaceCleanup } from '../prompt/cleanup';
import { DEFAULT_JOINER, codePointLength, serialize } from '../prompt/text';
import { decodedContinuation, exampleCaption, isReadOnly, isShownRunOutdated, promptOf, shownRun, type Slot, type SlotKey } from '../state/store';
import { usePage } from '../state/usePage';
import { recordedDate } from '../examples/recording';
import { escapeWhitespace, percent, plainWord, runNumber } from '../viz/format';
import { ContextCards } from './ContextCards';
import { mergeHandlers } from './handlers';
import { useHoverCard } from './HoverCard';
import { Continuation, GenerateBar } from './Continuation';
import { CountingPercent, TokenText, usePointedToken } from './TokenChip';

/** Whitespace drawn visibly: a space as ·, a tab as ⇥, a carriage return as ␍, and a newline as ⏎ before the line break. */
function visibleWhitespace(text: string): string {
  return text.replace(/[ \t\r\n]/g, (character) => ({ ' ': '·', '\t': '⇥', '\r': '␍', '\n': '⏎\n' })[character] ?? character);
}

/**
 * The context as one exact text; while the textarea has focus its own value is shown, so the caret never jumps,
 * unless the text changes from elsewhere, as with undo (DESIGN.md section 4.5).
 */
function ContextText({ slot, readOnly }: { readonly slot: Slot; readonly readOnly: boolean }) {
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
        readOnly={readOnly}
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
function ContextField({ slot, readOnly }: { readonly slot: Slot; readonly readOnly: boolean }) {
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
      {slot.view === 'cards' ? <ContextCards slot={slot} readOnly={readOnly} /> : <ContextText slot={slot} readOnly={readOnly} />}
    </div>
  );
}

/**
 * The box at the end of the question that the model's top guess fills, with its probability; dimmed while the prompt
 * has changed since the run, and outlined with dots for a recording or a past result.
 */
function AnswerBox({ slotKey }: { readonly slotKey: SlotKey }) {
  const run = usePage((state) => shownRun(state, slotKey));
  const outdated = usePage((state) => isShownRunOutdated(state, slotKey));
  const top = run?.result.next.top[0];
  const { pointed, handlers } = usePointedToken(top?.id ?? null);
  const card = useHoverCard();
  // Clicking the box puts the caret at the end of the question, where the box is.
  const editEnd = () => {
    const field = document.getElementById(`question-${slotKey}`);
    if (!(field instanceof HTMLTextAreaElement)) return;
    field.focus();
    field.setSelectionRange(field.value.length, field.value.length);
  };
  if (run === null || top === undefined) {
    return (
      <span className="answer" data-empty="" title="Run the prompt to fill this in" onClick={editEnd}>
        ?
      </span>
    );
  }
  // A token that starts with a space sits one space after the question; one without joins the last word.
  const spaced = top.piece.startsWith(' ');
  const word = spaced ? top.piece.slice(1) : top.piece;
  const notLive = run.recorded !== undefined ? `recorded on ${recordedDate(run.recorded.on)}, not live` : run.past === true ? 'a past result' : null;
  return (
    <>
      {spaced && ' '}
      <span
        className="answer"
        data-outdated={outdated ? '' : undefined}
        data-not-live={notLive === null ? undefined : ''}
        data-pointed={pointed ? '' : undefined}
        onClick={editEnd}
        {...mergeHandlers(
          handlers,
          card({
            kind: 'candidate',
            tokenId: top.id,
            slot: slotKey,
            hint: `The model’s top guess${outdated ? ', from before the last edit' : ''}${notLive === null ? '' : `, ${notLive}`}`,
          }),
        )}
      >
        <span className="answer-word" key={top.id}>
          <TokenText piece={word} />
        </span>
        <span className="answer-p">
          <CountingPercent value={top.p} />
        </span>
      </span>
    </>
  );
}

/** The question as a sentence that ends in a box the model's top guess fills, "…the city of [Rome 58.4%]", after any generated text. */
/** How the sentence follows the context when the joiner between them isn't the usual blank line. */
function joinerWords(joiner: string): string {
  if (joiner === '') return 'directly, with no line break between them';
  if (joiner === '\n') return 'after a single line break';
  if (joiner === ' ') return 'after a space';
  return `after “${escapeWhitespace(joiner)}”`;
}

function QuestionField({ slot, readOnly }: { readonly slot: Slot; readonly readOnly: boolean }) {
  const setQuestion = usePage((state) => state.setQuestion);
  const setQuestionJoiner = usePage((state) => state.setQuestionJoiner);
  const generated = usePage((state) => decodedContinuation(state, slot.key));
  const top = usePage((state) => shownRun(state, slot.key)?.result.next.top[0] ?? null);
  const notLive = usePage((state) => {
    const run = shownRun(state, slot.key);
    return run?.recorded !== undefined ? ' (recorded, not live)' : run?.past === true ? ' (from before, not live)' : '';
  });
  const id = `question-${slot.key}`;
  return (
    <div className="field">
      <label className="label" htmlFor={id}>
        Sentence to finish
      </label>
      <div className="sentence">
        <textarea
          id={id}
          className="sentence-input"
          rows={1}
          spellCheck={false}
          readOnly={readOnly}
          value={slot.question}
          onChange={(event) => setQuestion(slot.key, event.target.value)}
        />
        {/* The same text, invisible, laid out like the field's, so the answer box sits right after its last character. */}
        <div className="sentence-mirror" aria-hidden="true">
          <span className="sentence-text">{slot.question}</span>
          {generated !== null && slot.continuation !== null && <span className="sentence-generated">{generated.text}</span>}
          <AnswerBox slotKey={slot.key} />
        </div>
      </div>
      <span className="visually-hidden" aria-live="polite">
        {top === null ? '' : `Prompt ${slot.key}, top guess${notLive}: ${plainWord(top.piece)}, ${percent(top.p)}`}
      </span>
      {slot.question.endsWith(' ') && (
        <p className="flag">The sentence ends with a space. The next token usually brings its own leading space, so this often changes what comes next.</p>
      )}
      {slot.questionJoiner !== DEFAULT_JOINER && slot.question !== '' && serialize(slot.context) !== '' && (
        <p className="flag" data-testid={`question-joiner-${slot.key}`}>
          The sentence follows the context {joinerWords(slot.questionJoiner)}.{' '}
          {!readOnly && (
            <button type="button" className="link-button" onClick={() => setQuestionJoiner(slot.key, DEFAULT_JOINER)}>
              Use a blank line
            </button>
          )}
        </p>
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
            <span key={index} className="shown-space exact-joiner" title={segment.kind.replace('-', ' ')}>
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

/** An edit that lists its exact changes first: its button opens the list, and Apply makes it as one edit that undo takes back (DESIGN.md section 4.1). */
function CleanupOffer({ action, changes, onApply }: { readonly action: string; readonly changes: readonly string[]; readonly onApply: () => void }) {
  const [open, setOpen] = useState(false);
  if (changes.length === 0) return null;
  if (!open) {
    return (
      <p>
        <button type="button" className="button small" onClick={() => setOpen(true)}>
          {action}…
        </button>
      </p>
    );
  }
  return (
    <div className="cleanup" role="group" aria-label={action}>
      <p className="label">{action} would change:</p>
      <ul>
        {changes.map((change, index) => (
          <li key={index}>{change}</li>
        ))}
      </ul>
      <p className="cleanup-buttons">
        <button
          type="button"
          className="button small primary"
          onClick={() => {
            setOpen(false);
            onApply();
          }}
        >
          Apply
        </button>
        <button type="button" className="button small" onClick={() => setOpen(false)}>
          Cancel
        </button>
        <span className="note">Cmd+Z or Ctrl+Z takes it back.</span>
      </p>
    </div>
  );
}

/** Tidy whitespace, offered while the prompt has whitespace to tidy. */
function TidyOffer({ slot }: { readonly slot: Slot }) {
  const tidyWhitespace = usePage((state) => state.tidyWhitespace);
  const changes = useMemo(() => whitespaceCleanup(slot).changes, [slot]);
  return <CleanupOffer action="Tidy whitespace" changes={changes} onApply={() => tidyWhitespace(slot.key)} />;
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
    const after = shown.recorded === undefined ? `run ${runNumber(shown.runId)}` : 'the recording';
    const reason = shown.identity.model === model ? 'edited' : `model changed from ${MODELS[shown.identity.model].label}`;
    const now =
      shown.recorded !== undefined
        ? 'recorded, not live'
        : shown.past === true
          ? `past result (run ${runNumber(shown.runId)}, from before the GPU was reset)`
          : `current (run ${runNumber(shown.runId)})`;
    description = outdated ? `${slotKey}: outdated (${reason} after ${after})` : `${slotKey}: ${now}`;
  }
  return (
    <div className="run-bar">
      <button type="button" className="button primary small" disabled={!ready} onClick={() => void run(slotKey)}>
        Run
      </button>
      <span className="run-state" data-outdated={outdated} data-testid={`run-state-${slotKey}`}>
        {description}
      </span>
    </div>
  );
}

/**
 * One prompt in five rows that line up with the other prompt's: its name, context, sentence to finish, what follows it
 * (generated tokens, errors, Run), and the exact prompt. It fades while the other prompt is inspected. Cmd+Enter or
 * Ctrl+Enter runs it; Cmd+Z or Ctrl+Z undoes its last edit.
 */
export function PromptPanel({ slotKey }: { readonly slotKey: SlotKey }) {
  const slot = usePage((state) => state.slots[slotKey]);
  const run = usePage((state) => state.run);
  const undo = usePage((state) => state.undo);
  const ready = usePage((state) => state.engine.loadedModel === state.model);
  const shown = usePage((state) => shownRun(state, slotKey));
  const outdated = usePage((state) => isShownRunOutdated(state, slotKey));
  const faded = usePage((state) => state.slots.B !== undefined && state.inspector.show !== 'compare' && state.inspector.show !== slotKey);
  const caption = usePage((state) => exampleCaption(state, slotKey));
  const readOnly = usePage((state) => isReadOnly(state, slotKey));
  const model = usePage((state) => state.model);
  const removeSlot = usePage((state) => state.removeSlot);
  const normalizeToNfc = usePage((state) => state.normalizeToNfc);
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
      data-tint={slotKey === 'A' ? 'a' : 'b'}
      data-faded={faded ? '' : undefined}
      aria-labelledby={`prompt-${slotKey}`}
      onKeyDown={onKeyDown}
      style={{ viewTransitionName: `prompt-${slotKey}` } as CSSProperties}
    >
      <div className="panel-head">
        <div className="prompt-name">
          <h2 id={`prompt-${slotKey}`} tabIndex={-1}>
            Prompt {slotKey}
          </h2>
          {caption !== null && (
            <span className="caption" data-testid={`caption-${slotKey}`}>
              <span aria-hidden="true">· </span>
              {caption}
            </span>
          )}
        </div>
        {slotKey === 'B' && (
          <button
            type="button"
            className="button small"
            onClick={() => {
              flushSync(() => removeSlot('B'));
              document.getElementById('duplicate-as-b')?.focus();
            }}
          >
            Remove B
          </button>
        )}
      </div>
      <div className="prompt-row">
        {readOnly && (
          <p className="flag">
            {MODELS[model].label} can’t run in this browser, so this example shows a recording and can’t be edited. Choose {MODELS.gpt2.label} to edit and
            run it.
          </p>
        )}
        <ContextField slot={slot} readOnly={readOnly} />
      </div>
      <div className="prompt-row">
        <QuestionField slot={slot} readOnly={readOnly} />
      </div>
      <div className="prompt-row">
        <Continuation slot={slot} />
        {slot.error !== null && (
          <p className="error" role="alert">
            {slot.error.message}
          </p>
        )}
        {slot.error?.code === 'changed-by-normalization' && !readOnly && (
          <CleanupOffer action="Normalize to NFC" changes={nfcCleanup(slot).changes} onApply={() => normalizeToNfc(slotKey)} />
        )}
        <div className="prompt-actions">
          <RunBar slotKey={slotKey} />
          <GenerateBar slot={slot} />
        </div>
        {!readOnly && <TidyOffer slot={slot} />}
      </div>
      <ExactPrompt slot={slot} tokenCount={shown !== null && !outdated ? shown.result.limit.used - shown.identity.continuationIds.length : null} />
    </section>
  );
}

/** In prompt B's place while there is none: Duplicate as B, which copies prompt A to compare against it (DESIGN.md section 8). */
export function AddPromptB() {
  const duplicateAsB = usePage((state) => state.duplicateAsB);
  return (
    <div className="panel prompt-offer">
      <h2>Prompt B</h2>
      <p className="note">Copy prompt A, change something, and see what the model predicts differently.</p>
      <button
        type="button"
        id="duplicate-as-b"
        className="button"
        onClick={() => {
          flushSync(duplicateAsB);
          document.getElementById('prompt-B')?.focus();
        }}
        title="Copy prompt A as prompt B, without its generated tokens"
      >
        Duplicate as B
      </button>
    </div>
  );
}

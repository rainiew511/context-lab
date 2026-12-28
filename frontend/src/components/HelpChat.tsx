import { useContext, useEffect, useLayoutEffect, useRef, useState, type KeyboardEvent, type ReactNode } from 'react';
import { askHelpChat, characterCount, MAX_QUESTION_CHARACTERS, type ChatTurn } from '../helpChat/askHelpChat';
import { describePage } from '../helpChat/describePage';
import { PageStoreContext } from '../state/usePage';

const SUGGESTIONS = ['What is this page for?', 'Why did the top guess change?', 'What does the attention view show?'];
/** The counter shows once a question is this long. */
const COUNTER_FROM = 400;
/** The question box grows to this many pixels, about five lines, then scrolls. */
const INPUT_MAX_HEIGHT = 120;

/** The assistant's face: a black-and-tan Shiba Inu, shown on a cream disc. */
function ShibaFace({ size }: { readonly size: number }) {
  return (
    <svg viewBox="0 0 64 64" width={size} height={size} aria-hidden="true">
      <path d="M10.5 29 L13 5.5 L29 18 Z" fill="#2A2523" stroke="#1A1615" strokeWidth="1" strokeLinejoin="round" />
      <path d="M14.5 23.5 L16 11.5 L24.5 18.5 Z" fill="#E8C49A" />
      <path d="M53.5 29 L51 5.5 L35 18 Z" fill="#2A2523" stroke="#1A1615" strokeWidth="1" strokeLinejoin="round" />
      <path d="M49.5 23.5 L48 11.5 L39.5 18.5 Z" fill="#E8C49A" />
      <path d="M32 14.5 C46 14.5 55.5 23.5 55.5 36.5 C55.5 49 45 58 32 58 C19 58 8.5 49 8.5 36.5 C8.5 23.5 18 14.5 32 14.5 Z" fill="#2A2523" />
      <path
        d="M8.9 38.2 C11 51 20.5 58 32 58 C43.5 58 53 51 55.1 38.2 C50 43.5 42.5 43.6 38.7 38.2 C36.8 35.4 34.6 34 32 34 C29.4 34 27.2 35.4 25.3 38.2 C21.5 43.6 14 43.5 8.9 38.2 Z"
        fill="#C98D4E"
      />
      <path
        d="M9.6 41 C12.2 52 21 58 32 58 C43 58 51.8 52 54.4 41 C49.8 45.4 43.4 45.4 39.5 40.6 C37.5 38 35 36.7 32 36.7 C29 36.7 26.5 38 24.5 40.6 C20.6 45.4 14.2 45.4 9.6 41 Z"
        fill="#FBF4E8"
      />
      <ellipse cx="22.5" cy="27.3" rx="3.3" ry="2.2" fill="#D9A15F" />
      <ellipse cx="41.5" cy="27.3" rx="3.3" ry="2.2" fill="#D9A15F" />
      <ellipse cx="23.5" cy="34" rx="2.8" ry="3.1" fill="#120D0B" stroke="#B9844C" strokeWidth="1.1" />
      <ellipse cx="40.5" cy="34" rx="2.8" ry="3.1" fill="#120D0B" stroke="#B9844C" strokeWidth="1.1" />
      <circle cx="24.5" cy="32.8" r="0.95" fill="#FFFFFF" />
      <circle cx="41.5" cy="32.8" r="0.95" fill="#FFFFFF" />
      <path d="M28 42.4 C28 40.6 36 40.6 36 42.4 C36 44.6 33.2 46.2 32 46.2 C30.8 46.2 28 44.6 28 42.4 Z" fill="#1A1615" />
      <path d="M32 46.2 V48.4 M32 48.4 C30.6 50.6 27.6 50.8 26.4 49 M32 48.4 C33.4 50.6 36.4 50.8 37.6 49" fill="none" stroke="#1A1615" strokeWidth="1.5" strokeLinecap="round" />
      <ellipse cx="17.5" cy="46" rx="3.4" ry="2.1" fill="#F2A7A0" opacity="0.5" />
      <ellipse cx="46.5" cy="46" rx="3.4" ry="2.1" fill="#F2A7A0" opacity="0.5" />
    </svg>
  );
}

function CloseMark({ size }: { readonly size: number }) {
  return (
    <svg viewBox="0 0 24 24" width={size} height={size} aria-hidden="true">
      <path d="M6 6l12 12M18 6L6 18" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" />
    </svg>
  );
}

function SendMark() {
  return (
    <svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true">
      <path d="M12 19V5M5.5 11.5L12 5l6.5 6.5" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

/** A message from the chat: its spark, then a bubble; the greeting, an answer, or the dots while it thinks. */
function FromChat({ kind, children }: { readonly kind: 'greeting' | 'answer' | 'thinking'; readonly children?: ReactNode }) {
  return (
    <div className="help-chat-row">
      <span className="help-chat-avatar" aria-hidden="true">
        <ShibaFace size={23} />
      </span>
      {kind === 'thinking' ? (
        <div className="help-chat-bubble help-chat-thinking" aria-label="Thinking">
          <span />
          <span />
          <span />
        </div>
      ) : (
        <p className={`help-chat-bubble ${kind === 'answer' ? 'help-chat-answer' : 'help-chat-greeting'}`}>{children}</p>
      )}
    </div>
  );
}

/**
 * The help chat, the Context Lab assistant (DESIGN.md section 14): a round button with a black Shiba Inu at the bottom
 * right that shows its name when pointed at and opens the chat above it. Each question goes to OpenAI through the Worker with the page's description; the
 * conversation lives only in this page.
 */
export function HelpChat({ resultsOpen }: { readonly resultsOpen: boolean }) {
  const store = useContext(PageStoreContext);
  const [open, setOpen] = useState(false);
  const [turns, setTurns] = useState<readonly ChatTurn[]>([]);
  const [pending, setPending] = useState<string | null>(null);
  const [draft, setDraft] = useState('');
  const [problem, setProblem] = useState<string | null>(null);
  const [privacyShown, setPrivacyShown] = useState(false);
  const launcherRef = useRef<HTMLButtonElement>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);
  const messagesRef = useRef<HTMLDivElement>(null);
  const count = characterCount(draft);
  const tooLong = count > MAX_QUESTION_CHARACTERS;

  useEffect(() => {
    if (open) inputRef.current?.focus();
  }, [open]);
  useEffect(() => {
    const messages = messagesRef.current;
    if (messages !== null) messages.scrollTop = messages.scrollHeight;
  }, [turns, pending, problem, open]);
  useLayoutEffect(() => {
    const input = inputRef.current;
    if (input === null) return;
    input.style.height = 'auto';
    input.style.height = `${Math.min(input.scrollHeight, INPUT_MAX_HEIGHT)}px`;
    input.style.overflowY = input.scrollHeight > INPUT_MAX_HEIGHT ? 'auto' : 'hidden';
  }, [draft, open]);

  const close = () => {
    setOpen(false);
    launcherRef.current?.focus();
  };

  const ask = async (text: string) => {
    const question = text.trim();
    if (question === '' || pending !== null || characterCount(question) > MAX_QUESTION_CHARACTERS || store === null) return;
    setPending(question);
    setProblem(null);
    setDraft('');
    const reply = await askHelpChat(question, turns, describePage(store.getState(), { resultsOpen }));
    setPending(null);
    if (reply.kind === 'answer') {
      setTurns((previous) => [...previous, { question, answer: reply.cutShort ? `${reply.text}…` : reply.text }]);
    } else {
      setProblem(reply.message);
      setDraft(question);
    }
  };

  const onInputKey = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault();
      void ask(draft);
    }
  };

  return (
    <>
      {open && (
        <section
          className="help-chat-panel"
          aria-label="Help chat"
          onKeyDown={(event) => {
            if (event.key === 'Escape') {
              event.stopPropagation();
              close();
            }
          }}
        >
          <header className="help-chat-head">
            <span className="help-chat-head-mark" aria-hidden="true">
              <ShibaFace size={32} />
            </span>
            <div className="help-chat-head-text">
              <h2>Context Lab assistant</h2>
              <p className="help-chat-source">
                Answers by OpenAI
                <button
                  type="button"
                  className="help-chat-info"
                  aria-label="What a question sends"
                  aria-describedby="help-chat-privacy"
                  aria-expanded={privacyShown}
                  onClick={() => setPrivacyShown((shown) => !shown)}
                  onBlur={() => setPrivacyShown(false)}
                >
                  i
                </button>
                <span id="help-chat-privacy" role="tooltip" className="help-chat-tip" data-shown={privacyShown ? '' : undefined}>
                  When you ask, your question, your prompts and what the page shows go to OpenAI. Nothing else leaves your browser.
                </span>
              </p>
            </div>
            <button type="button" className="help-chat-close" aria-label="Close" onClick={close}>
              <CloseMark size={18} />
            </button>
          </header>
          <div ref={messagesRef} className="help-chat-messages" aria-live="polite">
            <FromChat kind="greeting">Hi! I’m the Context Lab assistant. I can explain anything on this page: what the model guessed, why a guess changed, or what the attention lines mean.</FromChat>
            {turns.length === 0 && pending === null && (
              <div className="help-chat-suggestions">
                {SUGGESTIONS.map((suggestion) => (
                  <button key={suggestion} type="button" className="help-chat-suggestion" onClick={() => void ask(suggestion)}>
                    {suggestion}
                  </button>
                ))}
              </div>
            )}
            {turns.map((turn, index) => (
              <div key={index} className="help-chat-turn">
                <p className="help-chat-bubble help-chat-question">{turn.question}</p>
                <FromChat kind="answer">{turn.answer}</FromChat>
              </div>
            ))}
            {pending !== null && (
              <div className="help-chat-turn">
                <p className="help-chat-bubble help-chat-question">{pending}</p>
                <FromChat kind="thinking" />
              </div>
            )}
            {problem !== null && (
              <p className="help-chat-problem" role="alert">
                {problem}
              </p>
            )}
          </div>
          <form
            className="help-chat-form"
            onSubmit={(event) => {
              event.preventDefault();
              void ask(draft);
            }}
          >
            <div className="help-chat-input">
              <textarea ref={inputRef} aria-label="Your question" rows={1} value={draft} placeholder="Ask about this page…" onChange={(event) => setDraft(event.target.value)} onKeyDown={onInputKey} />
              <button type="submit" className="help-chat-send" aria-label="Ask" disabled={pending !== null || draft.trim() === '' || tooLong}>
                <SendMark />
              </button>
            </div>
            {count >= COUNTER_FROM && (
              <span className="help-chat-count" data-over={tooLong ? '' : undefined}>
                {count} / {MAX_QUESTION_CHARACTERS}
              </span>
            )}
          </form>
        </section>
      )}
      <button
        ref={launcherRef}
        type="button"
        className="help-chat-launcher"
        data-open={open ? '' : undefined}
        aria-label={open ? 'Close the help chat' : 'Ask about this page'}
        aria-expanded={open}
        onClick={() => (open ? close() : setOpen(true))}
      >
        <span className="help-chat-launcher-mark">{open ? (
            <CloseMark size={22} />
          ) : (
            <span className="help-chat-launcher-face">
              <ShibaFace size={38} />
            </span>
          )}</span>
        <span className="help-chat-launcher-label" aria-hidden="true">
          Ask about this page
        </span>
      </button>
    </>
  );
}

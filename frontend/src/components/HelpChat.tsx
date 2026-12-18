import { Fragment, useContext, useEffect, useRef, useState, type KeyboardEvent } from 'react';
import { askHelpChat, characterCount, MAX_QUESTION_CHARACTERS, type ChatTurn } from '../helpChat/askHelpChat';
import { describePage } from '../helpChat/describePage';
import { PageStoreContext } from '../state/usePage';

const SUGGESTIONS = ['What is this page for?', 'Why did the top guess change?', 'What does the attention view show?'];

function ChatIcon() {
  return (
    <svg className="help-chat-icon" viewBox="0 0 20 20" width="16" height="16" aria-hidden="true">
      <path d="M4 3h12a2 2 0 0 1 2 2v7a2 2 0 0 1-2 2H9l-4 3v-3H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2z" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinejoin="round" />
    </svg>
  );
}

/**
 * The help chat (DESIGN.md section 14): a button at the bottom right opens a panel there, a sheet across the bottom on
 * phones. Each question goes to OpenAI through the Worker with the page's description; the conversation lives only in
 * this page.
 */
export function HelpChat({ resultsOpen }: { readonly resultsOpen: boolean }) {
  const store = useContext(PageStoreContext);
  const [open, setOpen] = useState(false);
  const [turns, setTurns] = useState<readonly ChatTurn[]>([]);
  const [pending, setPending] = useState<string | null>(null);
  const [draft, setDraft] = useState('');
  const [problem, setProblem] = useState<string | null>(null);
  const toggleRef = useRef<HTMLButtonElement>(null);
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
  }, [turns, pending, problem]);

  const close = () => {
    setOpen(false);
    requestAnimationFrame(() => toggleRef.current?.focus());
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

  if (!open) {
    return (
      <button ref={toggleRef} type="button" className="help-chat-toggle" onClick={() => setOpen(true)}>
        <ChatIcon />
        Ask about this page
      </button>
    );
  }
  return (
    <section
      className="panel help-chat-panel"
      aria-label="Help chat"
      onKeyDown={(event) => {
        if (event.key === 'Escape') {
          event.stopPropagation();
          close();
        }
      }}
    >
      <div className="help-chat-head">
        <h2>Ask about this page</h2>
        <button type="button" className="button small" onClick={close}>
          Close
        </button>
      </div>
      <div ref={messagesRef} className="help-chat-messages" aria-live="polite">
        {turns.length === 0 && pending === null && (
          <div className="help-chat-start">
            <p className="note">Ask about Context Lab, language models, or what your page shows right now.</p>
            <div className="help-chat-suggestions">
              {SUGGESTIONS.map((suggestion) => (
                <button key={suggestion} type="button" className="pill" onClick={() => void ask(suggestion)}>
                  {suggestion}
                </button>
              ))}
            </div>
          </div>
        )}
        {turns.map((turn, index) => (
          <Fragment key={index}>
            <p className="help-chat-question">{turn.question}</p>
            <p className="help-chat-answer">{turn.answer}</p>
          </Fragment>
        ))}
        {pending !== null && (
          <>
            <p className="help-chat-question">{pending}</p>
            <p className="help-chat-answer help-chat-thinking">Thinking…</p>
          </>
        )}
        {problem !== null && (
          <p className="error" role="alert">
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
        <textarea ref={inputRef} aria-label="Your question" rows={2} value={draft} placeholder="Ask a question" onChange={(event) => setDraft(event.target.value)} onKeyDown={onInputKey} />
        <div className="help-chat-send">
          <span className="help-chat-count" data-over={tooLong ? '' : undefined}>
            {count} / {MAX_QUESTION_CHARACTERS}
          </span>
          <button type="submit" className="help-chat-ask" disabled={pending !== null || draft.trim() === '' || tooLong}>
            Ask
          </button>
        </div>
        <p className="note help-chat-privacy">Nothing leaves your browser until you ask. Then your question, your prompts and what the page shows go to OpenAI.</p>
      </form>
    </section>
  );
}

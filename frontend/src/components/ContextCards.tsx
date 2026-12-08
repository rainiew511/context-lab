import { DndContext, KeyboardSensor, PointerSensor, closestCenter, useSensor, useSensors, type Announcements, type DragEndEvent } from '@dnd-kit/core';
import { SortableContext, sortableKeyboardCoordinates, useSortable, verticalListSortingStrategy } from '@dnd-kit/sortable';
import { useLayoutEffect, useMemo, useRef, useState, type ClipboardEvent, type CSSProperties, type KeyboardEvent } from 'react';
import { PARAGRAPH_BREAK, type Card } from '../prompt/text';
import { correspondence, type Correspondence, type Slot, type SlotKey } from '../state/store';
import { usePage } from '../state/usePage';
import { cardColor } from '../viz/colors';
import { escapeWhitespace, showToken, unescapeWhitespace } from '../viz/format';
import { MatchBadge } from './MatchBadge';

/** The joiners offered by name; any other joiner is shown and typed with escapes (DESIGN.md section 4.4). */
const JOINER_CHOICES = [
  { label: 'Blank line', text: '\n\n' },
  { label: 'Line break', text: '\n' },
  { label: 'Space', text: ' ' },
] as const;

/** Pasted text that holds a paragraph break, put in place of the selection; null for an ordinary paste. */
function pastedWithBreaks(event: ClipboardEvent<HTMLTextAreaElement>): string | null {
  const pasted = event.clipboardData.getData('text/plain');
  if (!PARAGRAPH_BREAK.test(pasted)) return null;
  const { value, selectionStart, selectionEnd } = event.currentTarget;
  return value.slice(0, selectionStart) + pasted + value.slice(selectionEnd);
}

/** Sets a textarea's height to its content, so a card shows its whole paragraph. */
function fitHeight(element: HTMLTextAreaElement | null): void {
  if (element === null) return;
  element.style.height = '0px';
  element.style.height = `${element.scrollHeight}px`;
}

interface CardItemProps {
  readonly slotKey: SlotKey;
  readonly card: Card;
  readonly index: number;
  readonly register: (cardId: string, element: HTMLTextAreaElement | null) => void;
  readonly onMove: (index: number, step: -1 | 1, caret: number) => void;
  /** How the card corresponds to the other prompt; absent without B. */
  readonly match?: Correspondence;
  /** Copies the card to B; absent unless this is A and B exists. */
  readonly onCopyToB?: () => void;
  /** Makes B a copy of A without this card and runs both; absent unless this is A. */
  readonly onTryWithout?: () => void;
  readonly readOnly: boolean;
}

function CardItem({ slotKey, card, index, register, onMove, match, onCopyToB, onTryWithout, readOnly }: CardItemProps) {
  const setCardText = usePage((state) => state.setCardText);
  const finishCardEdit = usePage((state) => state.finishCardEdit);
  const deleteCard = usePage((state) => state.deleteCard);
  const { attributes, listeners, setNodeRef, setActivatorNodeRef, transform, transition, isDragging } = useSortable({ id: card.id });
  const textarea = useRef<HTMLTextAreaElement | null>(null);
  useLayoutEffect(() => fitHeight(textarea.current), [card.text]);

  const style = {
    '--card-color': cardColor(card.lineageId),
    transform: transform === null ? undefined : `translate3d(${Math.round(transform.x)}px, ${Math.round(transform.y)}px, 0)`,
    transition,
  } as CSSProperties;
  const onKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.altKey && (event.key === 'ArrowUp' || event.key === 'ArrowDown')) {
      event.preventDefault();
      onMove(index, event.key === 'ArrowUp' ? -1 : 1, event.currentTarget.selectionStart);
    }
  };
  const onPaste = (event: ClipboardEvent<HTMLTextAreaElement>) => {
    if (readOnly) return;
    const text = pastedWithBreaks(event);
    if (text === null) return;
    event.preventDefault();
    setCardText(slotKey, card.id, text);
    finishCardEdit(slotKey, card.id);
  };

  return (
    <li ref={setNodeRef} className="card" data-dragging={isDragging} style={style}>
      <button
        type="button"
        className="card-handle"
        ref={setActivatorNodeRef}
        {...attributes}
        {...listeners}
        disabled={readOnly}
        aria-label={`Move card ${index + 1}`}
      >
        ⋮⋮
      </button>
      <span className="card-number" aria-hidden="true">
        {index + 1}
      </span>
      <textarea
        ref={(element) => {
          textarea.current = element;
          register(card.id, element);
        }}
        className="card-text"
        aria-label={`Card ${index + 1}`}
        rows={1}
        spellCheck={false}
        readOnly={readOnly}
        value={card.text}
        onChange={(event) => setCardText(slotKey, card.id, event.target.value)}
        onBlur={() => finishCardEdit(slotKey, card.id)}
        onPaste={onPaste}
        onKeyDown={onKeyDown}
      />
      <button type="button" className="card-delete" disabled={readOnly} aria-label={`Delete card ${index + 1}`} onClick={() => deleteCard(slotKey, card.id)}>
        ✕
      </button>
      {(match !== undefined || ((onCopyToB !== undefined || onTryWithout !== undefined) && !readOnly)) && (
        <div className="card-meta">
          {match !== undefined && <MatchBadge match={match} />}
          {onCopyToB !== undefined && !readOnly && (
            <button type="button" className="link-button" aria-label={`Copy card ${index + 1} to B`} onClick={onCopyToB}>
              Copy to B
            </button>
          )}
          {onTryWithout !== undefined && !readOnly && (
            <button
              type="button"
              className="link-button"
              aria-label={`Try without card ${index + 1}`}
              title="Make prompt B this prompt without this card, and run both"
              onClick={onTryWithout}
            >
              Try without this card
            </button>
          )}
        </div>
      )}
    </li>
  );
}

/** The chip between two cards; its menu picks a common joiner, or Custom shows an escaped joiner to edit. */
function JoinerChip({ slot, index, readOnly }: { readonly slot: Slot; readonly index: number; readonly readOnly: boolean }) {
  const setJoiner = usePage((state) => state.setJoiner);
  const joiner = slot.context.joiners[index] ?? '';
  const [typing, setTyping] = useState<string | null>(null);
  const named = JOINER_CHOICES.find((choice) => choice.text === joiner);
  const apply = () => {
    if (typing !== null) setJoiner(slot.key, index, unescapeWhitespace(typing));
    setTyping(null);
  };
  return (
    <li className="joiner">
      <select
        disabled={readOnly}
        aria-label={`Joiner between card ${index + 1} and card ${index + 2}`}
        value={named?.text ?? 'custom'}
        onChange={(event) => (event.target.value === 'custom' ? setTyping(escapeWhitespace(joiner)) : setJoiner(slot.key, index, event.target.value))}
      >
        {JOINER_CHOICES.map((choice) => (
          <option key={choice.label} value={choice.text}>
            {choice.label}
          </option>
        ))}
        <option value="custom">{named === undefined ? `Custom: ${showToken(joiner) || 'nothing'}` : 'Custom…'}</option>
      </select>
      {named === undefined && typing === null && !readOnly && (
        <button type="button" className="link-button" onClick={() => setTyping(escapeWhitespace(joiner))}>
          Edit
        </button>
      )}
      {typing !== null && (
        <input
          aria-label="Custom joiner, with \n for a line break and \t for a tab"
          value={typing}
          autoFocus
          onChange={(event) => setTyping(event.target.value)}
          onBlur={apply}
          onKeyDown={(event) => {
            if (event.key === 'Enter') apply();
            if (event.key === 'Escape') setTyping(null);
          }}
        />
      )}
    </li>
  );
}

/** The placeholder for a new card; it isn't part of the prompt until it has text (DESIGN.md section 4.4). */
function NewCard({ slot, autoFocus, onCreated }: { readonly slot: Slot; readonly autoFocus: boolean; readonly onCreated: (cardId: string) => void }) {
  const insertCard = usePage((state) => state.insertCard);
  const finishCardEdit = usePage((state) => state.finishCardEdit);
  // Text typed through an input method stays here until the composition ends, so it isn't cut off mid-character.
  const [composing, setComposing] = useState<string | null>(null);
  const add = (text: string, split: boolean) => {
    const cardId = insertCard(slot.key, slot.context.cards.length, text);
    if (split) finishCardEdit(slot.key, cardId);
    onCreated(cardId);
  };
  return (
    <textarea
      className="new-card"
      aria-label="New card"
      placeholder="Type or paste a paragraph; a blank line starts a new card."
      rows={2}
      spellCheck={false}
      value={composing ?? ''}
      autoFocus={autoFocus}
      onCompositionStart={() => setComposing('')}
      onCompositionEnd={(event) => {
        setComposing(null);
        if (event.currentTarget.value !== '') add(event.currentTarget.value, false);
      }}
      onChange={(event) => {
        if (composing !== null) setComposing(event.target.value);
        else if (event.target.value !== '') add(event.target.value, false);
      }}
      onPaste={(event) => {
        const text = pastedWithBreaks(event);
        if (text === null) return;
        event.preventDefault();
        add(text, true);
      }}
    />
  );
}

/** The context as cards with visible joiners, which can be edited, added, deleted and moved (DESIGN.md section 4.4). */
export function ContextCards({ slot, readOnly }: { readonly slot: Slot; readonly readOnly: boolean }) {
  const moveCard = usePage((state) => state.moveCard);
  const copyCardToB = usePage((state) => state.copyCardToB);
  const tryWithoutCard = usePage((state) => state.tryWithoutCard);
  const slots = usePage((state) => state.slots);
  const matches = useMemo(() => correspondence(slots), [slots]);
  const canCopy = slot.key === 'A' && slots.B !== undefined;
  const { cards, lead, tail } = slot.context;
  const ids = cards.map((card) => card.id);
  const textareas = useRef(new Map<string, HTMLTextAreaElement>());
  const [focusRequest, setFocusRequest] = useState<{ readonly cardId: string; readonly caret: number | null } | null>(null);
  const [adding, setAdding] = useState(false);
  const sensors = useSensors(useSensor(PointerSensor), useSensor(KeyboardSensor, { coordinateGetter: sortableKeyboardCoordinates }));

  useLayoutEffect(() => {
    if (focusRequest === null) return;
    const element = textareas.current.get(focusRequest.cardId);
    if (element === undefined) return;
    element.focus();
    const caret = focusRequest.caret ?? element.value.length;
    element.setSelectionRange(caret, caret);
    setFocusRequest(null);
  }, [focusRequest, cards]);

  const register = (cardId: string, element: HTMLTextAreaElement | null) => {
    if (element === null) textareas.current.delete(cardId);
    else textareas.current.set(cardId, element);
  };
  const onMove = (index: number, step: -1 | 1, caret: number) => {
    const target = index + step;
    const card = cards[index];
    if (card === undefined || target < 0 || target >= cards.length) return;
    moveCard(slot.key, index, target);
    setFocusRequest({ cardId: card.id, caret });
  };
  const onDragEnd = ({ active, over }: DragEndEvent) => {
    if (over !== null && active.id !== over.id) moveCard(slot.key, ids.indexOf(String(active.id)), ids.indexOf(String(over.id)));
  };
  const position = (id: string | number) => ids.indexOf(String(id)) + 1;
  const announcements: Announcements = {
    onDragStart: ({ active }) => `Picked up card ${position(active.id)}.`,
    onDragOver: ({ active, over }) => (over === null ? undefined : `Card ${position(active.id)} is over position ${position(over.id)}.`),
    onDragEnd: ({ active, over }) => (over === null ? `Card ${position(active.id)} was dropped.` : `Card ${position(active.id)} moved to position ${position(over.id)}.`),
    onDragCancel: ({ active }) => `Moving card ${position(active.id)} was cancelled.`,
  };

  return (
    <div className="cards">
      {lead !== '' && <p className="spacing-chip">Starts with {showToken(lead)}</p>}
      <DndContext
        sensors={sensors}
        collisionDetection={closestCenter}
        onDragEnd={onDragEnd}
        accessibility={{
          announcements,
          screenReaderInstructions: { draggable: 'To move a card, press Space, then the arrow keys, then Space again to drop it, or Escape to cancel.' },
        }}
      >
        <SortableContext items={ids} strategy={verticalListSortingStrategy}>
          <ol className="card-list" aria-label="Cards">
            {cards.map((card, index) => (
              <CardItemWithJoiner
                key={card.id}
                slot={slot}
                card={card}
                index={index}
                register={register}
                onMove={onMove}
                match={matches.get(card.id)}
                onCopyToB={canCopy ? () => copyCardToB(card.id) : undefined}
                onTryWithout={slot.key === 'A' ? () => tryWithoutCard(card.id) : undefined}
                readOnly={readOnly}
              />
            ))}
          </ol>
        </SortableContext>
      </DndContext>
      {tail !== '' && <p className="spacing-chip">Ends with {showToken(tail)}</p>}
      {readOnly ? null : cards.length === 0 || adding ? (
        <NewCard
          slot={slot}
          autoFocus={adding}
          onCreated={(cardId) => {
            setAdding(false);
            setFocusRequest({ cardId, caret: null });
          }}
        />
      ) : (
        <button type="button" className="button add-card" onClick={() => setAdding(true)}>
          + Add card
        </button>
      )}
    </div>
  );
}

function CardItemWithJoiner(props: Omit<CardItemProps, 'slotKey'> & { readonly slot: Slot }) {
  const { slot, index } = props;
  return (
    <>
      <CardItem
        slotKey={slot.key}
        card={props.card}
        index={index}
        register={props.register}
        onMove={props.onMove}
        match={props.match}
        onCopyToB={props.onCopyToB}
        onTryWithout={props.onTryWithout}
        readOnly={props.readOnly}
      />
      {index < slot.context.cards.length - 1 && <JoinerChip slot={slot} index={index} readOnly={props.readOnly} />}
    </>
  );
}

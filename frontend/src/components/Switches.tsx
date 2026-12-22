import { useMemo } from 'react';
import type { HeadSelection } from '../engine/attention';
import { EVERYTHING_ON, isEverythingOn, withHead, withLayer } from '../engine/switches';
import { canSwitch, everythingOnOf, probabilitiesKey, shownRun, type SlotKey } from '../state/store';
import { usePage } from '../state/usePage';
import { percent, plainWord, switchedOffLabel } from '../viz/format';

/** The chances, with every switch on, of the candidates the page lists for the slot's shown run; null when every part was on. */
export function useEverythingOnChances(slotKey: SlotKey): ReadonlyMap<number, number> | null {
  const entry = usePage((state) => {
    const twin = everythingOnOf(state, slotKey);
    return twin === null ? null : (state.fetched.probabilities[probabilitiesKey(twin.runId, twin.ids)] ?? null);
  });
  return useMemo(() => (entry?.status === 'ready' ? new Map(entry.result.items.map((item) => [item.id, item.p])) : null), [entry]);
}

/** "Turn everything back on", shown while any part is off. */
export function TurnAllOn() {
  const switchedOff = usePage((state) => state.switchedOff);
  const setSwitchedOff = usePage((state) => state.setSwitchedOff);
  if (isEverythingOn(switchedOff)) return null;
  return (
    <button type="button" className="link-button turn-all-on" onClick={() => setSwitchedOff(EVERYTHING_ON)}>
      Turn everything back on
    </button>
  );
}

/** The top guess with every switch on, with its chance then and now, when it is no longer among the run's top three. */
function useFormerTop(slotKey: SlotKey): { readonly piece: string; readonly before: number; readonly after: number } | null {
  const run = usePage((state) => shownRun(state, slotKey));
  const fetched = usePage((state) => {
    const shown = shownRun(state, slotKey);
    const top = shown?.result.everythingOn?.next.top[0];
    return shown === null || top === undefined ? null : (state.fetched.probabilities[probabilitiesKey(shown.runId, [top.id])] ?? null);
  });
  const formerTop = run?.result.everythingOn?.next.top[0];
  if (run === null || formerTop === undefined || run.result.next.top.slice(0, 3).some((token) => token.id === formerTop.id)) return null;
  const listed = run.result.next.top.find((token) => token.id === formerTop.id);
  const after = listed?.p ?? (fetched?.status === 'ready' ? fetched.result.items[0]?.p : undefined);
  return after === undefined ? null : { piece: formerTop.piece, before: formerTop.p, after };
}

/**
 * A prompt's top three next words in one line; while parts are off, with each one's chance with everything on before
 * an arrow, and then the top guess from before if it fell out.
 */
function ChangeLine({ slotKey }: { readonly slotKey: SlotKey }) {
  const run = usePage((state) => shownRun(state, slotKey));
  const before = useEverythingOnChances(slotKey);
  const formerTop = useFormerTop(slotKey);
  if (run === null) return null;
  return (
    <p className="change-line" data-tint={slotKey === 'A' ? 'a' : 'b'} data-testid={`change-line-${slotKey}`}>
      <span className="change-line-name">{slotKey}</span>
      {run.result.next.top.slice(0, 3).map((token, index) => {
        const was = before?.get(token.id);
        return (
          <span key={token.id} className="change-line-word" data-top={index === 0 ? '' : undefined}>
            {plainWord(token.piece)} {was !== undefined && <span className="flow-before">{percent(was)} → </span>}
            {percent(token.p)}
          </span>
        );
      })}
      {formerTop !== null && (
        <span className="change-line-word change-line-former">
          {plainWord(formerTop.piece)} <span className="flow-before">{percent(formerTop.before)} → </span>
          {percent(formerTop.after)}
        </span>
      )}
    </p>
  );
}

/**
 * What clicks on the head pictures do while the model runs live (DESIGN.md section 14): a click on a head switches it
 * off or back on, and one on a head of a switched-off layer switches that whole layer back on; a click on a layer's
 * number switches the whole layer. Empty while the page shows a recording, when clicks only keep a head.
 */
export function useHeadSwitching(): {
  readonly onSwitchHead?: (selection: HeadSelection) => void;
  readonly onSwitchLayer?: (layer: number) => void;
} {
  const switchedOff = usePage((state) => state.switchedOff);
  const setSwitchedOff = usePage((state) => state.setSwitchedOff);
  const live = usePage(canSwitch);
  if (!live) return {};
  return {
    onSwitchHead: (selection) => {
      if (switchedOff.layers.includes(selection.layer)) {
        setSwitchedOff(withLayer(switchedOff, selection.layer, false));
        return;
      }
      const off = switchedOff.heads.some((head) => head.layer === selection.layer && head.head === selection.head);
      setSwitchedOff(withHead(switchedOff, selection, !off));
    },
    onSwitchLayer: (layer) => setSwitchedOff(withLayer(switchedOff, layer, !switchedOff.layers.includes(layer))),
  };
}

/**
 * Above the head pictures while the model runs live: how to switch parts off, or what's off with "Turn everything back
 * on"; then each prompt's top three next words, with their change while parts are off. It is there before anything is
 * switched off, so the pictures never move under the pointer (DESIGN.md section 3).
 */
export function SwitchEffects() {
  const switchedOff = usePage((state) => state.switchedOff);
  const hasB = usePage((state) => state.slots.B !== undefined);
  const live = usePage(canSwitch);
  if (!live) return null;
  return (
    <div className="switch-effects" data-testid="switch-effects">
      <p className="switch-effects-head">
        {isEverythingOn(switchedOff) ? (
          'Everything on. Click a head to switch it off, or a layer’s number for the whole layer.'
        ) : (
          <>
            <strong>{switchedOffLabel(switchedOff)}</strong>
            <TurnAllOn />
          </>
        )}
      </p>
      <ChangeLine slotKey="A" />
      {hasB && <ChangeLine slotKey="B" />}
    </div>
  );
}

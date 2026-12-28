import { Fragment, useEffect, useMemo, useRef, type HTMLAttributes, type KeyboardEvent, type ReactNode } from 'react';
import type { HeadSelection } from '../engine/attention';
import type { AttentionThumbsResult } from '../engine/messages';
import type { ModelKey } from '../engine/models';
import { EVERYTHING_ON, type SwitchedOff } from '../engine/switches';
import { thumbnailPalette, type ColorScheme, type Tint } from '../viz/attentionColors';
import { useColorScheme, useElementWidth } from '../viz/hooks';
import { mergeHandlers } from './handlers';
import { useHoverCard } from './HoverCard';

/** Width of the layer labels, in CSS pixels. */
const LABEL_WIDTH = 30;
/** Height of the row of head numbers, in CSS pixels. */
const HEAD_LABEL_HEIGHT = 16;
/** Cells narrower than this, in CSS pixels, show every other head number. */
const EVERY_HEAD_NUMBER = 14;
/** Space between thumbnails, in CSS pixels. */
const GAP = 2;
const SMALLEST_CELL = 10;
const LARGEST_CELL = 36;

/** Arrow keys as steps of [layer, head]. */
const STEPS: Readonly<Record<string, readonly [number, number]>> = {
  ArrowUp: [-1, 0],
  ArrowDown: [1, 0],
  ArrowLeft: [0, -1],
  ArrowRight: [0, 1],
};

/** Every thumbnail at its own size in one picture: heads across, layers down. */
function thumbnailSheet(thumbs: AttentionThumbsResult, scheme: ColorScheme, tint: Tint): HTMLCanvasElement {
  const { layers, heads, size, data } = thumbs;
  const palette = thumbnailPalette(scheme, tint);
  const sheet = document.createElement('canvas');
  sheet.width = heads * size;
  sheet.height = layers * size;
  const context = sheet.getContext('2d');
  if (context === null) return sheet;
  const image = context.createImageData(sheet.width, sheet.height);
  for (let layer = 0; layer < layers; layer++) {
    for (let head = 0; head < heads; head++) {
      const base = (layer * heads + head) * size * size;
      for (let row = 0; row < size; row++) {
        for (let column = 0; column < size; column++) {
          const byte = data[base + row * size + column] as number;
          image.data.set(palette.subarray(byte * 4, byte * 4 + 4), ((layer * size + row) * sheet.width + head * size + column) * 4);
        }
      }
    }
  }
  context.putImageData(image, 0, 0);
  return sheet;
}

interface HeadNavigatorProps {
  readonly thumbs: AttentionThumbsResult;
  /** The model of the run the pictures come from. */
  readonly model: ModelKey;
  readonly selection: HeadSelection;
  /** Whose colors the pictures are drawn in: prompt A's navy or prompt B's ochre. */
  readonly tint: Tint;
  readonly onSelect: (selection: HeadSelection) => void;
  /** Called with the head under the pointer, and with null when it leaves the grid. */
  readonly onPreview: (selection: HeadSelection | null) => void;
  /** The heads and layers switched off, drawn darkened. */
  readonly switchedOff?: SwitchedOff;
  /** When given, a click on a head also switches it off or on. */
  readonly onSwitchHead?: (selection: HeadSelection) => void;
  /** When given, the layer numbers are buttons that switch their whole layer off or on. */
  readonly onSwitchLayer?: (layer: number) => void;
  /**
   * When given, a column beside the pictures, this wide, with its heading and what to show beside each layer's row,
   * dimmed while stale; where it doesn't fit beside the smallest pictures, its list below them instead.
   */
  readonly beside?: {
    readonly width: number;
    readonly heading: ReactNode;
    readonly layer: (layer: number) => ReactNode;
    readonly below: ReactNode;
    readonly stale: boolean;
  };
}

/**
 * One thumbnail per head, layers down and heads across (DESIGN.md section 9). Pointing at a head previews it, a click
 * selects it, and arrow keys move the selection between heads. With the switches (section 14), a click also switches the
 * head off or on, the layer numbers switch whole layers, and heads and layers that are off are darkened.
 */
export function HeadNavigator({ thumbs, model, selection, tint, onSelect, onPreview, switchedOff = EVERYTHING_ON, onSwitchHead, onSwitchLayer, beside }: HeadNavigatorProps) {
  const scheme = useColorScheme();
  const card = useHoverCard();
  const grid = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const width = useElementWidth(grid);
  const { layers, heads, size } = thumbs;
  const column = beside !== undefined && width - LABEL_WIDTH - beside.width >= heads * SMALLEST_CELL ? beside : undefined;
  const cell = Math.min(LARGEST_CELL, Math.max(SMALLEST_CELL, Math.floor((width - LABEL_WIDTH - (column?.width ?? 0)) / heads)));
  const sheet = useMemo(() => thumbnailSheet(thumbs, scheme, tint), [thumbs, scheme, tint]);

  useEffect(() => {
    const target = canvas.current;
    const context = target?.getContext('2d');
    if (target === null || target === undefined || context === null || context === undefined) return;
    const ratio = window.devicePixelRatio || 1;
    target.width = Math.round(heads * cell * ratio);
    target.height = Math.round(layers * cell * ratio);
    context.setTransform(ratio, 0, 0, ratio, 0, 0);
    context.imageSmoothingEnabled = true;
    context.imageSmoothingQuality = 'high';
    for (let layer = 0; layer < layers; layer++) {
      for (let head = 0; head < heads; head++) {
        context.drawImage(sheet, head * size, layer * size, size, size, head * cell, layer * cell, cell - GAP, cell - GAP);
      }
    }
  }, [sheet, cell, heads, layers, size]);

  /** Arrow keys move between heads, selecting each; with the layer switches, left of a row's first head is its layer's number. */
  const move = (event: KeyboardEvent<HTMLDivElement>) => {
    const step = STEPS[event.key];
    const target = event.target as HTMLElement;
    const layer = Number(target.dataset.layer);
    const head = target.dataset.head === undefined ? -1 : Number(target.dataset.head);
    if (step === undefined || Number.isNaN(layer) || Number.isNaN(head)) return;
    event.preventDefault();
    const nextLayer = Math.min(Math.max(layer + step[0], 0), layers - 1);
    const nextHead = Math.min(Math.max(head + step[1], onSwitchLayer === undefined ? 0 : -1), heads - 1);
    if (nextHead === -1) {
      grid.current?.querySelector<HTMLButtonElement>(`.layer-switch[data-layer="${nextLayer}"]`)?.focus();
      return;
    }
    onSelect({ layer: nextLayer, head: nextHead });
    grid.current?.querySelector<HTMLButtonElement>(`[data-layer="${nextLayer}"][data-head="${nextHead}"]`)?.focus();
  };

  return (
    <>
      <div
        className="head-grid"
        data-lens-stale={column?.stale === true ? '' : undefined}
        ref={grid}
        role="group"
        aria-label="Attention heads, layers down and heads across"
        onKeyDown={move}
        onPointerLeave={() => onPreview(null)}
        style={{
          gridTemplateColumns: `${LABEL_WIDTH}px repeat(${heads}, ${cell}px)${column === undefined ? '' : ` ${column.width}px`}`,
          gridTemplateRows: `${HEAD_LABEL_HEIGHT}px`,
          gridAutoRows: `${cell}px`,
        }}
      >
        <canvas ref={canvas} className="head-canvas" aria-hidden="true" style={{ left: LABEL_WIDTH, top: HEAD_LABEL_HEIGHT, width: heads * cell, height: layers * cell }} />
        <span aria-hidden="true" />
        {Array.from({ length: heads }, (_, head) => (
          <span key={head} className="head-label" aria-hidden="true">
            {cell >= EVERY_HEAD_NUMBER || head % 2 === 0 ? head : ''}
          </span>
        ))}
        {column?.heading}
        {Array.from({ length: layers }, (_, layer) => (
          <Fragment key={layer}>
            {onSwitchLayer === undefined ? (
              <span className="layer-label" aria-hidden="true" data-off={switchedOff.layers.includes(layer) ? '' : undefined}>
                {layer}
              </span>
            ) : (
              <button
                type="button"
                className="layer-label layer-switch"
                data-layer={layer}
                tabIndex={-1}
                aria-label={`Layer ${layer}: switch the whole layer ${switchedOff.layers.includes(layer) ? 'back on' : 'off'}`}
                aria-pressed={switchedOff.layers.includes(layer)}
                data-off={switchedOff.layers.includes(layer) ? '' : undefined}
                onClick={() => onSwitchLayer(layer)}
              >
                {layer}
              </button>
            )}
            {Array.from({ length: heads }, (_, head) => (
              <button
                key={head}
                type="button"
                className="head-button"
                data-layer={layer}
                data-head={head}
                aria-pressed={selection.layer === layer && selection.head === head}
                aria-label={`Layer ${layer}, head ${head}${switchedOff.layers.includes(layer) || switchedOff.heads.some((off) => off.layer === layer && off.head === head) ? ', switched off' : ''}`}
                data-off={switchedOff.layers.includes(layer) || switchedOff.heads.some((off) => off.layer === layer && off.head === head) ? '' : undefined}
                tabIndex={selection.layer === layer && selection.head === head ? 0 : -1}
                onClick={() => {
                  onSelect({ layer, head });
                  onSwitchHead?.({ layer, head });
                }}
                {...mergeHandlers<HTMLAttributes<HTMLElement>>(
                  { onPointerEnter: () => onPreview({ layer, head }) },
                  card({ kind: 'head', layer, head, model, hint: onSwitchHead === undefined ? 'Point to preview it; click to keep it' : 'Click to switch it off or on' }),
                )}
                style={{ width: cell - GAP, height: cell - GAP }}
              />
            ))}
            {column?.layer(layer)}
          </Fragment>
        ))}
      </div>
      {beside !== undefined && column === undefined && beside.below}
    </>
  );
}

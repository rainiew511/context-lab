import { Fragment, useEffect, useMemo, useRef, type KeyboardEvent } from 'react';
import type { HeadSelection } from '../engine/attention';
import type { AttentionThumbsResult } from '../engine/messages';
import { thumbnailPalette, type ColorScheme } from '../viz/attentionColors';
import { useColorScheme, useElementWidth } from '../viz/hooks';

/** Width of the layer labels, in CSS pixels. */
const LABEL_WIDTH = 30;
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
function thumbnailSheet(thumbs: AttentionThumbsResult, scheme: ColorScheme): HTMLCanvasElement {
  const { layers, heads, size, data } = thumbs;
  const palette = thumbnailPalette(scheme);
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

/** How the selection reads: every head, a layer's mean, or one head. */
export function selectionLabel(selection: HeadSelection, layers: number, heads: number): string {
  if (selection === 'all') return `All ${layers * heads} heads, averaged`;
  if (!('head' in selection)) return `Layer ${selection.layer}, its ${heads} heads averaged`;
  return `Layer ${selection.layer}, head ${selection.head}`;
}

interface HeadNavigatorProps {
  readonly thumbs: AttentionThumbsResult;
  readonly selection: HeadSelection;
  readonly onSelect: (selection: HeadSelection) => void;
  /** Called with the heads under the pointer, and with null when it leaves the grid. */
  readonly onPreview: (selection: HeadSelection | null) => void;
}

/**
 * One thumbnail per head, layers down and heads across (DESIGN.md section 9). Pointing at a head previews it and a click
 * selects it; a layer label stands for the mean of its heads. Arrow keys move between heads, and left of head 0 is the layer label.
 */
export function HeadNavigator({ thumbs, selection, onSelect, onPreview }: HeadNavigatorProps) {
  const scheme = useColorScheme();
  const grid = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const width = useElementWidth(grid);
  const { layers, heads, size } = thumbs;
  const cell = Math.min(LARGEST_CELL, Math.max(SMALLEST_CELL, Math.floor((width - LABEL_WIDTH) / heads)));
  const sheet = useMemo(() => thumbnailSheet(thumbs, scheme), [thumbs, scheme]);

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

  const selectedLayer = selection === 'all' ? null : selection.layer;
  const selectedHead = selection !== 'all' && 'head' in selection ? selection.head : null;
  const tabStop = { layer: selectedLayer ?? 0, head: selectedHead ?? (selectedLayer === null ? 0 : -1) };

  const move = (event: KeyboardEvent<HTMLDivElement>) => {
    const step = STEPS[event.key];
    const target = event.target as HTMLElement;
    const layer = Number(target.dataset.layer);
    const head = Number(target.dataset.head);
    if (step === undefined || Number.isNaN(layer) || Number.isNaN(head)) return;
    event.preventDefault();
    const nextLayer = Math.min(Math.max(layer + step[0], 0), layers - 1);
    const nextHead = Math.min(Math.max(head + step[1], -1), heads - 1);
    onSelect(nextHead === -1 ? { layer: nextLayer } : { layer: nextLayer, head: nextHead });
    grid.current?.querySelector<HTMLButtonElement>(`[data-layer="${nextLayer}"][data-head="${nextHead}"]`)?.focus();
  };

  return (
    <div
      className="head-grid"
      ref={grid}
      role="group"
      aria-label="Attention heads, layers down and heads across"
      onKeyDown={move}
      onPointerLeave={() => onPreview(null)}
      style={{ gridTemplateColumns: `${LABEL_WIDTH}px repeat(${heads}, ${cell}px)`, gridAutoRows: `${cell}px` }}
    >
      <canvas ref={canvas} className="head-canvas" aria-hidden="true" style={{ left: LABEL_WIDTH, width: heads * cell, height: layers * cell }} />
      {Array.from({ length: layers }, (_, layer) => (
        <Fragment key={layer}>
          <button
            type="button"
            className="layer-button"
            data-layer={layer}
            data-head={-1}
            aria-pressed={selectedLayer === layer && selectedHead === null}
            aria-label={`Layer ${layer}, its ${heads} heads averaged`}
            tabIndex={tabStop.layer === layer && tabStop.head === -1 ? 0 : -1}
            onPointerEnter={() => onPreview({ layer })}
            onClick={() => onSelect({ layer })}
          >
            {layer}
          </button>
          {Array.from({ length: heads }, (_, head) => (
            <button
              key={head}
              type="button"
              className="head-button"
              data-layer={layer}
              data-head={head}
              data-in-layer={selectedLayer === layer && selectedHead === null ? '' : undefined}
              aria-pressed={selectedLayer === layer && selectedHead === head}
              aria-label={`Layer ${layer}, head ${head}`}
              tabIndex={tabStop.layer === layer && tabStop.head === head ? 0 : -1}
              onPointerEnter={() => onPreview({ layer, head })}
              onClick={() => onSelect({ layer, head })}
              style={{ width: cell - GAP, height: cell - GAP }}
            />
          ))}
        </Fragment>
      ))}
    </div>
  );
}

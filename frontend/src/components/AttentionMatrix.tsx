import { useEffect, useMemo, useRef, useState, type MouseEvent } from 'react';
import type { PageToken } from '../engine/client';
import type { AttentionMatrixResult } from '../engine/messages';
import { MASKED_COLOR, attentionColor, type ColorScheme, type Tint } from '../viz/attentionColors';
import { percent, showToken } from '../viz/format';
import { useColorScheme, useElementWidth } from '../viz/hooks';

/** Width of the row labels and height of the column labels, in CSS pixels; drawn only when cells are at least LABELED_CELL wide. */
const LABEL_WIDTH = 78;
const LABEL_HEIGHT = 66;
const LABELED_CELL = 11;
const SMALLEST_CELL = 2;
const LARGEST_CELL = 22;
/** Characters of a token shown in a row or column label. */
const LABEL_CHARACTERS = 9;

interface Cell {
  readonly row: number;
  readonly column: number;
}

/** A token's text cut to a number of characters. */
function shortToken(piece: string, length: number): string {
  const characters = [...showToken(piece)];
  return characters.length > length ? `${characters.slice(0, length - 1).join('')}…` : characters.join('');
}

/** One pixel per cell: attention below the diagonal, the masked color above it. */
function cellImage(matrix: AttentionMatrixResult, scheme: ColorScheme, tint: Tint): HTMLCanvasElement {
  const count = matrix.tokens;
  const image = document.createElement('canvas');
  image.width = count;
  image.height = count;
  const context = image.getContext('2d');
  if (context === null) return image;
  const pixels = context.createImageData(count, count);
  const masked = MASKED_COLOR[scheme];
  for (let row = 0; row < count; row++) {
    for (let column = 0; column < count; column++) {
      const color = column > row ? masked : attentionColor(matrix.values[row * count + column] as number, scheme, tint);
      pixels.data.set([...color, 255], (row * count + column) * 4);
    }
  }
  context.putImageData(pixels, 0, 0);
  return image;
}

/** Sizes a canvas for its CSS size and the screen's pixel ratio, and returns its context drawing in CSS pixels. */
function sized(target: HTMLCanvasElement, width: number, height: number): CanvasRenderingContext2D | null {
  const context = target.getContext('2d');
  if (context === null) return null;
  const ratio = window.devicePixelRatio || 1;
  const pixelWidth = Math.round(width * ratio);
  const pixelHeight = Math.round(height * ratio);
  if (target.width !== pixelWidth) target.width = pixelWidth;
  if (target.height !== pixelHeight) target.height = pixelHeight;
  target.style.width = `${width}px`;
  target.style.height = `${height}px`;
  context.setTransform(ratio, 0, 0, ratio, 0, 0);
  context.clearRect(0, 0, width, height);
  return context;
}

interface AttentionMatrixProps {
  readonly matrix: AttentionMatrixResult;
  readonly tokens: readonly PageToken[];
  readonly focus: number;
  readonly tint: Tint;
  /** Called with the row under the pointer when it changes, and with null when the pointer leaves. */
  readonly onPreview: (position: number | null) => void;
  readonly onFocus: (position: number) => void;
}

/**
 * One head's attention, rows looking at columns, with row and column labels when the cells are big enough for them.
 * The focus row is outlined, pointing at a row previews its token and a click keeps it. The cell under the pointer is
 * outlined on a layer of its own, so moving the pointer doesn't redraw the cells.
 */
export function AttentionMatrix({ matrix, tokens, focus, tint, onPreview, onFocus }: AttentionMatrixProps) {
  const scheme = useColorScheme();
  const wrapper = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const overlay = useRef<HTMLCanvasElement>(null);
  const width = useElementWidth(wrapper);
  const [hovered, setHovered] = useState<Cell | null>(null);
  /** The row last passed to onPreview. */
  const previewed = useRef<number | null>(null);
  const count = matrix.tokens;
  const labeled = Math.floor((width - LABEL_WIDTH) / count) >= LABELED_CELL;
  const labelWidth = labeled ? LABEL_WIDTH : 0;
  const labelHeight = labeled ? LABEL_HEIGHT : 0;
  const cell = Math.min(LARGEST_CELL, Math.max(SMALLEST_CELL, Math.floor((width - labelWidth) / count)));
  const drawnWidth = labelWidth + cell * count;
  const drawnHeight = labelHeight + cell * count;
  const image = useMemo(() => cellImage(matrix, scheme, tint), [matrix, scheme, tint]);
  const drawnImage = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const target = canvas.current;
    if (target === null || width === 0) return;
    const context = sized(target, drawnWidth, drawnHeight);
    if (context === null) return;
    context.imageSmoothingEnabled = false;
    context.drawImage(image, labelWidth, labelHeight, cell * count, cell * count);
    const styles = getComputedStyle(target);
    const color = (name: string) => styles.getPropertyValue(name).trim();
    if (cell >= 8) {
      context.fillStyle = color('--surface');
      for (let line = 1; line < count; line++) {
        context.fillRect(labelWidth + line * cell - 1, labelHeight, 1, cell * count);
        context.fillRect(labelWidth, labelHeight + line * cell - 1, cell * count, 1);
      }
    }
    if (labeled) {
      context.font = `11px ${color('--font-mono')}`;
      context.textBaseline = 'middle';
      for (let position = 0; position < count; position++) {
        const label = shortToken(tokens[position]?.piece ?? '', LABEL_CHARACTERS);
        context.fillStyle = position === focus ? color('--ink') : color('--ink-2');
        context.textAlign = 'right';
        context.fillText(label, labelWidth - 6, labelHeight + position * cell + cell / 2);
        context.save();
        context.translate(labelWidth + position * cell + cell / 2, labelHeight - 6);
        context.rotate(-Math.PI / 2);
        context.fillStyle = color('--ink-2');
        context.textAlign = 'left';
        context.fillText(label, 0, 0);
        context.restore();
      }
    }
    context.strokeStyle = color('--ink');
    context.lineWidth = 1.5;
    context.strokeRect(labelWidth - 0.75, labelHeight + focus * cell - 0.75, cell * (focus + 1) + 0.5, cell + 0.5);
    if (drawnImage.current !== null && drawnImage.current !== image && !window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
      target.animate([{ opacity: 0.35 }, { opacity: 1 }], { duration: 260, easing: 'ease-out' });
    }
    drawnImage.current = image;
  }, [image, tokens, focus, width, cell, labelWidth, labelHeight, labeled, count, drawnWidth, drawnHeight]);

  useEffect(() => {
    const target = overlay.current;
    if (target === null || width === 0) return;
    const context = sized(target, drawnWidth, drawnHeight);
    if (context === null || hovered === null) return;
    context.strokeStyle = getComputedStyle(target).getPropertyValue('--ink').trim();
    context.lineWidth = 1;
    context.strokeRect(labelWidth + hovered.column * cell + 0.5, labelHeight + hovered.row * cell + 0.5, cell - 1, cell - 1);
  }, [hovered, width, cell, labelWidth, labelHeight, drawnWidth, drawnHeight]);

  const cellAt = (event: MouseEvent<HTMLCanvasElement>): Cell | null => {
    const bounds = event.currentTarget.getBoundingClientRect();
    const row = Math.floor((event.clientY - bounds.top - labelHeight) / cell);
    const column = Math.floor((event.clientX - bounds.left - labelWidth) / cell);
    return row >= 0 && row < count ? { row, column: Math.min(column, count - 1) } : null;
  };
  const preview = (row: number | null) => {
    if (row === previewed.current) return;
    previewed.current = row;
    onPreview(row);
  };

  const value = hovered === null || hovered.column < 0 ? null : (matrix.values[hovered.row * count + hovered.column] as number);
  const readout =
    hovered === null || hovered.column < 0
      ? 'Point at a cell for its exact value. Click a row to make its token the focus.'
      : hovered.column > hovered.row
        ? 'A token can’t attend to the tokens after it.'
        : `“${showToken(tokens[hovered.row]?.piece ?? '')}” #${hovered.row} → “${showToken(tokens[hovered.column]?.piece ?? '')}” #${hovered.column}: ${percent(value ?? Number.NaN)}`;

  return (
    <div className="matrix">
      <div className="matrix-scroll" ref={wrapper}>
        <div className="matrix-layers">
          <canvas
            ref={canvas}
            role="img"
            aria-label={`Attention of layer ${matrix.layer}, head ${matrix.head}: each row is a token, and its colors show how much it attends to each earlier token`}
            onPointerMove={(event) => {
              const at = cellAt(event);
              setHovered((current) => (current?.row === at?.row && current?.column === at?.column ? current : at));
              preview(at?.row ?? null);
            }}
            onPointerLeave={() => {
              setHovered(null);
              preview(null);
            }}
            onClick={(event) => {
              const at = cellAt(event);
              if (at !== null) onFocus(at.row);
            }}
          />
          <canvas ref={overlay} className="matrix-hover" aria-hidden="true" />
        </div>
      </div>
      <p className="note matrix-readout">{readout}</p>
    </div>
  );
}

import { useEffect, useMemo, useRef, useState, type MouseEvent } from 'react';
import type { PageToken } from '../engine/client';
import type { AttentionMatrixResult } from '../engine/messages';
import { MASKED_COLOR, attentionColor, type ColorScheme, type Tint } from '../viz/attentionColors';
import { percent, showToken } from '../viz/format';
import { useColorScheme, useElementWidth } from '../viz/hooks';

/** Width of the row labels, in CSS pixels; drawn only when cells are at least LABELED_CELL wide. */
const LABEL_WIDTH = 78;
const LABELED_CELL = 11;
const SMALLEST_CELL = 2;
const LARGEST_CELL = 22;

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

interface AttentionMatrixProps {
  readonly matrix: AttentionMatrixResult;
  readonly tokens: readonly PageToken[];
  readonly focus: number;
  readonly tint: Tint;
  /** Called with the row under the pointer, and with null when it leaves. */
  readonly onPreview: (position: number | null) => void;
  readonly onFocus: (position: number) => void;
}

/** One head's attention, rows looking at columns; the focus row is outlined, pointing at a row previews its token and a click keeps it. */
export function AttentionMatrix({ matrix, tokens, focus, tint, onPreview, onFocus }: AttentionMatrixProps) {
  const scheme = useColorScheme();
  const wrapper = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const width = useElementWidth(wrapper);
  const [hovered, setHovered] = useState<Cell | null>(null);
  const count = matrix.tokens;
  const labeled = Math.floor((width - LABEL_WIDTH) / count) >= LABELED_CELL;
  const labelWidth = labeled ? LABEL_WIDTH : 0;
  const cell = Math.min(LARGEST_CELL, Math.max(SMALLEST_CELL, Math.floor((width - labelWidth) / count)));
  const image = useMemo(() => cellImage(matrix, scheme, tint), [matrix, scheme, tint]);
  const drawnImage = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const target = canvas.current;
    const context = target?.getContext('2d');
    if (target === null || target === undefined || context === null || context === undefined || width === 0) return;
    const drawnWidth = labelWidth + cell * count;
    const ratio = window.devicePixelRatio || 1;
    target.width = Math.round(drawnWidth * ratio);
    target.height = Math.round(cell * count * ratio);
    target.style.width = `${drawnWidth}px`;
    target.style.height = `${cell * count}px`;
    context.setTransform(ratio, 0, 0, ratio, 0, 0);
    context.clearRect(0, 0, drawnWidth, cell * count);
    context.imageSmoothingEnabled = false;
    context.drawImage(image, labelWidth, 0, cell * count, cell * count);
    const styles = getComputedStyle(target);
    const color = (name: string) => styles.getPropertyValue(name).trim();
    if (cell >= 8) {
      context.fillStyle = color('--surface');
      for (let line = 1; line < count; line++) {
        context.fillRect(labelWidth + line * cell - 1, 0, 1, cell * count);
        context.fillRect(labelWidth, line * cell - 1, cell * count, 1);
      }
    }
    if (labeled) {
      context.font = `11px ${color('--font-mono')}`;
      context.textAlign = 'right';
      context.textBaseline = 'middle';
      for (let row = 0; row < count; row++) {
        context.fillStyle = row === focus ? color('--ink') : color('--ink-2');
        context.fillText(shortToken(tokens[row]?.piece ?? '', 9), labelWidth - 6, row * cell + cell / 2);
      }
    }
    context.strokeStyle = color('--ink');
    context.lineWidth = 1.5;
    context.strokeRect(labelWidth - 0.75, focus * cell - 0.75, cell * (focus + 1) + 0.5, cell + 0.5);
    if (hovered !== null) {
      context.lineWidth = 1;
      context.strokeRect(labelWidth + hovered.column * cell + 0.5, hovered.row * cell + 0.5, cell - 1, cell - 1);
    }
    if (drawnImage.current !== null && drawnImage.current !== image && !window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
      target.animate([{ opacity: 0.35 }, { opacity: 1 }], { duration: 260, easing: 'ease-out' });
    }
    drawnImage.current = image;
  }, [image, tokens, focus, hovered, width, cell, labelWidth, labeled, count]);

  const cellAt = (event: MouseEvent<HTMLCanvasElement>): Cell | null => {
    const bounds = event.currentTarget.getBoundingClientRect();
    const row = Math.floor((event.clientY - bounds.top) / cell);
    const column = Math.floor((event.clientX - bounds.left - labelWidth) / cell);
    return row >= 0 && row < count ? { row, column: Math.min(column, count - 1) } : null;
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
        <canvas
          ref={canvas}
          role="img"
          aria-label={`Attention of layer ${matrix.layer}, head ${matrix.head}: each row is a token, and its colors show how much it attends to each earlier token`}
          onPointerMove={(event) => {
            const at = cellAt(event);
            setHovered(at);
            onPreview(at?.row ?? null);
          }}
          onPointerLeave={() => {
            setHovered(null);
            onPreview(null);
          }}
          onClick={(event) => {
            const at = cellAt(event);
            if (at !== null) onFocus(at.row);
          }}
        />
      </div>
      <p className="note matrix-readout" aria-live="polite">
        {readout}
      </p>
    </div>
  );
}

/** Attention colors: a navy ramp for prompt A and an ochre one for prompt B, for light and dark pages, read on a square-root scale (DESIGN.md sections 9 and 12). */

export type ColorScheme = 'light' | 'dark';
/** Whose color: prompt A's navy or prompt B's ochre. */
export type Tint = 'a' | 'b';
export type Rgb = readonly [number, number, number];

function fromHex(hex: string): Rgb {
  const value = Number.parseInt(hex.slice(1), 16);
  return [(value >> 16) & 255, (value >> 8) & 255, value & 255];
}

/** From no attention to all of it, in each prompt's color. */
const RAMPS: Readonly<Record<Tint, Readonly<Record<ColorScheme, readonly Rgb[]>>>> = {
  a: {
    light: ['#eef2f8', '#cdd9ea', '#8fa8cf', '#4f6fa3', '#23426e', '#12233d'].map(fromHex),
    dark: ['#171b22', '#1f2d44', '#2f4e7d', '#5a80bd', '#8fb0dd', '#d3e1f4'].map(fromHex),
  },
  b: {
    light: ['#fbf5e8', '#f3e0b5', '#e3bd6a', '#c08a1e', '#8a610f', '#4f3705'].map(fromHex),
    dark: ['#211c12', '#3d311a', '#6e5422', '#b08530', '#e3b45a', '#f6e1b0'].map(fromHex),
  },
};

/** Cells a token can't attend to: the tokens after it. */
export const MASKED_COLOR: Readonly<Record<ColorScheme, Rgb>> = { light: fromHex('#efeeea'), dark: fromHex('#242422') };

/** The ramp's color at t, from 0 to 1, between its stops. */
export function rampColor(t: number, scheme: ColorScheme, tint: Tint): Rgb {
  const stops = RAMPS[tint][scheme];
  const x = Math.min(Math.max(t, 0), 1) * (stops.length - 1);
  const index = Math.min(Math.floor(x), stops.length - 2);
  const from = stops[index] as Rgb;
  const to = stops[index + 1] as Rgb;
  const fraction = x - index;
  return [0, 1, 2].map((channel) => Math.round((from[channel] as number) + ((to[channel] as number) - (from[channel] as number)) * fraction)) as unknown as Rgb;
}

/** An attention weight's color: the ramp at √weight, so weak attention stays visible. */
export function attentionColor(weight: number, scheme: ColorScheme, tint: Tint): Rgb {
  return rampColor(Math.sqrt(Math.min(Math.max(weight, 0), 1)), scheme, tint);
}

/** RGBA for each thumbnail byte, which holds round(255 × √mean); 4 entries per byte value. */
export function thumbnailPalette(scheme: ColorScheme, tint: Tint): Uint8ClampedArray {
  const palette = new Uint8ClampedArray(256 * 4);
  for (let byte = 0; byte < 256; byte++) palette.set([...rampColor(byte / 255, scheme, tint), 255], byte * 4);
  return palette;
}

export function cssRgb([red, green, blue]: Rgb): string {
  return `rgb(${red} ${green} ${blue})`;
}

/** Dark text on light colors, white text on dark ones. */
export function inkOn([red, green, blue]: Rgb): string {
  const luminance = (0.2126 * red + 0.7152 * green + 0.0722 * blue) / 255;
  return luminance > 0.56 ? '#0b0b0b' : '#ffffff';
}

/** The ramp as a CSS gradient, for the legend. */
export function rampGradient(scheme: ColorScheme, tint: Tint): string {
  const stops = RAMPS[tint][scheme];
  return `linear-gradient(90deg, ${stops.map((stop, index) => `${cssRgb(stop)} ${((index / (stops.length - 1)) * 100).toFixed(1)}%`).join(', ')})`;
}

/** Where 0%, 10%, 50% and 100% fall along the square-root scale, for the legend. */
export const SCALE_MARKS: ReadonlyArray<{ readonly label: string; readonly at: number }> = [0, 0.1, 0.5, 1].map((weight) => ({
  label: `${weight * 100}%`,
  at: Math.sqrt(weight),
}));

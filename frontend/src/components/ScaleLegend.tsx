import { SCALE_MARKS, rampGradient, type Tint } from '../viz/attentionColors';
import { useColorScheme } from '../viz/hooks';

/** The attention color scale for each prompt shown, A's navy and B's ochre; its marks sit at the square root of each value. */
export function ScaleLegend({ tints }: { readonly tints: readonly Tint[] }) {
  const scheme = useColorScheme();
  return (
    <div className="scale-legend" aria-label="Color scale: darker means more attention, on a square-root scale">
      <span className="note">Attention</span>
      <div className="scale-track">
        {tints.map((tint) => (
          <div key={tint} className="scale-bar" title={`Prompt ${tint.toUpperCase()}`} style={{ background: rampGradient(scheme, tint) }} />
        ))}
        <div className="scale-marks">
          {SCALE_MARKS.map((mark) => (
            <span key={mark.label} style={{ left: `${mark.at * 100}%` }}>
              {mark.label}
            </span>
          ))}
        </div>
      </div>
    </div>
  );
}

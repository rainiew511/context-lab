import { MAX_SEED } from '../engine/generate';
import { continuationEnded, decodedContinuation, generateBlocker, type Slot } from '../state/store';
import { usePage } from '../state/usePage';
import { showToken } from '../viz/format';

/** Generate 1 and how it picks the next token: the most likely, or at random with a temperature and a seed (DESIGN.md section 7). */
export function GenerateBar({ slot }: { readonly slot: Slot }) {
  const blocker = usePage((state) => generateBlocker(state, slot.key));
  const generation = usePage((state) => state.generation);
  const generate = usePage((state) => state.generate);
  const setGeneration = usePage((state) => state.setGeneration);
  return (
    <div className="generate-bar">
      <button
        type="button"
        className="button small"
        disabled={blocker !== null}
        title={blocker ?? 'Add the model’s next token after the prompt, and run the longer sequence'}
        onClick={() => void generate(slot.key)}
      >
        {slot.generating ? 'Generating…' : 'Generate 1'}
      </button>
      <label>
        Pick
        <select
          aria-label="Pick"
          value={generation.mode}
          onChange={(event) => setGeneration(event.target.value === 'sample' ? { mode: 'sample', temperature: 1, seed: 1 } : { mode: 'greedy' })}
        >
          <option value="greedy">the most likely</option>
          <option value="sample">at random, by probability</option>
        </select>
      </label>
      {generation.mode === 'sample' && (
        <>
          <label title="Below 1 favors likely tokens more; above 1 spreads the picks out">
            Temperature
            <input
              type="range"
              min={0.1}
              max={2}
              step={0.1}
              value={generation.temperature}
              onChange={(event) => setGeneration({ ...generation, temperature: Number(event.target.value) })}
            />
            <span className="value">{generation.temperature.toFixed(1)}</span>
          </label>
          <label title="The same seed and temperature pick the same tokens; it goes up by 1 after each token">
            Seed
            <input
              type="number"
              min={0}
              max={MAX_SEED}
              step={1}
              value={generation.seed}
              onChange={(event) => {
                const seed = Math.trunc(Number(event.target.value));
                if (Number.isFinite(seed)) setGeneration({ ...generation, seed: Math.min(Math.max(seed, 0), MAX_SEED) });
              }}
            />
          </label>
        </>
      )}
    </div>
  );
}

/**
 * The tokens generated after the prompt, once there are some: their decoded text, the bytes of an unfinished character
 * and end of text, with ways to take tokens back (DESIGN.md section 7).
 */
export function Continuation({ slot }: { readonly slot: Slot }) {
  const blocker = usePage((state) => generateBlocker(state, slot.key));
  const decoded = usePage((state) => decodedContinuation(state, slot.key));
  const ended = usePage((state) => continuationEnded(state, slot.key));
  const removeLastToken = usePage((state) => state.removeLastToken);
  const clearContinuation = usePage((state) => state.clearContinuation);
  const editAsText = usePage((state) => state.editContinuationAsText);
  const ids = slot.continuation?.ids ?? [];
  const pending = decoded !== null && decoded.pendingBytes !== '';
  if (ids.length === 0) return null;

  return (
    <div className="field continuation">
      <span className="label">Generated ({ids.length} {ids.length === 1 ? 'token' : 'tokens'})</span>
      <p className="generated-text" data-testid={`generated-${slot.key}`}>
        {decoded === null ? (
          <span className="note">…</span>
        ) : (
          <>
            <span className="generated">{showToken(decoded.text)}</span>
            {pending && (
              <span className="byte-chip" title="Bytes of a character that a later token will finish" data-testid={`pending-${slot.key}`}>
                {decoded.pendingBytes}
              </span>
            )}
            {ended && <span className="end-chip">End of text</span>}
          </>
        )}
      </p>
      {ids.length > 0 && (
        <div className="generate-actions">
          <button type="button" className="link-button" onClick={() => void removeLastToken(slot.key)}>
            Remove last token
          </button>
          <button type="button" className="link-button" onClick={() => void clearContinuation(slot.key)}>
            Clear
          </button>
          <button
            type="button"
            className="link-button"
            disabled={pending}
            title={pending ? 'The last character isn’t finished yet; remove the last token or generate one more' : 'Move this text into the question'}
            onClick={() => editAsText(slot.key)}
          >
            Edit as text
          </button>
        </div>
      )}
      {blocker !== null && blocker !== 'Generating…' && ids.length > 0 && <p className="note">{blocker}</p>}
    </div>
  );
}

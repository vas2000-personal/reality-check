import { useId, useState, type CSSProperties } from 'react';
import type { Box } from '../lib/api';
import { formatScore, headline, warningText } from '../lib/format';
import { scoredBox, type CheckItem } from '../lib/items';
import { Meter } from './Meter';

interface Props {
  item: CheckItem;
  onToggleHeatmap: (id: string) => void;
  onRemove: (id: string) => void;
  onRetry: (id: string) => void;
}

function pct(n: number): string {
  return `${(n * 100).toFixed(4)}%`;
}

function boxStyle([l, t, r, b]: Box, w: number, h: number): CSSProperties {
  return { left: pct(l / w), top: pct(t / h), width: pct((r - l) / w), height: pct((b - t) / h) };
}

/** Position the full photo so that only the scored region shows. */
function cropStyle([l, t, r, b]: Box, w: number, h: number): CSSProperties {
  const cw = r - l;
  const ch = b - t;
  return { width: pct(w / cw), height: pct(h / ch), left: pct(-l / cw), top: pct(-t / ch) };
}

export function ResultCard({ item, onToggleHeatmap, onRemove, onRetry }: Props) {
  const [strength, setStrength] = useState(80);
  const titleId = useId();
  const sliderId = useId();
  const { result, status } = item;
  const pending = status === 'uploading' || status === 'analyzing';

  let tone = 'pending';
  if (status === 'failed') tone = 'failed';
  else if (result) tone = result.verdict === 'uncertain' ? 'uncertain' : result.label;

  const box = result ? scoredBox(result) : null;
  const w = result?.image.width ?? 1;
  const h = result?.image.height ?? 1;
  const cropped = !!(result && box && result.face.crop_box && (box[2] - box[0] < w || box[3] - box[1] < h));
  const showHeat = item.heatmap.show && item.heatmap.src && box;

  return (
    <article
      className={`result tone-${tone}`}
      aria-labelledby={titleId}
      aria-busy={pending}
      data-testid="result"
      data-label={result?.label ?? ''}
    >
      <figure className="photo">
        {showHeat && box ? (
          <div className="crop-view" style={{ aspectRatio: `${box[2] - box[0]} / ${box[3] - box[1]}` }}>
            <img className="crop-src" src={item.url} alt="" style={cropStyle(box, w, h)} />
            <img
              className="heat"
              src={item.heatmap.src ?? undefined}
              alt={`Heatmap of the regions that pushed the score for ${item.file.name}`}
              style={{ opacity: strength / 100 }}
            />
          </div>
        ) : (
          <div className="photo-frame">
            <img src={item.url} alt={`Uploaded photo ${item.file.name}`} />
            {cropped && box && (
              <span className="face-box" style={boxStyle(box, w, h)} title="Region the model checked">
                <span className="crop-mark tl" />
                <span className="crop-mark tr" />
                <span className="crop-mark bl" />
                <span className="crop-mark br" />
              </span>
            )}
            {pending && <span className="scan" aria-hidden="true" />}
          </div>
        )}
        <figcaption className="filename" title={item.file.name}>
          {item.file.name}
        </figcaption>
      </figure>

      <div className="result-body">
        {pending && (
          <>
            <h2 id={titleId} className="result-title">
              {status === 'uploading' ? 'Sending' : 'Checking'}
            </h2>
            <progress
              className="upload-progress"
              max={1}
              value={status === 'uploading' ? item.progress : undefined}
              aria-label={status === 'uploading' ? 'Upload progress' : 'Checking'}
            />
          </>
        )}

        {status === 'failed' && (
          <>
            <h2 id={titleId} className="result-title">
              Could not check this photo
            </h2>
            <p className="error-text">{item.error}</p>
            <div className="actions">
              <button type="button" className="btn" onClick={() => onRetry(item.id)}>
                Try again
              </button>
              <button type="button" className="btn btn-quiet" onClick={() => onRemove(item.id)}>
                Remove
              </button>
            </div>
          </>
        )}

        {status === 'done' && result && (
          <>
            <div className="result-head">
              <h2 id={titleId} className="result-title">
                {headline(result.label, result.verdict)}
              </h2>
              <p className="score">
                <span className="score-num">{formatScore(result.p_ai)}</span> AI score
              </p>
            </div>
            <Meter pAi={result.p_ai} />
            <p className="explanation">{result.explanation}</p>
            {result.warnings.length > 0 && (
              <ul className="warnings">
                {result.warnings.map((w) => (
                  <li key={w}>{warningText(w)}</li>
                ))}
              </ul>
            )}
            <div className="actions">
              <button
                type="button"
                className="btn"
                aria-pressed={item.heatmap.show}
                disabled={item.heatmap.loading}
                onClick={() => onToggleHeatmap(item.id)}
              >
                {item.heatmap.loading ? 'Loading heatmap' : item.heatmap.show ? 'Hide heatmap' : 'Show heatmap'}
              </button>
              <button type="button" className="btn btn-quiet" onClick={() => onRemove(item.id)}>
                Remove
              </button>
            </div>
            {item.heatmap.error && (
              <p className="error-text" role="alert">
                {item.heatmap.error}
              </p>
            )}
            {showHeat && (
              <div className="slider">
                <label htmlFor={sliderId}>Heatmap strength</label>
                <input
                  id={sliderId}
                  type="range"
                  min={0}
                  max={100}
                  step={5}
                  value={strength}
                  onChange={(e) => setStrength(Number(e.currentTarget.value))}
                />
                <output htmlFor={sliderId}>{strength}%</output>
              </div>
            )}
          </>
        )}
      </div>
    </article>
  );
}

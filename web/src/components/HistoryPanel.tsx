import { useState } from 'react';
import { formatScore, headline, relativeTime } from '../lib/format';
import type { HistoryEntry } from '../lib/history';

interface Props {
  entries: HistoryEntry[];
  onClear: () => void;
}

export function HistoryPanel({ entries, onClear }: Props) {
  const [confirming, setConfirming] = useState(false);
  const now = Date.now();

  return (
    <section className="history" aria-labelledby="history-title">
      <div className="section-head">
        <h2 id="history-title">Recent checks</h2>
        {entries.length > 0 &&
          (confirming ? (
            <span className="confirm">
              <span>Delete all {entries.length}?</span>
              <button
                type="button"
                className="btn btn-danger"
                onClick={() => {
                  onClear();
                  setConfirming(false);
                }}
              >
                Clear history
              </button>
              <button type="button" className="btn btn-quiet" onClick={() => setConfirming(false)}>
                Keep
              </button>
            </span>
          ) : (
            <button type="button" className="btn btn-quiet" onClick={() => setConfirming(true)}>
              Clear history
            </button>
          ))}
      </div>
      {entries.length === 0 ? (
        <p className="muted">Checked photos show up here. They are stored only in this browser.</p>
      ) : (
        <>
          <p className="muted">Stored only in this browser, last {entries.length} shown.</p>
          <ol className="contact-sheet">
            {entries.map((e) => (
              <li key={e.id} className={`frame tone-${e.verdict === 'uncertain' ? 'uncertain' : e.label}`}>
                {e.thumb ? (
                  <img src={e.thumb} alt="" width={96} height={96} loading="lazy" />
                ) : (
                  <span className="thumb-missing" aria-hidden="true" />
                )}
                <span className="frame-label">
                  <span className="frame-verdict">{headline(e.label, e.verdict)}</span>
                  <span className="frame-meta">
                    {formatScore(e.p_ai)} AI, {relativeTime(e.at, now)}
                  </span>
                  <span className="frame-name" title={e.filename}>
                    {e.filename}
                  </span>
                </span>
              </li>
            ))}
          </ol>
        </>
      )}
    </section>
  );
}

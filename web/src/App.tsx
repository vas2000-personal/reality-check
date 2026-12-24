import { useCallback, useEffect, useRef, useState } from 'react';
import { DropZone } from './components/DropZone';
import { HistoryPanel } from './components/HistoryPanel';
import { ReadingGuide } from './components/ReadingGuide';
import { ResultCard } from './components/ResultCard';
import { ServerStatus } from './components/ServerStatus';
import { Wordmark } from './components/Wordmark';
import { isAbort, type Prediction, type PredictResponse } from './lib/api';
import { addToHistory, clearHistory, loadHistory, type HistoryEntry } from './lib/history';
import { HEATMAP_OFF, newId, type CheckItem } from './lib/items';
import { makeThumbnail } from './lib/thumb';
import { checkPhotos } from './lib/upload';
import { LIMITS, screenFiles, type Rejection } from './lib/validate';

export const FALLBACK_DISCLAIMER =
  'Experimental demo. This small model was trained on StyleGAN-era faces and is not reliable for ' +
  'modern generators (diffusion models, face swaps) or heavily edited photos. Its scores are not ' +
  'calibrated probabilities. Do not use it to make decisions about people.';

function summarize(results: PredictResponse['results']): string {
  const ok = results.filter((r): r is Prediction => r.ok);
  const ai = ok.filter((r) => r.label === 'ai').length;
  const failed = results.length - ok.length;
  const parts = [`Checked ${ok.length} photo${ok.length === 1 ? '' : 's'}`];
  if (ok.length) parts.push(`${ok.length - ai} look real, ${ai} look AI-generated`);
  if (failed) parts.push(`${failed} could not be checked`);
  return parts.join(': ') + '.';
}

export default function App() {
  const [items, setItems] = useState<CheckItem[]>([]);
  const [history, setHistory] = useState<HistoryEntry[]>(() => loadHistory());
  const [crop, setCrop] = useState(true);
  const [disclaimer, setDisclaimer] = useState(FALLBACK_DISCLAIMER);
  const [rejected, setRejected] = useState<Rejection[]>([]);
  const [announcement, setAnnouncement] = useState('');
  const [error, setError] = useState<string | null>(null);
  const batches = useRef(new Map<string, AbortController>());
  const itemsRef = useRef(items);
  itemsRef.current = items;

  const patch = useCallback((ids: Set<string>, fn: (it: CheckItem) => CheckItem) => {
    setItems((prev) => prev.map((it) => (ids.has(it.id) ? fn(it) : it)));
  }, []);

  const send = useCallback(
    (batch: CheckItem[]) => {
      const ids = new Set(batch.map((b) => b.id));
      const batchId = newId();
      const ctl = new AbortController();
      batches.current.set(batchId, ctl);
      setError(null);
      setAnnouncement(`Checking ${batch.length} photo${batch.length === 1 ? '' : 's'}.`);

      checkPhotos(
        batch.map((b) => b.file),
        {
          crop: batch[0]?.crop,
          signal: ctl.signal,
          onProgress: (p) =>
            patch(ids, (it) => ({ ...it, progress: p, status: p >= 1 ? 'analyzing' : 'uploading' })),
        },
      )
        .then((res) => {
          setDisclaimer(res.disclaimer);
          const byId = new Map(batch.map((b, i) => [b.id, res.results[i]]));
          patch(ids, (it) => {
            const r = byId.get(it.id);
            if (!r) return { ...it, status: 'failed', error: 'The checker skipped this photo.' };
            return r.ok
              ? { ...it, status: 'done', result: r, error: null, progress: 1 }
              : { ...it, status: 'failed', error: r.error.message, result: null };
          });
          setAnnouncement(summarize(res.results));
          void Promise.all(
            batch.map(async (b): Promise<HistoryEntry | null> => {
              const r = byId.get(b.id);
              if (!r?.ok) return null;
              return {
                id: b.id,
                filename: b.file.name,
                label: r.label,
                p_ai: r.p_ai,
                verdict: r.verdict,
                thumb: await makeThumbnail(b.file, r.face.crop_box),
                at: Date.now(),
              };
            }),
          ).then((entries) => {
            const added = entries.filter((e): e is HistoryEntry => e !== null);
            if (added.length) setHistory((prev) => addToHistory(prev, added.reverse()));
          });
        })
        .catch((e: unknown) => {
          const message = isAbort(e) ? 'Canceled.' : e instanceof Error ? e.message : 'Something went wrong.';
          patch(ids, (it) => ({ ...it, status: 'failed', error: message }));
          if (!isAbort(e)) setError(message);
        })
        .finally(() => batches.current.delete(batchId));
    },
    [patch],
  );

  const addFiles = useCallback(
    (files: File[]) => {
      const { accepted, rejected: bad } = screenFiles(files);
      setRejected(bad);
      if (!accepted.length) {
        if (bad.length) setAnnouncement(`${bad.length} file${bad.length === 1 ? ' was' : 's were'} not added.`);
        return;
      }
      const fresh: CheckItem[] = accepted.map((file) => ({
        id: newId(),
        file,
        url: URL.createObjectURL(file),
        crop,
        status: 'uploading',
        progress: 0,
        result: null,
        error: null,
        heatmap: HEATMAP_OFF,
      }));
      setItems((prev) => [...fresh, ...prev]);
      send(fresh);
    },
    [crop, send],
  );

  const remove = useCallback((id: string) => {
    setItems((prev) => {
      const gone = prev.find((it) => it.id === id);
      if (gone) URL.revokeObjectURL(gone.url);
      return prev.filter((it) => it.id !== id);
    });
  }, []);

  const retry = useCallback(
    (id: string) => {
      const it = itemsRef.current.find((x) => x.id === id);
      if (!it) return;
      const again: CheckItem = { ...it, status: 'uploading', progress: 0, error: null, heatmap: HEATMAP_OFF };
      patch(new Set([id]), () => again);
      send([again]);
    },
    [patch, send],
  );

  const toggleHeatmap = useCallback(
    (id: string) => {
      const it = itemsRef.current.find((x) => x.id === id);
      if (!it || it.heatmap.loading) return;
      const one = new Set([id]);
      if (it.heatmap.show || it.heatmap.src) {
        patch(one, (x) => ({ ...x, heatmap: { ...x.heatmap, show: !x.heatmap.show, error: null } }));
        return;
      }
      patch(one, (x) => ({ ...x, heatmap: { ...x.heatmap, loading: true, error: null } }));
      checkPhotos([it.file], { heatmap: true, crop: it.crop })
        .then((res) => {
          const r = res.results[0];
          if (r && !r.ok) throw new Error(r.error.message);
          if (!r?.ok || !r.heatmap_png_b64) throw new Error('The checker did not return a heatmap.');
          const src = `data:image/png;base64,${r.heatmap_png_b64}`;
          patch(one, (x) => ({ ...x, heatmap: { show: true, loading: false, src, error: null } }));
        })
        .catch((e: unknown) => {
          const message = e instanceof Error ? e.message : 'Could not load the heatmap.';
          patch(one, (x) => ({ ...x, heatmap: { ...HEATMAP_OFF, error: message } }));
        });
    },
    [patch],
  );

  const clearResults = useCallback(() => {
    for (const ctl of batches.current.values()) ctl.abort();
    batches.current.clear();
    setItems((prev) => {
      prev.forEach((it) => URL.revokeObjectURL(it.url));
      return [];
    });
    setRejected([]);
    setError(null);
    setAnnouncement('Results cleared.');
  }, []);

  // Paste an image from the clipboard anywhere on the page.
  useEffect(() => {
    const onPaste = (e: ClipboardEvent) => {
      const files = Array.from(e.clipboardData?.files ?? []);
      if (!files.length) return;
      e.preventDefault();
      addFiles(files.map((f, i) => (f.name ? f : new File([f], `pasted-${i + 1}.png`, { type: f.type }))));
    };
    document.addEventListener('paste', onPaste);
    return () => document.removeEventListener('paste', onPaste);
  }, [addFiles]);

  // Free object URLs and stop requests when the page goes away.
  useEffect(
    () => () => {
      itemsRef.current.forEach((it) => URL.revokeObjectURL(it.url));
      for (const ctl of batches.current.values()) ctl.abort();
    },
    [],
  );

  const busy = items.some((it) => it.status === 'uploading' || it.status === 'analyzing');

  return (
    <div className="page">
      <header className="masthead">
        <Wordmark busy={busy} />
        <ServerStatus />
      </header>

      <main id="main">
        <section className="intro" aria-labelledby="intro-title">
          <h2 id="intro-title" className="intro-line">
            Is this face real, or did a computer make it up?
          </h2>
          <p className="disclaimer-short">
            A second opinion from a small, experimental model. It can be wrong, especially on images from
            newer AI tools. <a href="#disclaimer">Read the limits</a>.
          </p>
        </section>

        <section className="upload" aria-label="Add photos">
          <DropZone onFiles={addFiles} />
          <div className="options">
            <label className="switch">
              <input type="checkbox" checked={crop} onChange={(e) => setCrop(e.currentTarget.checked)} />
              <span>Find the face first</span>
            </label>
            <p className="muted option-hint">
              {crop
                ? 'The model checks a square around the largest face it finds.'
                : 'The model checks the whole photo, squeezed to a square.'}
            </p>
          </div>
          {rejected.length > 0 && (
            <div className="rejections" role="alert">
              <p>
                {rejected.length === 1 ? 'One file was' : `${rejected.length} files were`} not added:
              </p>
              <ul>
                {rejected.map((r, i) => (
                  <li key={`${r.name}-${i}`}>
                    <strong>{r.name}</strong>: {r.reason}
                  </li>
                ))}
              </ul>
            </div>
          )}
          {error && (
            <p className="banner-error" role="alert">
              {error}
            </p>
          )}
        </section>

        <p className="visually-hidden" aria-live="polite" data-testid="announcer">
          {announcement}
        </p>

        {items.length > 0 && (
          <section className="results" aria-labelledby="results-title">
            <div className="section-head">
              <h2 id="results-title">
                {items.length} photo{items.length === 1 ? '' : 's'}
              </h2>
              <button type="button" className="btn btn-quiet" onClick={clearResults}>
                Clear results
              </button>
            </div>
            <div className="result-grid">
              {items.map((it) => (
                <ResultCard
                  key={it.id}
                  item={it}
                  onToggleHeatmap={toggleHeatmap}
                  onRemove={remove}
                  onRetry={retry}
                />
              ))}
            </div>
          </section>
        )}

        <ReadingGuide />

        <HistoryPanel
          entries={history}
          onClear={() => {
            clearHistory();
            setHistory([]);
            setAnnouncement('History cleared.');
          }}
        />
      </main>

      <footer className="footer" id="disclaimer">
        <h2>Limits</h2>
        <p>{disclaimer}</p>
        <p className="muted">
          Photos are sent to this site’s server only to be scored and are not stored there. Up to{' '}
          {LIMITS.maxFiles} photos per check. Large photos are shrunk in your browser before they are sent.
        </p>
      </footer>
    </div>
  );
}

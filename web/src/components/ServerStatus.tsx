import { useEffect, useState } from 'react';
import { fetchHealth, isAbort, type Health } from '../lib/api';

type State = { kind: 'checking' } | { kind: 'up'; health: Health } | { kind: 'down' };

export function ServerStatus() {
  const [state, setState] = useState<State>({ kind: 'checking' });

  useEffect(() => {
    const ctl = new AbortController();
    let timer: number | undefined;
    const run = (attempt: number) => {
      fetchHealth(undefined, undefined, ctl.signal)
        .then((health) => setState({ kind: 'up', health }))
        .catch((e: unknown) => {
          if (isAbort(e)) return;
          setState({ kind: 'down' });
          // Back off: 5 s, 10 s, 20 s, then every 60 s.
          timer = window.setTimeout(() => run(attempt + 1), Math.min(60_000, 5_000 * 2 ** attempt));
        });
    };
    run(0);
    return () => {
      ctl.abort();
      window.clearTimeout(timer);
    };
  }, []);

  let text = 'Connecting to the checker';
  if (state.kind === 'up') {
    const v = state.health.model.version;
    text = `Model ${/^\d/.test(v) ? `v${v}` : v} ready`;
  }
  if (state.kind === 'down') text = 'Checker offline';

  return (
    <p className={`status status-${state.kind}`} role="status" data-testid="server-status">
      <span className="status-dot" aria-hidden="true" />
      {text}
    </p>
  );
}

interface Props {
  busy?: boolean;
}

/** reAlity|check, with the bar that doubles as the meter needle. */
export function Wordmark({ busy = false }: Props) {
  return (
    <h1 className={`wordmark${busy ? ' is-busy' : ''}`}>
      <span className="wm-visual" aria-hidden="true">
        <span className="wm-real">
          re<span className="wm-a">A</span>lity
        </span>
        <span className="wm-bar" />
        <span className="wm-check">check</span>
      </span>
      <span className="visually-hidden">reAlity|check</span>
    </h1>
  );
}

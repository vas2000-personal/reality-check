import { useId, useRef, useState, type DragEvent } from 'react';
import { LIMITS, formatBytes } from '../lib/validate';

interface Props {
  onFiles: (files: File[]) => void;
  disabled?: boolean;
}

function hasFiles(e: DragEvent): boolean {
  return Array.from(e.dataTransfer.types).includes('Files');
}

export function DropZone({ onFiles, disabled = false }: Props) {
  const input = useRef<HTMLInputElement>(null);
  const [over, setOver] = useState(false);
  const hintId = useId();

  const onDrop = (e: DragEvent<HTMLDivElement>) => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    setOver(false);
    if (disabled) return;
    onFiles(Array.from(e.dataTransfer.files));
  };

  return (
    <div
      className={`dropzone${over ? ' is-over' : ''}${disabled ? ' is-disabled' : ''}`}
      data-testid="dropzone"
      onDragEnter={(e) => {
        if (hasFiles(e)) {
          e.preventDefault();
          setOver(true);
        }
      }}
      onDragOver={(e) => {
        if (hasFiles(e)) {
          e.preventDefault();
          e.dataTransfer.dropEffect = disabled ? 'none' : 'copy';
        }
      }}
      onDragLeave={(e) => {
        if (!e.currentTarget.contains(e.relatedTarget as Node | null)) setOver(false);
      }}
      onDrop={onDrop}
      onClick={(e) => {
        if (e.target === e.currentTarget && !disabled) input.current?.click();
      }}
    >
      <span className="crop-mark tl" aria-hidden="true" />
      <span className="crop-mark tr" aria-hidden="true" />
      <span className="crop-mark bl" aria-hidden="true" />
      <span className="crop-mark br" aria-hidden="true" />
      <p className="dz-lead">Drop face photos here</p>
      <button
        type="button"
        className="btn btn-primary"
        onClick={() => input.current?.click()}
        disabled={disabled}
        aria-describedby={hintId}
      >
        Choose photos
      </button>
      <p className="dz-hint" id={hintId}>
        JPEG, PNG or WebP, up to {formatBytes(LIMITS.maxBytes)} each and {LIMITS.maxFiles} at a time. You can
        also paste an image.
      </p>
      <input
        ref={input}
        type="file"
        accept="image/jpeg,image/png,image/webp"
        multiple
        hidden
        data-testid="file-input"
        onChange={(e) => {
          const files = Array.from(e.currentTarget.files ?? []);
          e.currentTarget.value = '';
          if (files.length) onFiles(files);
        }}
      />
    </div>
  );
}

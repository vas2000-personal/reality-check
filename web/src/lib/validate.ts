// Client-side checks that mirror the server limits, so people get instant
// feedback. The server enforces the same limits again.

export const LIMITS = {
  maxFiles: 10,
  maxBytes: 10 * 1024 * 1024,
  types: ['image/jpeg', 'image/png', 'image/webp'] as readonly string[],
};

const EXTENSIONS = /\.(jpe?g|png|webp)$/i;

export interface Rejection {
  name: string;
  reason: string;
}

export interface Screened {
  accepted: File[];
  rejected: Rejection[];
}

export function formatBytes(n: number): string {
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${Math.round(n / 1024)} KB`;
  return `${(n / (1024 * 1024)).toFixed(1).replace(/\.0$/, '')} MB`;
}

function typeOk(file: File): boolean {
  if (file.type) return LIMITS.types.includes(file.type.toLowerCase());
  // Some platforms leave type empty; fall back to the extension.
  return EXTENSIONS.test(file.name);
}

/** Split incoming files into ones to send and ones to reject, with a reason each. */
export function screenFiles(files: Iterable<File>, maxFiles: number = LIMITS.maxFiles): Screened {
  const accepted: File[] = [];
  const rejected: Rejection[] = [];
  for (const file of files) {
    const name = file.name || 'Unnamed file';
    if (!typeOk(file)) {
      rejected.push({ name, reason: 'Not a JPEG, PNG or WebP image.' });
    } else if (file.size === 0) {
      rejected.push({ name, reason: 'The file is empty.' });
    } else if (file.size > LIMITS.maxBytes) {
      rejected.push({ name, reason: `Larger than ${formatBytes(LIMITS.maxBytes)}.` });
    } else if (accepted.length >= maxFiles) {
      rejected.push({ name, reason: `Only ${maxFiles} photos can be checked at a time.` });
    } else {
      accepted.push(file);
    }
  }
  return { accepted, rejected };
}

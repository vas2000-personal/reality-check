import type { Label, Verdict } from './api';

/** Score as a whole percent; saturated scores are shown as bounds, not as fake precision. */
export function formatScore(p: number): string {
  const pct = p * 100;
  if (pct < 1) return '<1%';
  if (pct > 99) return '>99%';
  return `${Math.round(pct)}%`;
}

export function headline(label: Label, verdict: Verdict): string {
  if (verdict === 'uncertain') return 'Too close to call';
  if (label === 'ai') return verdict === 'very_likely' ? 'AI-generated' : 'Probably AI-generated';
  return verdict === 'very_likely' ? 'Real photo' : 'Probably a real photo';
}

const WARNINGS: Record<string, string> = {
  no_face_found: 'No face was found, so the whole photo was checked. Results are less meaningful.',
  multiple_faces: 'More than one face was found. Only the largest one was checked.',
  low_resolution: 'The photo is small, so the score is less reliable.',
};

export function warningText(code: string): string {
  return WARNINGS[code] ?? code.replace(/_/g, ' ').replace(/^./, (c) => c.toUpperCase()) + '.';
}

export function relativeTime(at: number, now: number = Date.now()): string {
  const s = Math.max(0, Math.round((now - at) / 1000));
  if (s < 60) return 'just now';
  const m = Math.round(s / 60);
  if (m < 60) return `${m} min ago`;
  const h = Math.round(m / 60);
  if (h < 24) return `${h} h ago`;
  return new Date(at).toLocaleDateString('en-US', { month: 'short', day: 'numeric' });
}

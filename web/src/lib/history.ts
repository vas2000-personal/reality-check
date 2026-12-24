// Recent checks, kept only in this browser (localStorage). Nothing is sent
// anywhere; thumbnails are small JPEG data URLs.

import type { Label, Verdict } from './api';

export interface HistoryEntry {
  id: string;
  filename: string;
  label: Label;
  p_ai: number;
  verdict: Verdict;
  /** ~96 px JPEG data URL, or null if it could not be made or stored. */
  thumb: string | null;
  /** Unix time in ms. */
  at: number;
}

export const HISTORY_KEY = 'reality-check:history:v1';
export const HISTORY_LIMIT = 50;

type Store = Pick<Storage, 'getItem' | 'setItem' | 'removeItem'>;

function defaultStore(): Store | null {
  try {
    return typeof localStorage === 'undefined' ? null : localStorage;
  } catch {
    // Access can throw (e.g. storage disabled in privacy modes).
    return null;
  }
}

function isEntry(v: unknown): v is HistoryEntry {
  if (typeof v !== 'object' || v === null) return false;
  const e = v as Record<string, unknown>;
  return (
    typeof e.id === 'string' &&
    typeof e.filename === 'string' &&
    (e.label === 'ai' || e.label === 'real') &&
    typeof e.p_ai === 'number' &&
    Number.isFinite(e.p_ai) &&
    (e.verdict === 'very_likely' || e.verdict === 'likely' || e.verdict === 'uncertain') &&
    (e.thumb === null || (typeof e.thumb === 'string' && e.thumb.startsWith('data:image/'))) &&
    typeof e.at === 'number'
  );
}

export function loadHistory(store: Store | null = defaultStore()): HistoryEntry[] {
  if (!store) return [];
  try {
    const raw = store.getItem(HISTORY_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw) as unknown;
    if (!Array.isArray(parsed)) return [];
    return parsed.filter(isEntry).slice(0, HISTORY_LIMIT);
  } catch {
    return [];
  }
}

function save(store: Store, entries: HistoryEntry[]): boolean {
  try {
    store.setItem(HISTORY_KEY, JSON.stringify(entries));
    return true;
  } catch {
    return false;
  }
}

/**
 * Add entries (newest first) and persist. If storage is full, older entries
 * are dropped, then thumbnails; the returned list is what was kept in memory.
 */
export function addToHistory(
  current: HistoryEntry[],
  added: HistoryEntry[],
  store: Store | null = defaultStore(),
): HistoryEntry[] {
  const ids = new Set(added.map((e) => e.id));
  let next = [...added, ...current.filter((e) => !ids.has(e.id))].slice(0, HISTORY_LIMIT);
  if (!store) return next;
  if (save(store, next)) return next;
  let keep = next.length;
  while (keep > 1) {
    keep = Math.floor(keep / 2);
    if (save(store, next.slice(0, keep))) return next;
  }
  next = next.map((e) => ({ ...e, thumb: null }));
  save(store, next);
  return next;
}

export function clearHistory(store: Store | null = defaultStore()): void {
  try {
    store?.removeItem(HISTORY_KEY);
  } catch {
    // ignore
  }
}

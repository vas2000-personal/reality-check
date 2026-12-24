import { describe, expect, it } from 'vitest';
import { formatScore, headline, relativeTime, warningText } from '../src/lib/format';
import {
  HISTORY_KEY,
  HISTORY_LIMIT,
  addToHistory,
  clearHistory,
  loadHistory,
  type HistoryEntry,
} from '../src/lib/history';
import { scoredBox } from '../src/lib/items';
import { LIMITS, formatBytes, screenFiles } from '../src/lib/validate';
import { file, prediction } from './fixtures';

function entry(i: number, overrides: Partial<HistoryEntry> = {}): HistoryEntry {
  return {
    id: `id-${i}`,
    filename: `f${i}.jpg`,
    label: i % 2 ? 'ai' : 'real',
    p_ai: i % 2 ? 0.9 : 0.1,
    verdict: 'very_likely',
    thumb: 'data:image/jpeg;base64,AAAA',
    at: 1_700_000_000_000 + i,
    ...overrides,
  };
}

class MemoryStore {
  data = new Map<string, string>();
  quota = Infinity;
  getItem(k: string) {
    return this.data.get(k) ?? null;
  }
  setItem(k: string, v: string) {
    if (v.length > this.quota) throw new DOMException('full', 'QuotaExceededError');
    this.data.set(k, v);
  }
  removeItem(k: string) {
    this.data.delete(k);
  }
}

describe('screenFiles', () => {
  it('accepts JPEG, PNG and WebP', () => {
    const r = screenFiles([file('a.jpg'), file('b.png', 'image/png'), file('c.webp', 'image/webp')]);
    expect(r.accepted).toHaveLength(3);
    expect(r.rejected).toEqual([]);
  });

  it('falls back to the extension when the type is empty', () => {
    const r = screenFiles([file('a.JPEG', ''), file('b.gif', '')]);
    expect(r.accepted.map((f) => f.name)).toEqual(['a.JPEG']);
    expect(r.rejected[0]?.name).toBe('b.gif');
  });

  it('rejects other types, empty and oversized files with a reason', () => {
    const r = screenFiles([
      file('x.gif', 'image/gif'),
      file('notes.txt', 'text/plain'),
      file('empty.jpg', 'image/jpeg', 0),
      file('huge.jpg', 'image/jpeg', LIMITS.maxBytes + 1),
    ]);
    expect(r.accepted).toEqual([]);
    expect(r.rejected.map((x) => x.reason)).toEqual([
      'Not a JPEG, PNG or WebP image.',
      'Not a JPEG, PNG or WebP image.',
      'The file is empty.',
      'Larger than 10 MB.',
    ]);
  });

  it('caps the count', () => {
    const many = Array.from({ length: LIMITS.maxFiles + 2 }, (_, i) => file(`f${i}.jpg`));
    const r = screenFiles(many);
    expect(r.accepted).toHaveLength(LIMITS.maxFiles);
    expect(r.rejected).toHaveLength(2);
    expect(r.rejected[0]?.reason).toMatch(/Only 10 photos/);
  });

  it('formats sizes', () => {
    expect(formatBytes(500)).toBe('500 B');
    expect(formatBytes(2048)).toBe('2 KB');
    expect(formatBytes(5.5 * 1024 * 1024)).toBe('5.5 MB');
    expect(formatBytes(10 * 1024 * 1024)).toBe('10 MB');
  });
});

describe('history', () => {
  it('round-trips through storage, newest first', () => {
    const store = new MemoryStore();
    let list = addToHistory([], [entry(1)], store);
    list = addToHistory(list, [entry(2)], store);
    expect(list.map((e) => e.id)).toEqual(['id-2', 'id-1']);
    expect(loadHistory(store)).toEqual(list);
  });

  it('replaces an entry with the same id', () => {
    const store = new MemoryStore();
    const list = addToHistory([entry(1), entry(2)], [entry(1, { p_ai: 0.5, verdict: 'uncertain' })], store);
    expect(list.map((e) => e.id)).toEqual(['id-1', 'id-2']);
    expect(list[0]?.verdict).toBe('uncertain');
  });

  it(`keeps at most ${HISTORY_LIMIT}`, () => {
    const store = new MemoryStore();
    const old = Array.from({ length: HISTORY_LIMIT }, (_, i) => entry(i));
    const list = addToHistory(old, [entry(999)], store);
    expect(list).toHaveLength(HISTORY_LIMIT);
    expect(list[0]?.id).toBe('id-999');
  });

  it('ignores corrupt or foreign data', () => {
    const store = new MemoryStore();
    store.setItem(HISTORY_KEY, 'not json');
    expect(loadHistory(store)).toEqual([]);
    store.setItem(HISTORY_KEY, JSON.stringify({ a: 1 }));
    expect(loadHistory(store)).toEqual([]);
    store.setItem(
      HISTORY_KEY,
      JSON.stringify([entry(1), { id: 'x' }, entry(2, { thumb: 'javascript:alert(1)' }), entry(3, { label: 'maybe' as never })]),
    );
    expect(loadHistory(store).map((e) => e.id)).toEqual(['id-1']);
  });

  it('survives a full storage by storing fewer entries, then no thumbnails', () => {
    const store = new MemoryStore();
    const one = JSON.stringify([entry(0)]).length;
    store.quota = one * 3;
    const list = addToHistory(
      Array.from({ length: 9 }, (_, i) => entry(i)),
      [entry(100)],
      store,
    );
    expect(list).toHaveLength(10);
    const saved = loadHistory(store);
    expect(saved.length).toBeGreaterThan(0);
    expect(saved.length).toBeLessThan(10);
    expect(saved[0]?.id).toBe('id-100');

    const tiny = new MemoryStore();
    tiny.quota = 10;
    const stripped = addToHistory([], [entry(1)], tiny);
    expect(stripped[0]?.thumb).toBeNull();
  });

  it('works without storage and clears', () => {
    expect(addToHistory([], [entry(1)], null)).toHaveLength(1);
    expect(loadHistory(null)).toEqual([]);
    const store = new MemoryStore();
    addToHistory([], [entry(1)], store);
    clearHistory(store);
    expect(loadHistory(store)).toEqual([]);
  });
});

describe('format', () => {
  it('does not fake precision on saturated scores', () => {
    expect(formatScore(0)).toBe('<1%');
    expect(formatScore(0.004)).toBe('<1%');
    expect(formatScore(0.5)).toBe('50%');
    expect(formatScore(0.996)).toBe('>99%');
    expect(formatScore(1)).toBe('>99%');
  });

  it('writes headlines per verdict', () => {
    expect(headline('ai', 'very_likely')).toBe('AI-generated');
    expect(headline('ai', 'likely')).toBe('Probably AI-generated');
    expect(headline('real', 'very_likely')).toBe('Real photo');
    expect(headline('real', 'likely')).toBe('Probably a real photo');
    expect(headline('real', 'uncertain')).toBe('Too close to call');
  });

  it('explains known warnings and humanizes unknown ones', () => {
    expect(warningText('no_face_found')).toMatch(/No face was found/);
    expect(warningText('new_thing_here')).toBe('New thing here.');
  });

  it('formats relative times', () => {
    const now = Date.UTC(2026, 11, 23, 12);
    expect(relativeTime(now - 5_000, now)).toBe('just now');
    expect(relativeTime(now - 5 * 60_000, now)).toBe('5 min ago');
    expect(relativeTime(now - 3 * 3_600_000, now)).toBe('3 h ago');
    expect(relativeTime(Date.UTC(2026, 10, 2, 12), now)).toBe('Nov 2');
  });

  it('falls back to the whole image when no crop box is known', () => {
    expect(scoredBox(prediction())).toEqual([10, 10, 200, 200]);
    const whole = prediction({ face: { found: false, count: 0, box: null, crop_box: null } });
    expect(scoredBox(whole)).toEqual([0, 0, 256, 256]);
  });
});

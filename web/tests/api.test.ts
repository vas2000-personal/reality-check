import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  ApiError,
  errorFromResponse,
  fetchHealth,
  isAbort,
  normalizeBase,
  predict,
  predictUrl,
} from '../src/lib/api';
import { FakeXHR, MODEL, file, fileError, prediction, response } from './fixtures';

describe('normalizeBase', () => {
  it('defaults to /api', () => {
    expect(normalizeBase(undefined)).toBe('/api');
    expect(normalizeBase('')).toBe('/api');
    expect(normalizeBase('   ')).toBe('/api');
  });

  it('strips trailing slashes', () => {
    expect(normalizeBase('https://x.example/api/')).toBe('https://x.example/api');
    expect(normalizeBase('/backend//')).toBe('/backend');
  });
});

describe('predictUrl', () => {
  it('adds only the options that are set', () => {
    expect(predictUrl('/api')).toBe('/api/predict');
    expect(predictUrl('/api', { heatmap: true })).toBe('/api/predict?heatmap=true');
    expect(predictUrl('/api', { crop: false })).toBe('/api/predict?crop=false');
    expect(predictUrl('/b', { heatmap: true, crop: true })).toBe('/b/predict?heatmap=true&crop=true');
  });
});

describe('errorFromResponse', () => {
  it('uses the structured error body', () => {
    const e = errorFromResponse(413, { error: { code: 'request_too_large', message: 'Too big.' } });
    expect(e).toBeInstanceOf(ApiError);
    expect(e.code).toBe('request_too_large');
    expect(e.message).toBe('Too big.');
    expect(e.status).toBe(413);
  });

  it('falls back to a friendly message and never shows raw bodies', () => {
    const e = errorFromResponse(502, '<html>Bad gateway</html>');
    expect(e.code).toBe('http_error');
    expect(e.message).toMatch(/not running/);
    expect(errorFromResponse(500, undefined).message).toMatch(/hit a problem/);
    expect(errorFromResponse(418, null).message).toBe('The request failed (HTTP 418).');
  });
});

describe('predict', () => {
  beforeEach(() => {
    FakeXHR.instances = [];
    vi.stubGlobal('XMLHttpRequest', FakeXHR);
  });
  afterEach(() => vi.unstubAllGlobals());

  it('posts every file under the "files" field and resolves with the body', async () => {
    const onProgress = vi.fn();
    const p = predict([file('a.jpg'), file('b.png', 'image/png')], { base: '/api', crop: true, onProgress });
    const xhr = FakeXHR.last();
    expect(xhr.method).toBe('POST');
    expect(xhr.url).toBe('/api/predict?crop=true');
    const sent = xhr.body?.getAll('files') as File[];
    expect(sent.map((f) => f.name)).toEqual(['a.jpg', 'b.png']);

    xhr.progress(50, 100);
    expect(onProgress).toHaveBeenLastCalledWith(0.5);
    const body = response([prediction({ filename: 'a.jpg' }), fileError({ filename: 'b.png' })]);
    xhr.respond(200, body);
    await expect(p).resolves.toEqual(body);
    expect(onProgress).toHaveBeenLastCalledWith(1);
  });

  it('rejects with the server error on 4xx', async () => {
    const p = predict([file()], { base: '/api' });
    FakeXHR.last().respond(422, { error: { code: 'too_many_files', message: 'Upload at most 10.' } });
    await expect(p).rejects.toMatchObject({ code: 'too_many_files', message: 'Upload at most 10.', status: 422 });
  });

  it('rejects a 200 with a body it cannot read', async () => {
    const p = predict([file()], { base: '/api' });
    FakeXHR.last().respond(200, { percent_ai: 0.4 });
    await expect(p).rejects.toMatchObject({ code: 'bad_response' });
  });

  it('reports network failures', async () => {
    const p = predict([file()], { base: '/api' });
    FakeXHR.last().fail();
    await expect(p).rejects.toMatchObject({ code: 'network', status: 0 });
  });

  it('aborts through the signal', async () => {
    const ctl = new AbortController();
    const p = predict([file()], { base: '/api', signal: ctl.signal });
    ctl.abort();
    const err = await p.catch((e: unknown) => e);
    expect(isAbort(err)).toBe(true);
    expect(FakeXHR.last().aborted).toBe(true);
  });

  it('does not send when already aborted', async () => {
    const ctl = new AbortController();
    ctl.abort();
    const err = await predict([file()], { base: '/api', signal: ctl.signal }).catch((e: unknown) => e);
    expect(isAbort(err)).toBe(true);
    expect(FakeXHR.instances).toHaveLength(0);
  });
});

describe('fetchHealth', () => {
  const health = { status: 'ok', model: MODEL, backend: 'numpy', device: 'cpu', face_detector: 'haar' };

  it('returns the health body', async () => {
    const f = vi.fn().mockResolvedValue(new Response(JSON.stringify(health), { status: 200 }));
    await expect(fetchHealth('/api', f)).resolves.toEqual(health);
    expect(f).toHaveBeenCalledWith('/api/health', expect.objectContaining({ headers: { Accept: 'application/json' } }));
  });

  it('turns fetch failures into a network error', async () => {
    const f = vi.fn().mockRejectedValue(new TypeError('Failed to fetch'));
    await expect(fetchHealth('/api', f)).rejects.toMatchObject({ code: 'network' });
  });

  it('rejects non-ok and malformed answers', async () => {
    const down = vi.fn().mockResolvedValue(new Response('bad gateway', { status: 502 }));
    await expect(fetchHealth('/api', down)).rejects.toMatchObject({ status: 502 });
    const odd = vi.fn().mockResolvedValue(new Response('{"status":"starting"}', { status: 200 }));
    await expect(fetchHealth('/api', odd)).rejects.toMatchObject({ code: 'bad_response' });
  });
});

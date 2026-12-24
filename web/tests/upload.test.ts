import { describe, expect, it, vi } from 'vitest';
import { ApiError, type PredictOptions, type PredictResponse, type Prediction } from '../src/lib/api';
import {
  TOO_LARGE_MESSAGE,
  UPLOAD,
  checkPhotos,
  packRequests,
  preparePhoto,
  toOriginal,
  type Decoded,
  type Prepared,
} from '../src/lib/upload';

const MB = 1024 * 1024;

function fileOf(size: number, name = 'p.jpg', type = 'image/jpeg'): File {
  return new File([new Uint8Array(size)], name, { type });
}

/** Fake decoder: a photo of the given pixels whose JPEG size scales with area and quality. */
function fakeDecoder(width: number, height: number, bytesPerPixel = 0.5) {
  const encode = vi.fn(async (w: number, h: number, q: number) => new Blob([new Uint8Array(Math.round(w * h * bytesPerPixel * q))]));
  const decode = async (): Promise<Decoded> => ({ width, height, encode, close: () => {} });
  return { decode, encode };
}

function prediction(over: Partial<Prediction> = {}): Prediction {
  return {
    filename: 'x.jpg',
    ok: true,
    label: 'ai',
    p_ai: 0.9,
    confidence: 0.9,
    verdict: 'very_likely',
    explanation: '',
    face: { found: true, count: 1, box: [100, 200, 300, 300], crop_box: [0, 50, 1000, 1050] },
    image: { format: 'JPEG', width: 2048, height: 1536 },
    warnings: [],
    ...over,
  };
}

function response(n: number): PredictResponse {
  return {
    model: { name: 'm', version: '1', sha256: 'x' },
    disclaimer: 'd',
    results: Array.from({ length: n }, (_, i) => prediction({ filename: `r${i}` })),
  };
}

describe('preparePhoto', () => {
  it('sends small photos unchanged', async () => {
    const { decode, encode } = fakeDecoder(1200, 900);
    const f = fileOf(800_000);
    const p = await preparePhoto(f, decode);
    expect(p.file).toBe(f);
    expect(p.scale).toBe(1);
    expect(encode).not.toHaveBeenCalled();
  });

  it('downscales a large photo to 2048 px as JPEG', async () => {
    const { decode, encode } = fakeDecoder(8000, 6000, 0.6);
    const p = await preparePhoto(fileOf(8 * MB, 'big.png', 'image/png'), decode);
    expect(encode).toHaveBeenCalledWith(2048, 1536, 0.9);
    expect(p.file.type).toBe('image/jpeg');
    expect(p.file.name).toBe('big.jpg');
    expect(p.file.size).toBeLessThanOrEqual(UPLOAD.maxRequestBytes);
    expect(p.scale).toBeCloseTo(8000 / 2048);
    expect(p.original).toEqual({ width: 8000, height: 6000 });
  });

  it('re-encodes a heavy photo even when it is small in pixels', async () => {
    const { decode, encode } = fakeDecoder(2000, 1500, 0.4);
    const p = await preparePhoto(fileOf(6 * MB), decode);
    expect(encode).toHaveBeenCalledWith(2000, 1500, 0.9);
    expect(p.scale).toBe(1);
    expect(p.file.size).toBeLessThan(6 * MB);
  });

  it('steps down quality and size until the photo fits', async () => {
    const { decode, encode } = fakeDecoder(6000, 6000, 2);
    const p = await preparePhoto(fileOf(9 * MB), decode);
    expect(encode.mock.calls.map((c) => c[0])).toEqual([2048, 2048, 1536]);
    expect(p.file.size).toBeLessThanOrEqual(UPLOAD.maxRequestBytes);
  });

  it('falls back to the original when the browser cannot decode it', async () => {
    const f = fileOf(1000);
    const p = await preparePhoto(f, async () => null);
    expect(p).toEqual({ file: f, scale: 1, original: null });
  });
});

describe('packRequests', () => {
  it('keeps each request under the byte limit, in order', () => {
    expect(packRequests([3, 3, 3, 1, 5], 6, 10)).toEqual([[0, 1], [2, 3], [4]]);
  });

  it('respects the file count limit', () => {
    expect(packRequests([1, 1, 1], 100, 2)).toEqual([[0, 1], [2]]);
  });

  it('puts an oversized item alone', () => {
    expect(packRequests([9, 1], 4, 10)).toEqual([[0], [1]]);
  });
});

describe('toOriginal', () => {
  it('maps boxes and size back to the original photo', () => {
    const prep: Prepared = { file: fileOf(1), scale: 2, original: { width: 4096, height: 3072 } };
    const r = toOriginal(prediction(), prep);
    expect(r.ok && r.face.box).toEqual([200, 400, 600, 600]);
    expect(r.ok && r.face.crop_box).toEqual([0, 100, 2000, 2100]);
    expect(r.ok && r.image).toMatchObject({ width: 4096, height: 3072 });
  });

  it('leaves unscaled results alone', () => {
    const p = prediction();
    expect(toOriginal(p, { file: fileOf(1), scale: 1, original: { width: 1, height: 1 } })).toBe(p);
  });
});

describe('checkPhotos', () => {
  const same = async (f: File): Promise<Prepared> => ({ file: f, scale: 1, original: null });

  it('splits photos into requests under the limit and keeps their order and names', async () => {
    const files = [fileOf(3 * MB, 'a.jpg'), fileOf(3 * MB, 'b.jpg'), fileOf(MB, 'c.jpg')];
    const send = vi.fn(async (fs: File[], _o?: PredictOptions) => response(fs.length));
    const res = await checkPhotos(files, { send, prepare: same, shrink: true });
    expect(send.mock.calls.map((c) => c[0].map((f) => f.name))).toEqual([['a.jpg'], ['b.jpg', 'c.jpg']]);
    expect(res.results.map((r) => r.filename)).toEqual(['a.jpg', 'b.jpg', 'c.jpg']);
    for (const call of send.mock.calls) {
      expect(call[0].reduce((n, f) => n + f.size, 0)).toBeLessThanOrEqual(UPLOAD.maxRequestBytes);
    }
  });

  it('reports progress across all requests', async () => {
    const seen: number[] = [];
    const send = vi.fn(async (fs: File[], o?: PredictOptions) => {
      o?.onProgress?.(1);
      return response(fs.length);
    });
    await checkPhotos([fileOf(3 * MB), fileOf(3 * MB)], { send, prepare: same, shrink: true, onProgress: (p) => seen.push(p) });
    expect(seen).toEqual([0.5, 1, 1]);
  });

  it('fails a photo that is still too large without sending it', async () => {
    const send = vi.fn(async (fs: File[]) => response(fs.length));
    const res = await checkPhotos([fileOf(5 * MB, 'huge.jpg'), fileOf(MB, 'ok.jpg')], { send, prepare: same, shrink: true });
    expect(send).toHaveBeenCalledTimes(1);
    expect(res.results[0]).toMatchObject({ ok: false, status: 413, error: { message: TOO_LARGE_MESSAGE } });
    expect(res.results[1]?.ok).toBe(true);
  });

  it('rejects with a clear message when the only request is too large for the host', async () => {
    const send = vi.fn(async () => {
      throw new ApiError('http_error', 'whatever', 413);
    });
    await expect(checkPhotos([fileOf(MB)], { send, prepare: same, shrink: true })).rejects.toMatchObject({
      status: 413,
      message: TOO_LARGE_MESSAGE,
    });
  });

  it('marks only the photos of a failed request when others succeed', async () => {
    let n = 0;
    const send = vi.fn(async (fs: File[]) => {
      n += 1;
      if (n === 1) throw new ApiError('network', 'offline', 0);
      return response(fs.length);
    });
    const res = await checkPhotos([fileOf(3 * MB, 'a.jpg'), fileOf(3 * MB, 'b.jpg')], { send, prepare: same, shrink: true });
    expect(res.results[0]).toMatchObject({ ok: false, error: { message: 'offline' } });
    expect(res.results[1]?.ok).toBe(true);
  });

  it('passes options through and stops on abort', async () => {
    const ctl = new AbortController();
    const send = vi.fn(async (_fs: File[], o?: PredictOptions) => {
      expect(o?.heatmap).toBe(true);
      ctl.abort();
      throw new DOMException('Aborted', 'AbortError');
    });
    await expect(
      checkPhotos([fileOf(MB)], { send, prepare: same, shrink: true, heatmap: true, signal: ctl.signal }),
    ).rejects.toThrow('Aborted');
  });

  it('prepares photos one at a time so only one is decoded at once', async () => {
    let inFlight = 0;
    let peak = 0;
    const prepare = async (f: File): Promise<Prepared> => {
      inFlight += 1;
      peak = Math.max(peak, inFlight);
      await new Promise((r) => setTimeout(r, 5));
      inFlight -= 1;
      return { file: f, scale: 1, original: null };
    };
    const send = vi.fn(async (fs: File[], _o?: PredictOptions) => response(fs.length));
    const files = Array.from({ length: 5 }, (_, i) => fileOf(MB / 4, `p${i}.jpg`));
    const res = await checkPhotos(files, { send, prepare, shrink: true });
    expect(peak).toBe(1);
    expect(res.results.map((r) => r.filename)).toEqual(files.map((f) => f.name));
  });

  it('sends photos as picked, in one request, when the host has no body limit', async () => {
    const prepare = vi.fn(same);
    const send = vi.fn(async (fs: File[], _o?: PredictOptions) => response(fs.length));
    const files = [fileOf(3 * MB, 'a.png', 'image/png'), fileOf(3 * MB, 'b.jpg'), fileOf(5 * MB, 'c.jpg')];
    const res = await checkPhotos(files, { send, prepare, shrink: false });
    expect(prepare).not.toHaveBeenCalled();
    expect(send).toHaveBeenCalledTimes(1);
    expect(send.mock.calls[0]?.[0]).toEqual(files);
    expect(res.results.every((r) => r.ok)).toBe(true);
  });

  it('does not shrink unless the build asks for it', async () => {
    const prepare = vi.fn(same);
    const send = vi.fn(async (fs: File[], _o?: PredictOptions) => response(fs.length));
    await checkPhotos([fileOf(3 * MB, 'big.png', 'image/png')], { send, prepare });
    expect(prepare).not.toHaveBeenCalled();
  });
});

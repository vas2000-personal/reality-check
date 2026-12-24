// Prepares photos for upload and splits them into requests small enough for
// hosts with a request body limit (Vercel Functions reject bodies over
// 4.5 MB). Large photos are shrunk in the browser first; scores come back in
// the coordinates of the original photo, so the rest of the page does not
// need to know.

import {
  ApiError,
  isAbort,
  predict,
  type Box,
  type FileError,
  type FileResult,
  type PredictOptions,
  type PredictResponse,
  type Prediction,
} from './api';

/**
 * True when the API sits behind a request body limit (the Vercel build sets
 * VITE_SHRINK_UPLOADS=1). Elsewhere photos are sent as picked, so the web UI
 * scores them exactly as the API does for any other client.
 */
export const SHRINK_UPLOADS = import.meta.env.VITE_SHRINK_UPLOADS === '1';

export const UPLOAD = {
  /** Largest request body we send, leaving room for multipart framing under 4.5 MB. */
  maxRequestBytes: 4 * 1024 * 1024,
  /** Photos with a longer side than this are downscaled before upload. */
  maxSide: 2048,
  /** Photos larger than this are re-encoded even when small in pixels. */
  reencodeAboveBytes: 2.5 * 1024 * 1024,
  /** Tried in order until the photo fits. */
  attempts: [
    { side: 2048, quality: 0.9 },
    { side: 2048, quality: 0.8 },
    { side: 1536, quality: 0.8 },
    { side: 1024, quality: 0.8 },
  ],
};

export const TOO_LARGE_MESSAGE =
  'This photo is too large to upload, even after shrinking it. Try a smaller photo (under 4 MB).';

/** What was sent for one photo, and how to map results back to the original. */
export interface Prepared {
  file: File;
  /** Original size divided by sent size (1 when sent unchanged). */
  scale: number;
  original: { width: number; height: number } | null;
}

export interface Decoded {
  width: number;
  height: number;
  /** Draw the photo at the given size and encode it as JPEG. */
  encode: (width: number, height: number, quality: number) => Promise<Blob | null>;
  close: () => void;
}

/** Browser decoder: EXIF orientation applied, the same way the server reads photos. */
export async function decodeInBrowser(file: Blob): Promise<Decoded | null> {
  let bitmap: ImageBitmap;
  try {
    bitmap = await createImageBitmap(file, { imageOrientation: 'from-image' });
  } catch {
    return null;
  }
  return {
    width: bitmap.width,
    height: bitmap.height,
    encode: async (w, h, quality) => {
      const canvas = document.createElement('canvas');
      canvas.width = w;
      canvas.height = h;
      const ctx = canvas.getContext('2d');
      if (!ctx) return null;
      ctx.fillStyle = '#fff';
      ctx.fillRect(0, 0, w, h);
      ctx.imageSmoothingQuality = 'high';
      ctx.drawImage(bitmap, 0, 0, w, h);
      return new Promise((resolve) => canvas.toBlob(resolve, 'image/jpeg', quality));
    },
    close: () => bitmap.close(),
  };
}

function jpegName(name: string): string {
  const base = name.replace(/\.[^./\\]+$/, '');
  return `${base || 'photo'}.jpg`;
}

/**
 * Shrink a photo when it is bigger than the server needs (longest side over
 * 2048 px) or too heavy to send. Small photos are sent unchanged, so their
 * scores match uploads made with other tools.
 */
export async function preparePhoto(
  file: File,
  decode: (f: Blob) => Promise<Decoded | null> = decodeInBrowser,
): Promise<Prepared> {
  const decoded = await decode(file);
  if (!decoded) return { file, scale: 1, original: null };
  try {
    const { width, height } = decoded;
    const original = { width, height };
    const longest = Math.max(width, height);
    if (longest <= UPLOAD.maxSide && file.size <= UPLOAD.reencodeAboveBytes) {
      return { file, scale: 1, original };
    }
    let best: Prepared | null = null;
    for (const { side, quality } of UPLOAD.attempts) {
      const s = Math.min(1, side / longest);
      const w = Math.max(1, Math.round(width * s));
      const h = Math.max(1, Math.round(height * s));
      const blob = await decoded.encode(w, h, quality);
      if (!blob) break;
      best = {
        file: new File([blob], jpegName(file.name), { type: 'image/jpeg' }),
        scale: width / w,
        original,
      };
      if (blob.size <= UPLOAD.maxRequestBytes) break;
    }
    // Keep the original if re-encoding did not help.
    return best && best.file.size < file.size ? best : { file, scale: 1, original };
  } finally {
    decoded.close();
  }
}

/** Group item indexes into requests whose total size stays under the limit, in order. */
export function packRequests(sizes: number[], limit: number, maxFiles: number): number[][] {
  const groups: number[][] = [];
  let current: number[] = [];
  let total = 0;
  sizes.forEach((size, i) => {
    if (current.length && (total + size > limit || current.length >= maxFiles)) {
      groups.push(current);
      current = [];
      total = 0;
    }
    current.push(i);
    total += size;
  });
  if (current.length) groups.push(current);
  return groups;
}

function scaleBox(box: Box | null, s: number, maxW: number, maxH: number): Box | null {
  if (!box) return null;
  const [a, b, c, d] = box;
  return [
    Math.min(maxW, Math.round(a * s)),
    Math.min(maxH, Math.round(b * s)),
    Math.min(maxW, Math.round(c * s)),
    Math.min(maxH, Math.round(d * s)),
  ];
}

/** Map a result for a downscaled upload back to the original photo. */
export function toOriginal(result: FileResult, prep: Prepared): FileResult {
  if (!result.ok || prep.scale === 1 || !prep.original) return result;
  const p: Prediction = result;
  const s = prep.scale;
  const { width, height } = prep.original;
  return {
    ...p,
    face: {
      ...p.face,
      // box is [x, y, w, h]; crop_box is [left, top, right, bottom].
      box: scaleBox(p.face.box, s, width, height),
      crop_box: scaleBox(p.face.crop_box, s, width, height),
    },
    image: { ...p.image, width, height },
  };
}

function failure(filename: string, err: ApiError): FileError {
  return { filename, ok: false, status: err.status, error: { code: err.code, message: err.message } };
}

export interface CheckOptions extends Omit<PredictOptions, 'onProgress'> {
  onProgress?: (fraction: number) => void;
  maxFiles?: number;
  send?: typeof predict;
  prepare?: (file: File) => Promise<Prepared>;
  /** Shrink and split for a body-limited host. Defaults to SHRINK_UPLOADS. */
  shrink?: boolean;
}

/**
 * Score photos, shrinking and splitting them as needed. Resolves with one
 * result per photo, in order. A request that fails marks only its own photos
 * as failed; if every request fails, rejects with the first error.
 */
export async function checkPhotos(files: File[], opts: CheckOptions = {}): Promise<PredictResponse> {
  const { send = predict, prepare = (f: File) => preparePhoto(f), maxFiles = 10, onProgress, shrink = SHRINK_UPLOADS, ...rest } = opts;
  const limit = shrink ? UPLOAD.maxRequestBytes : Number.POSITIVE_INFINITY;
  // One at a time: each photo is decoded at full size, and ten large photos
  // decoded together can exhaust a phone browser's memory.
  const prepared: Prepared[] = [];
  for (const f of files) {
    if (opts.signal?.aborted) throw new DOMException('Aborted', 'AbortError');
    prepared.push(shrink ? await prepare(f) : { file: f, scale: 1, original: null });
  }
  if (opts.signal?.aborted) throw new DOMException('Aborted', 'AbortError');

  const results: (FileResult | undefined)[] = new Array(files.length);
  const sendable: number[] = [];
  prepared.forEach((p, i) => {
    if (p.file.size > limit) {
      results[i] = failure(files[i]?.name ?? p.file.name, new ApiError('request_too_large', TOO_LARGE_MESSAGE, 413));
    } else {
      sendable.push(i);
    }
  });

  const groups = packRequests(
    sendable.map((i) => prepared[i]?.file.size ?? 0),
    limit,
    maxFiles,
  ).map((g) => g.map((k) => sendable[k] as number));
  const totalBytes = sendable.reduce((n, i) => n + (prepared[i]?.file.size ?? 0), 0) || 1;
  let doneBytes = 0;
  let head: PredictResponse | null = null;
  let firstError: unknown = null;

  for (const group of groups) {
    const groupFiles = group.map((i) => (prepared[i] as Prepared).file);
    const groupBytes = groupFiles.reduce((n, f) => n + f.size, 0);
    try {
      const res = await send(groupFiles, {
        ...rest,
        onProgress: (p) => onProgress?.(Math.min(1, (doneBytes + p * groupBytes) / totalBytes)),
      });
      head ??= res;
      group.forEach((i, k) => {
        const r = res.results[k];
        if (r) results[i] = toOriginal({ ...r, filename: files[i]?.name ?? r.filename }, prepared[i] as Prepared);
      });
    } catch (e) {
      if (isAbort(e)) throw e;
      firstError ??= e;
      const err =
        e instanceof ApiError
          ? e.status === 413 && shrink
            ? new ApiError(e.code, TOO_LARGE_MESSAGE, 413)
            : e
          : new ApiError('error', 'Something went wrong.', 0);
      for (const i of group) results[i] = failure(files[i]?.name ?? 'photo', err);
    }
    doneBytes += groupBytes;
  }

  if (!head) {
    if (shrink && firstError instanceof ApiError && firstError.status === 413) {
      throw new ApiError(firstError.code, TOO_LARGE_MESSAGE, 413);
    }
    throw firstError ?? new ApiError('request_too_large', TOO_LARGE_MESSAGE, 413);
  }
  onProgress?.(1);
  return {
    ...head,
    results: results.map(
      (r, i) => r ?? failure(files[i]?.name ?? 'photo', new ApiError('skipped', 'The checker skipped this photo.', 0)),
    ),
  };
}

// Client for the reAlity|check API (see api/README.md for the contract).

export type Label = 'ai' | 'real';
export type Verdict = 'very_likely' | 'likely' | 'uncertain';
export type Box = [number, number, number, number];

export interface ModelInfo {
  name: string;
  version: string;
  sha256: string;
}

export interface Health {
  status: 'ok';
  model: ModelInfo;
  backend: string;
  device: string;
  face_detector: string;
}

export interface FaceInfo {
  found: boolean;
  count: number;
  /** Detected face [x, y, w, h] in original-image pixels. */
  box: Box | null;
  /** Region that was scored [left, top, right, bottom] in original-image pixels. */
  crop_box: Box | null;
}

export interface ImageMeta {
  format: string;
  width: number;
  height: number;
}

export interface Prediction {
  filename: string;
  ok: true;
  label: Label;
  p_ai: number;
  confidence: number;
  verdict: Verdict;
  explanation: string;
  face: FaceInfo;
  image: ImageMeta;
  heatmap_png_b64?: string | null;
  warnings: string[];
}

export interface FileError {
  filename: string;
  ok: false;
  status: number;
  error: { code: string; message: string };
}

export type FileResult = Prediction | FileError;

export interface PredictResponse {
  model: ModelInfo;
  disclaimer: string;
  results: FileResult[];
}

export interface PredictOptions {
  heatmap?: boolean;
  /** Override server-side face cropping. Undefined uses the server default. */
  crop?: boolean;
  signal?: AbortSignal;
  /** Upload progress, 0..1. */
  onProgress?: (fraction: number) => void;
  base?: string;
}

export class ApiError extends Error {
  readonly code: string;
  readonly status: number;

  constructor(code: string, message: string, status: number) {
    super(message);
    this.name = 'ApiError';
    this.code = code;
    this.status = status;
  }
}

export function normalizeBase(raw: string | undefined): string {
  const value = (raw ?? '').trim().replace(/\/+$/, '');
  return value === '' ? '/api' : value;
}

export const API_BASE = normalizeBase(import.meta.env.VITE_API_BASE as string | undefined);

export function predictUrl(base: string, opts: Pick<PredictOptions, 'heatmap' | 'crop'> = {}): string {
  const params = new URLSearchParams();
  if (opts.heatmap) params.set('heatmap', 'true');
  if (opts.crop !== undefined) params.set('crop', String(opts.crop));
  const query = params.toString();
  return `${base}/predict${query ? `?${query}` : ''}`;
}

const FALLBACK_MESSAGES: Record<number, string> = {
  413: 'This upload is too large for the server. Try fewer or smaller photos (under 4 MB each).',
  422: 'The server could not read that upload. Try again with JPEG, PNG or WebP photos.',
  429: 'Too many checks at once. Wait a moment and try again.',
  502: 'The checker is not running right now. Try again in a minute.',
  503: 'The checker is not running right now. Try again in a minute.',
  504: 'The checker took too long to answer. Try again with fewer photos.',
};

export const NETWORK_MESSAGE = 'Could not reach the checker. Check your connection and try again.';

/** Turn a non-2xx response body into an ApiError, never leaking raw bodies to the UI. */
export function errorFromResponse(status: number, body: unknown): ApiError {
  if (isRecord(body) && isRecord(body.error)) {
    const { code, message } = body.error;
    if (typeof code === 'string' && typeof message === 'string') {
      return new ApiError(code, message, status);
    }
  }
  const message =
    FALLBACK_MESSAGES[status] ??
    (status >= 500
      ? 'The checker hit a problem. Try again in a minute.'
      : `The request failed (HTTP ${status}).`);
  return new ApiError('http_error', message, status);
}

export function isPredictResponse(body: unknown): body is PredictResponse {
  return (
    isRecord(body) &&
    typeof body.disclaimer === 'string' &&
    isRecord(body.model) &&
    Array.isArray(body.results) &&
    body.results.every((r) => isRecord(r) && typeof r.ok === 'boolean' && typeof r.filename === 'string')
  );
}

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === 'object' && v !== null;
}

function parseJson(text: string): unknown {
  try {
    return JSON.parse(text) as unknown;
  } catch {
    return undefined;
  }
}

/**
 * POST photos to /predict. Uses XMLHttpRequest because fetch cannot report
 * upload progress. Resolves with the parsed body; per-file failures are
 * entries with ok: false (the request itself still succeeds).
 */
export function predict(files: File[], opts: PredictOptions = {}): Promise<PredictResponse> {
  const url = predictUrl(opts.base ?? API_BASE, opts);
  const form = new FormData();
  for (const f of files) form.append('files', f, f.name);

  return new Promise((resolve, reject) => {
    if (opts.signal?.aborted) {
      reject(new DOMException('Aborted', 'AbortError'));
      return;
    }
    const xhr = new XMLHttpRequest();
    xhr.open('POST', url);
    xhr.responseType = 'text';
    xhr.setRequestHeader('Accept', 'application/json');

    const onAbort = () => xhr.abort();
    opts.signal?.addEventListener('abort', onAbort, { once: true });
    const done = () => opts.signal?.removeEventListener('abort', onAbort);

    xhr.upload.onprogress = (e: ProgressEvent) => {
      if (e.lengthComputable && e.total > 0) opts.onProgress?.(Math.min(1, e.loaded / e.total));
    };
    xhr.onload = () => {
      done();
      const body = parseJson(xhr.responseText);
      if (xhr.status >= 200 && xhr.status < 300) {
        if (isPredictResponse(body)) {
          opts.onProgress?.(1);
          resolve(body);
        } else {
          reject(new ApiError('bad_response', 'The checker sent an answer this page cannot read.', xhr.status));
        }
        return;
      }
      reject(errorFromResponse(xhr.status, body));
    };
    xhr.onerror = () => {
      done();
      reject(new ApiError('network', NETWORK_MESSAGE, 0));
    };
    xhr.ontimeout = () => {
      done();
      reject(new ApiError('timeout', FALLBACK_MESSAGES[504] ?? NETWORK_MESSAGE, 0));
    };
    xhr.onabort = () => {
      done();
      reject(new DOMException('Aborted', 'AbortError'));
    };
    xhr.timeout = 120_000;
    xhr.send(form);
  });
}

export async function fetchHealth(
  base: string = API_BASE,
  fetchImpl: typeof fetch = fetch,
  signal?: AbortSignal,
): Promise<Health> {
  let res: Response;
  try {
    res = await fetchImpl(`${base}/health`, { headers: { Accept: 'application/json' }, signal });
  } catch (e) {
    if (e instanceof DOMException && e.name === 'AbortError') throw e;
    throw new ApiError('network', NETWORK_MESSAGE, 0);
  }
  const body = parseJson(await res.text());
  if (!res.ok) throw errorFromResponse(res.status, body);
  if (!isRecord(body) || body.status !== 'ok' || !isRecord(body.model)) {
    throw new ApiError('bad_response', 'The checker sent an answer this page cannot read.', res.status);
  }
  return body as unknown as Health;
}

export function isAbort(e: unknown): boolean {
  return e instanceof DOMException && e.name === 'AbortError';
}

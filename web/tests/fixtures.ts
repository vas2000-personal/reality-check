import type { FileError, Prediction, PredictResponse } from '../src/lib/api';

export const MODEL = { name: 'verifier-cnn', version: 'v0', sha256: 'abc123' };

export function prediction(overrides: Partial<Prediction> = {}): Prediction {
  return {
    filename: 'face.jpg',
    ok: true,
    label: 'ai',
    p_ai: 0.97,
    confidence: 0.97,
    verdict: 'very_likely',
    explanation: 'Very likely AI-generated.',
    face: { found: true, count: 1, box: [40, 40, 120, 120], crop_box: [10, 10, 200, 200] },
    image: { format: 'JPEG', width: 256, height: 256 },
    heatmap_png_b64: null,
    warnings: [],
    ...overrides,
  };
}

export function fileError(overrides: Partial<FileError> = {}): FileError {
  return {
    filename: 'notes.txt',
    ok: false,
    status: 415,
    error: { code: 'unsupported_media_type', message: 'Only JPEG, PNG and WebP images are accepted.' },
    ...overrides,
  };
}

export function response(results: PredictResponse['results']): PredictResponse {
  return { model: MODEL, disclaimer: 'Test disclaimer.', results };
}

export function file(name = 'face.jpg', type = 'image/jpeg', size = 1024): File {
  return new File([new Uint8Array(size)], name, { type });
}

type Listener = () => void;

/** Minimal XMLHttpRequest stand-in that records requests and lets tests reply. */
export class FakeXHR {
  static instances: FakeXHR[] = [];
  method = '';
  url = '';
  headers: Record<string, string> = {};
  body: FormData | null = null;
  status = 0;
  responseText = '';
  responseType = '';
  timeout = 0;
  aborted = false;
  upload: { onprogress: ((e: ProgressEvent) => void) | null } = { onprogress: null };
  onload: Listener | null = null;
  onerror: Listener | null = null;
  onabort: Listener | null = null;
  ontimeout: Listener | null = null;

  constructor() {
    FakeXHR.instances.push(this);
  }

  open(method: string, url: string) {
    this.method = method;
    this.url = url;
  }

  setRequestHeader(k: string, v: string) {
    this.headers[k] = v;
  }

  send(body: FormData) {
    this.body = body;
  }

  abort() {
    this.aborted = true;
    this.onabort?.();
  }

  progress(loaded: number, total: number) {
    this.upload.onprogress?.({ lengthComputable: true, loaded, total } as ProgressEvent);
  }

  respond(status: number, body: unknown) {
    this.status = status;
    this.responseText = typeof body === 'string' ? body : JSON.stringify(body);
    this.onload?.();
  }

  fail() {
    this.onerror?.();
  }

  static last(): FakeXHR {
    const x = FakeXHR.instances.at(-1);
    if (!x) throw new Error('no XHR was created');
    return x;
  }
}

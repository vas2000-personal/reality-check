import type { Box, Prediction } from './api';

export interface HeatmapState {
  show: boolean;
  loading: boolean;
  src: string | null;
  error: string | null;
}

export type ItemStatus = 'uploading' | 'analyzing' | 'done' | 'failed';

/** One photo on the page and everything known about it. */
export interface CheckItem {
  id: string;
  file: File;
  /** Object URL for the local preview. */
  url: string;
  /** Face-crop setting used for this photo (re-used for its heatmap). */
  crop: boolean;
  status: ItemStatus;
  /** Upload progress of the batch it was sent in, 0..1. */
  progress: number;
  result: Prediction | null;
  error: string | null;
  heatmap: HeatmapState;
}

export const HEATMAP_OFF: HeatmapState = { show: false, loading: false, src: null, error: null };

let counter = 0;
export function newId(): string {
  counter += 1;
  const rand =
    typeof crypto !== 'undefined' && 'randomUUID' in crypto
      ? crypto.randomUUID().slice(0, 8)
      : Math.random().toString(36).slice(2, 10);
  return `${Date.now().toString(36)}-${counter}-${rand}`;
}

/** Region the model scored, as [left, top, right, bottom]; whole image if unknown. */
export function scoredBox(p: Prediction): Box {
  return p.face.crop_box ?? [0, 0, p.image.width, p.image.height];
}

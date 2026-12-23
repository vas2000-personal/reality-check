import type { Box } from './api';

/**
 * Make a small square JPEG data URL for the history strip, cropped to the
 * scored region when one is known. Returns null if the browser cannot decode.
 */
export async function makeThumbnail(file: Blob, crop: Box | null, size = 96): Promise<string | null> {
  try {
    const bitmap = await createImageBitmap(file, { imageOrientation: 'from-image' });
    const [l, t, r, b] = crop ?? [0, 0, bitmap.width, bitmap.height];
    const w = r - l;
    const h = b - t;
    const side = Math.min(w, h);
    const sx = l + (w - side) / 2;
    const sy = t + (h - side) / 2;
    const canvas = document.createElement('canvas');
    canvas.width = size;
    canvas.height = size;
    const ctx = canvas.getContext('2d');
    if (!ctx) return null;
    ctx.drawImage(bitmap, sx, sy, side, side, 0, 0, size, size);
    bitmap.close();
    return canvas.toDataURL('image/jpeg', 0.72);
  } catch {
    return null;
  }
}

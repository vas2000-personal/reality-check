import { fileURLToPath } from 'node:url';

const fixtures = new URL('../../api/tests/fixtures/', import.meta.url);

export const REAL_PHOTO = fileURLToPath(new URL('real/bill_clinton.jpg', fixtures));
export const AI_PHOTO = fileURLToPath(new URL('ai/tpdne_1.jpg', fixtures));

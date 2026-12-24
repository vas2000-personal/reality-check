/// <reference types="vite/client" />

interface ImportMetaEnv {
  /** API base URL, e.g. https://api.example.com/api. Defaults to /api (same origin). */
  readonly VITE_API_BASE?: string;
  readonly VITE_SHRINK_UPLOADS?: string;
}

interface ImportMeta {
  readonly env: ImportMetaEnv;
}

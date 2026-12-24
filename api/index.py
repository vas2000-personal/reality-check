"""Vercel Python function entry point: serves the FastAPI app under /api and /predict.

Vercel routes requests here (see ../vercel.json). The package lives in
src/, which is not installed on Vercel, so put it on the import path.
"""

from __future__ import annotations

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from reality_api.main import app  # noqa: E402

__all__ = ["app"]

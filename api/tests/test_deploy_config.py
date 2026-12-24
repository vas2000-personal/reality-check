"""Deployment config must fit the API's own limits."""

from __future__ import annotations

import re

import pytest

from reality_api.config import API_ROOT, Settings

COMPOSE = API_ROOT.parent / "deploy" / "compose.yaml"
UNITS = {"k": 1024, "m": 1024**2, "g": 1024**3}

pytestmark = pytest.mark.skipif(not COMPOSE.exists(), reason="deploy/ not in this build context")


def test_tmpfs_holds_largest_allowed_request() -> None:
    # Starlette spools multipart files over 1 MB to /tmp. With /tmp too small a
    # valid 10 x 10 MB batch failed with "There was an error parsing the body".
    m = re.search(r"/tmp:size=(\d+)([kmg])", COMPOSE.read_text())
    assert m, "compose.yaml must size the /tmp tmpfs"
    size = int(m.group(1)) * UNITS[m.group(2)]
    assert size >= Settings().max_body_bytes


def test_image_tag_has_no_stale_default() -> None:
    assert re.search(r"image: reality-check-api:\$\{RC_IMAGE_TAG:\?", COMPOSE.read_text())


def test_deployed_api_hides_docs() -> None:
    # The schema maps every route; the public deploy should not serve it.
    assert re.search(r"RC_DOCS_ENABLED:\s*\"?false\"?", COMPOSE.read_text())

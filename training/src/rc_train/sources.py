"""Dataset registry: where each source comes from and under which terms.

Only public research datasets; no scraping. Every source here is limited to
non-commercial research use by at least one upstream license, which is how
reAlity|check (a free, non-commercial demo) uses them. Re-check before any
commercial use. Details and caveats: docs/MODEL-V1.md.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

# Average stored PNG size (RGB, short side 256), measured on a sample.
AVG_STORED_BYTES = 130_000


@dataclass(frozen=True)
class Source:
    key: str
    repo: str  # Hugging Face dataset repo
    revision: str
    license: str
    upstream: str
    generators: str
    notes: str

    def card(self) -> dict[str, str]:
        return asdict(self)

    def estimate_bytes(self, cfg: dict[str, Any]) -> int:
        if self.key == "faces140k":
            n = 2 * sum(cfg["per_class"].values())
        elif self.key == "deepfakeface":
            n = 4 * cfg["identities"]
            return n * AVG_STORED_BYTES + 5_100_000_000  # + raw zips
        else:  # openfake: ~7,000 rows per shard, all kept at most
            n = sum(7_000 * s["files"] for s in cfg["splits"].values())
        return n * AVG_STORED_BYTES


SOURCES = {
    "faces140k": Source(
        key="faces140k",
        repo="TheKernel01/140k-Real-and-Fake-Faces",
        revision="main",
        license="HF card: cc; upstream Kaggle xhlulu/140k-real-and-fake-faces. "
        "Real = FFHQ (NVIDIA, CC BY-NC-SA 4.0; photos from Flickr under CC BY/BY-NC/"
        "PD/CC0 licenses), fake = StyleGAN 1M faces (Kaggle, NVIDIA StyleGAN, non-commercial).",
        upstream="FFHQ (Karras et al. 2019); StyleGAN faces",
        generators="stylegan",
        notes="Same family the v0 model was trained on (likely overlapping images): "
        "v0 numbers on this slice are optimistic.",
    ),
    "deepfakeface": Source(
        key="deepfakeface",
        repo="OpenRL/DeepFakeFace",
        revision="main",
        license="HF card: openrail (README also states apache-2.0). Real photos from "
        "IMDB-WIKI (Rothe et al.; academic research only).",
        upstream="DeepFakeFace (Song et al. 2023, arXiv:2309.02218); IMDB-WIKI",
        generators="sd-inpainting, insightface-swap, sd1.5-t2i",
        notes="Celebrity (public figure) photos from Wikipedia. Fakes are derived from the "
        "same photos, so splits are by IMDB-WIKI person id.",
    ),
    "openfake": Source(
        key="openfake",
        repo="ComplexDataLab/OpenFake",
        revision="main",
        license="CC BY-NC 4.0 (dataset card). Real images from ImageNet (non-commercial "
        "research terms), DOCCI (CC BY 4.0) and others listed on the card.",
        upstream="OpenFake (ComplexDataLab / Mila)",
        generators="flux.2, z-image, gpt-image, midjourney-7, imagen/nano-banana, "
        "recraft, ideogram, seedream, video frames (veo-3, sora-2, wan), ...",
        notes="General images, not only faces. Official train/validation/test splits used.",
    ),
}

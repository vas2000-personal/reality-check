# Model card: reAlity|check v0 (`verifier-cnn` 0.1.0)

This card describes the model the live site serves today. A section for the
next model (v1) is at the end, to be filled in when v1 has results.

| | |
|---|---|
| Name / version | `verifier-cnn` 0.1.0 (`api/models/v0/model.json`) |
| Weights | `api/models/v0/cnn_weights.pth`, sha256 `1ed2c024a0e09b5ead00ebf3a243c64c9fbcfd498dc09bb793f7978a2bb6337f`; NumPy copy `cnn_weights.npz`, sha256 `b4d6aac4…2aae2d2b` |
| Architecture | 4 × [Conv3×3 → ReLU → MaxPool2], channels 3→8→16→32→64, then Linear(4096→2). 32,722 parameters. No BatchNorm, no dropout. |
| Input | RGB, squashed (aspect ratio not kept) to 128×128, normalized with mean (0.5647, 0.4770, 0.4273), std (0.2724, 0.2619, 0.2676) |
| Output | Softmax over 2 classes; index 0 = AI-generated, 1 = real. The API reports index 0 as `p_ai`. Temperature 1.0 (no calibration). |
| Runtime | NumPy on CPU (default) or PyTorch; about 1.4 ms per image on the flex-core CPU |
| Owner / contact | Vasanth Anbukumar, https://vas-anbu.dev |

## Intended use

- A free, experimental demo: a **second opinion** on whether a single face
  photo looks like a real photograph or a StyleGAN-style generated face.
- Teaching and curiosity: showing what a small CNN picks up (the heatmap)
  and how easily such a detector is fooled.

## Out of scope

Do not use this model, or scores from the site, for:

- **Decisions about people**: legal, disciplinary, hiring, school, dating,
  moderation or insurance decisions, or as evidence that someone did or did
  not produce or appear in an image.
- **Identity checks**: KYC, liveness, account recovery or any
  authentication.
- **Diffusion and other modern generators** (Stable Diffusion, SDXL, Flux,
  Midjourney, GPT-image and similar): the model never saw them in training
  and is unreliable on them.
- **Face swaps, inpainting and partial edits**: it was not trained to find
  local manipulations; a real photo with a swapped face can score as real.
- **Non-face images**, video frames, screenshots, heavily filtered or
  heavily recompressed photos.
- Any setting where a wrong answer harms someone. The score is not a
  probability and must not be shown as one.

## Training data (provenance)

What the repository history shows:

- The weights were committed in December 2024 (`a172e98` added
  `final_cnn_model.pth`; `0354cdf` / `99cfa61` replaced it with
  `cnn_weights.pth`) by the original student project. **No training code,
  dataset, split list, hyperparameters or training log was ever committed**
  (checked across all commits).
- The normalization constants are the channel statistics of whatever data it
  was trained on; they are not ImageNet's.
- The label order (index 0 = AI, 1 = real) matches torchvision
  `ImageFolder` with folders `fake/` and `real/`.

Inferred, **not verified**:

- Training data was most likely StyleGAN-generated faces vs. FFHQ-like real
  faces, consistent with the Kaggle "140k Real and Fake Faces" set
  (70k FFHQ, 70k StyleGAN). Evidence: it scores StyleGAN faces as AI with
  near-certainty, prefers wide FFHQ-style framing (tight face crops lower
  its AI scores), and the project era (2024 student work).

Unknown:

- The exact dataset, its version and license terms, image counts, the
  train/validation/test split, any augmentation, the number of epochs, the
  validation accuracy, and whether any image in our fixtures overlaps the
  training data.
- Demographics of the training faces (age, skin tone, gender presentation).
  FFHQ is known to skew toward lighter skin tones and adult faces, so if the
  inference above is right, the same skew applies.

## Evaluation

### Data

The only labeled images in the repository are the 20 test fixtures in
`api/tests/fixtures/` (provenance in `api/tests/fixtures/SOURCES.md`):

- `real/`: 10 public-domain official U.S. government portraits (Wikimedia
  Commons), studio lighting, suit and flag backgrounds.
- `ai/`: 10 StyleGAN faces from thispersondoesnotexist.com.

All stored at max 256 px, JPEG q88. **This is not a benchmark.** The two
classes differ in style (studio portrait vs. FFHQ-like framing), so a model
that learned that shortcut would score just as well. n=20 means one image
is 5 percentage points, and the 95% interval on 19/20 is roughly 75% to 99.9%.

### Results (measured)

Measured 2026-12-24 on CPU (flex-core) with the API's NumPy inference path
(`tools/robustness_eval.py`, baseline rows; full output in
`docs/eval/robustness-v0.md` and `.json`). Threshold 0.5 on `p_ai`.

| Path | Accuracy | Real called real | AI called AI | ROC AUC | Max p_ai on a real | Min p_ai on an AI |
|---|---|---|---|---|---|---|
| Whole image | 19/20 (95%) | 10/10 | 9/10 | 1.000 | 0.0001 | 0.158 (`tpdne_3`) |
| Face crop, margin 0.6 (API default) | 19/20 (95%) | 10/10 | 9/10 | 1.000 | 0.0010 | 0.158 (`tpdne_3`) |

- AUC 1.0 means every AI fixture scores above every real one; the single
  miss is a threshold problem, not a ranking one. On 20 easy images that
  says little.
- 18 of 20 scores are below 0.001 or above 0.999: the output is saturated
  and uncalibrated.
- With the API's wide margin, the square crop on these small fixtures is
  close to the whole image (the StyleGAN fixtures are square, so it is the
  whole image), which is why both rows match. Earlier runs with a tight 30%
  margin missed `tpdne_7` too (18/20; `docs/BUILDOUT.md` section 1.3).
- The PyTorch path (`scripts/eval_fixtures.py`) gives the same 19/20 with
  `tpdne_3` at p_ai 0.16 (BUILDOUT section 1.3).

### Robustness

`tools/robustness_eval.py` re-scores every fixture after each perturbation
and compares it with the baseline score. Measured 2026-12-24, CPU, NumPy
backend, whole-image path (the face-crop path gives the same accuracy and
flips; see the report):

| Perturbation | Accuracy | Mean shift in p_ai, real / AI | Mean abs logit shift | Calls flipped vs. baseline |
|---|---|---|---|---|
| none (baseline) | 95% | 0 / 0 | 0.00 | 0 |
| JPEG q95 | 95% | -0.0000 / -0.0003 | 0.05 | 0 |
| JPEG q75 | 95% | +0.0000 / -0.0021 | 0.12 | 0 |
| JPEG q50 | 95% | +0.0000 / +0.0088 | 0.17 | 0 |
| Resize 0.5x | 95% | -0.0000 / +0.0004 | 0.38 | 0 |
| Center crop (central 80% per side) | **55%** | +0.0000 / **-0.7185** | **6.35** | **8 of 20** |
| PNG → JPEG q90 | 95% | -0.0000 / -0.0007 | 0.05 | 0 |

Reading:

- JPEG re-encoding (down to q50), halving the resolution and a PNG → JPEG
  conversion barely move the score on these images. The fixtures are
  already JPEG q88 at 256 px and the model sees 128 px, so this is expected
  and does not show robustness to heavier social-media pipelines.
- **Cropping is the weak point.** Cutting a 10% border off each side turns
  8 of 10 StyleGAN faces into "real" (mean AI score drops by 0.72; max
  drop 0.998), while real portraits stay at ~0. Ranking survives
  (AUC still 1.0) but every AI score falls, so the 0.5 threshold no longer
  separates them. The model leans heavily on StyleGAN's full-frame
  composition (background, hair edge, frame border), not only on the face.
  A user can defeat it by cropping.

## Known failure modes

- **Modern generators.** Diffusion images, face swaps and inpainting were
  never in its training data (as far as anyone can tell). Expect them to be
  called "real" often. Not measured here: the repo holds no such images and
  this eval downloads none.
- **Shortcut learning.** With 33k parameters and a 128 px squashed input, it
  most likely keys on global style (framing, background, color statistics,
  StyleGAN texture) rather than on generation artifacts.
- **Framing.** Tight face crops lower AI scores on StyleGAN images
  (`tpdne_7` drops from AI to real when cropped; see the BUILDOUT notes).
  The API therefore crops with a wide margin (0.6 of the face box per side).
- **Over-confidence.** Most outputs are 0.0000 or 1.0000. The scores are not
  calibrated; a confident wrong answer looks the same as a confident right
  one.
- **Small images.** At 128 px input, fine detail in large photos is thrown
  away, and tiny images are upsampled.
- **Cropping.** Removing a 10% border flips 8 of 10 StyleGAN fixtures to
  "real" (see Robustness). Screenshots, avatars and re-framed copies of a
  generated face are likely to pass as real.
- **One consistent miss.** `tpdne_3` (a StyleGAN face) is called real in
  every setting measured so far.

## Fairness

- Not measured. The real fixtures are 10 older U.S. politicians (mostly
  white, all adults, formal portraits); that is not a test of fairness
  across age, skin tone, gender presentation, eyewear, head coverings or
  photo quality.
- If v0 was trained on FFHQ vs. StyleGAN (likely), StyleGAN inherits FFHQ's
  demographics, so the model may have learned less about faces that FFHQ
  under-represents (darker skin tones, children, older adults), with
  unknown direction of error.
- A false "AI-generated" on a real photo can be used to discredit a real
  person; that harm falls on the person in the photo, not the uploader. This
  is why the site says not to use it for decisions about people.

## Ethics and privacy

- The site scores photos in memory and does not store them; history stays
  in the browser. See the README.
- Scores are presented as a lean with a "too close to call" band, never as a
  probability, and every page carries the limits text and a link to this
  card.
- No face images were downloaded to produce this card; only the fixtures
  already in the repository were used.
- Detectors like this one are easy to evade (re-encode, crop, use a newer
  generator). Treat a "real" result as "no StyleGAN signs found", not as
  proof of authenticity.

## Reproduce

```sh
cd api
uv sync
uv run python ../scripts/eval_fixtures.py ../api/tests/fixtures          # torch path, whole image
uv run python ../tools/robustness_eval.py                                 # NumPy path, writes docs/eval/
```

On flex-core, wrap heavy runs with `flock /tmp/push3-heavy.lock nice -n 10`.

## Contact

Questions, problems or a wrong result that matters: Vasanth Anbukumar,
https://vas-anbu.dev.

---

## v1 (template, fill in when v1 has results)

Status: **TBD** (not trained / trained, not deployed / deployed on YYYY-MM-DD).
Design notes: `docs/MODEL-V1.md` on the v1 branch.

| | |
|---|---|
| Name / version | TBD (`model.json` name, version) |
| Weights | TBD (file, sha256) |
| Architecture | TBD (planned: MobileNetV3-Large, ImageNet-1k init, GAP → dropout → Linear 960→2) |
| Input | TBD (planned: 224 px) |
| Output | Index 0 = AI, 1 = real; temperature TBD (fitted on val) |
| Runtime | TBD ms per image, NumPy CPU |

### Intended use and out of scope

Same as v0 unless changed: TBD. List any generator families v1 is now
claimed to handle, with the eval numbers that back the claim.

### Training data

| Source | Real / fake counts (train / val / eval) | License | Revision |
|---|---|---|---|
| TBD | | | |

Split method, leakage controls and known overlaps: TBD.

### Evaluation (held-out eval split)

| Slice | n | AUC | Acc @0.5 | TPR (AI) | TNR (real) | ECE |
|---|---|---|---|---|---|---|
| All | | | | | | |
| Family: gan / faceswap / inpaint / t2i / video | | | | | | |
| Real origin: ffhq / wiki / imagenet / docci | | | | | | |

### Fixture eval and robustness (same protocol as v0)

`cd api && uv run python ../tools/robustness_eval.py --model-dir <v1 dir> --name v1`
(from an API checkout that can load the v1 architecture). Paste the
summary from `docs/eval/robustness-v1.md` here and compare with v0.

| Transform | v0 mean abs logit shift | v1 mean abs logit shift | v0 flips | v1 flips |
|---|---|---|---|---|
| TBD | | | | |

### Fairness, failure modes, ethics

TBD: per-real-origin error rates, anything worse than v0, generators it
still misses, calibration on reals vs. fakes.

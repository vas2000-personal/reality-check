# Robustness eval: v0

Model `verifier-cnn 0.1.0` (api/models/v0), backend `numpy`, CPU. Fixtures: 10 real + 10 AI from `api/tests/fixtures`. Generated 2026-12-24T08:50:46Z by `tools/robustness_eval.py`.

Shift = p_ai(perturbed) - p_ai(baseline), averaged per class. Logit shift uses log(p/(1-p)) with p clipped to [1e-07, 1-1e-07]; it shows movement that saturated probabilities hide. Flips = images whose real/AI call changed vs. baseline. Uncertain = confidence below 0.7 (the UI's "too close to call" band).

n=20 is far too small for accuracy claims; read this as a sensitivity check.

## Whole image (no face crop)

| Transform | Acc | Acc real | Acc AI | Mean shift real | Mean shift AI | Mean abs logit shift | Max abs shift | Flips | Uncertain |
|---|---|---|---|---|---|---|---|---|---|
| baseline | 95% | 100% | 90% | +0.0000 | +0.0000 | 0.00 | 0.0000 | 0 | 0 |
| jpeg_q95 | 95% | 100% | 90% | -0.0000 | -0.0003 | 0.05 | 0.0022 | 0 | 0 |
| jpeg_q75 | 95% | 100% | 90% | +0.0000 | -0.0021 | 0.12 | 0.0182 | 0 | 0 |
| jpeg_q50 | 95% | 100% | 90% | +0.0000 | +0.0088 | 0.17 | 0.0825 | 0 | 0 |
| resize_0.5x | 95% | 100% | 90% | -0.0000 | +0.0004 | 0.38 | 0.0304 | 0 | 0 |
| center_crop_0.8 | 55% | 100% | 10% | +0.0000 | -0.7185 | 6.35 | 0.9981 | 8 | 1 |
| png_to_jpeg_q90 | 95% | 100% | 90% | -0.0000 | -0.0007 | 0.05 | 0.0052 | 0 | 0 |

Misses:

- baseline: tpdne_3.jpg (0.158)
- jpeg_q95: tpdne_3.jpg (0.155)
- jpeg_q75: tpdne_3.jpg (0.139)
- jpeg_q50: tpdne_3.jpg (0.240)
- resize_0.5x: tpdne_3.jpg (0.131)
- center_crop_0.8: tpdne_10.jpg (0.415), tpdne_2.jpg (0.007), tpdne_3.jpg (0.023), tpdne_4.jpg (0.158), tpdne_5.jpg (0.001), tpdne_6.jpg (0.268), tpdne_7.jpg (0.057), tpdne_8.jpg (0.058), tpdne_9.jpg (0.012)
- png_to_jpeg_q90: tpdne_3.jpg (0.152)

## Face crop (margin 0.6)

| Transform | Acc | Acc real | Acc AI | Mean shift real | Mean shift AI | Mean abs logit shift | Max abs shift | Flips | Uncertain | Faces |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 95% | 100% | 90% | +0.0000 | +0.0000 | 0.00 | 0.0000 | 0 | 0 | 20/20 |
| jpeg_q95 | 95% | 100% | 90% | +0.0000 | -0.0003 | 0.20 | 0.0022 | 0 | 0 | 20/20 |
| jpeg_q75 | 95% | 100% | 90% | +0.0000 | -0.0021 | 0.17 | 0.0182 | 0 | 0 | 20/20 |
| jpeg_q50 | 95% | 100% | 90% | -0.0000 | +0.0088 | 0.28 | 0.0825 | 0 | 0 | 20/20 |
| resize_0.5x | 95% | 100% | 90% | +0.0001 | +0.0004 | 0.64 | 0.0304 | 0 | 0 | 19/20 |
| center_crop_0.8 | 55% | 100% | 10% | -0.0002 | -0.7185 | 6.23 | 0.9981 | 8 | 1 | 19/20 |
| png_to_jpeg_q90 | 95% | 100% | 90% | +0.0002 | -0.0007 | 0.14 | 0.0052 | 0 | 0 | 20/20 |

Misses:

- baseline: tpdne_3.jpg (0.158)
- jpeg_q95: tpdne_3.jpg (0.155)
- jpeg_q75: tpdne_3.jpg (0.139)
- jpeg_q50: tpdne_3.jpg (0.240)
- resize_0.5x: tpdne_3.jpg (0.131)
- center_crop_0.8: tpdne_10.jpg (0.415), tpdne_2.jpg (0.007), tpdne_3.jpg (0.023), tpdne_4.jpg (0.158), tpdne_5.jpg (0.001), tpdne_6.jpg (0.268), tpdne_7.jpg (0.057), tpdne_8.jpg (0.058), tpdne_9.jpg (0.012)
- png_to_jpeg_q90: tpdne_3.jpg (0.152)

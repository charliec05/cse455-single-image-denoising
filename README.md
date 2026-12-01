# Single-Image Denoising with a 2-Layer Network

CSE 455 final project, Group 6  
**Chang Liu, Charlie Chen, Harry Lu, Yuye Chen**

We reproduce Zero-Shot Noise2Noise: a small convolutional network fitted from scratch to each noisy image. The study tests image quality, processing time, the consistency loss, and sensitivity to spatially correlated noise.

## Deliverables

- [Project report](output/pdf/single_image_denoising_report.pdf), with editable [LaTeX source](report/main.tex).
- [Editable Google Docs report](https://docs.google.com/document/d/1NBPW-tchbEEWSNSI6tpj0s2-kSu0KbM9NHiEHnUH6s4/edit): text, tables, and most equations are editable; the two matrix equations use high-resolution images to preserve their layout. Access follows the document's Drive permissions.
- [Google Slides and speaking plan](presentation/README.md): six slides, four minutes speaking and one minute Q&A.
- [Speaker notes](presentation/speaker_notes.md) and [Q&A preparation](presentation/qa.md).
- [Complete result summary](results/kodak24-v1/summary.json), [per-image measurements](results/kodak24-v1/per_image.csv), and [independent audit](results/kodak24-v1/audit.json).

## Results

All **184 formal fits** completed and passed the independent output audit: 144 main cases, 16 no-consistency cases, and 24 additional correlated-noise cases. The 25 method and data tests also pass.

The main test uses all 24 Kodak images, one 256×256 center crop per image, and one noise realization per condition. Six separate Berkeley images were used for development. Filter settings are condition-specific; the network uses one fixed configuration.

| Noise | ZS-N2N PSNR (dB) | ZS-N2N SSIM | PSNR difference vs. stronger filter mean (dB) |
| --- | ---: | ---: | ---: |
| Gaussian σ=10 | 33.27 | 0.896 | +1.86 |
| Gaussian σ=25 | 28.71 | 0.769 | +2.25 |
| Gaussian σ=50 | 25.00 | 0.603 | +1.17 |
| Poisson λ=10 | 24.80 | 0.604 | +1.15 |
| Poisson λ=25 | 27.23 | 0.720 | +2.11 |
| Poisson λ=50 | 29.08 | 0.791 | +2.56 |

The full baseline table is in [main_summary.csv](results/kodak24-v1/main_summary.csv). Primary scores use unclipped RGB float outputs. These are comparisons with Gaussian and bilateral filtering, not a state-of-the-art benchmark.

![Quality across the six noise conditions](figures/quality_by_condition.png)

The consistency term did not give a uniform PSNR gain at 1,000 steps: full minus no-consistency was **−0.13 dB** for Gaussian noise and **+0.03 dB** for Poisson noise on the matched eight-image subset. Under fully correlated-component noise, mean PSNR fell from **28.87 to 20.51 dB** on the same eight images while full-resolution marginal noise variance stayed fixed.

The network averaged **17.07 seconds per image** on an M4 Max using MPS, including initialization, optimization, checkpoints, and output retrieval. The classical filters ran on CPU and were much faster. Wall-clock variation in this desktop run is not a controlled test of runtime differences between noise types.

## Method and reproduction

The complete architecture is two 3×3 convolution layers followed by a 1×1 RGB output layer, with **22,275 parameters**. A new network receives only the noisy input. Clean test images are used for scoring and never select a checkpoint.

- [Method](docs/method.md): equations and implementation choices.
- [Experiment protocol](docs/experiment_plan.md): splits, noise, metrics, and frozen settings.
- [Reproduction instructions](docs/reproduction.md): environment, data downloads, running, resuming, and auditing.
- [Correlation analysis](docs/correlated_noise_analysis.md): why the two views can share noise despite using disjoint pixels.
- [Proposal and assignment](sources/): the original project materials.

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements-lock.txt
uv pip install --python .venv/bin/python -e .
.venv/bin/python -m pytest -q
```

The repository includes measured case records. To rerun from a fresh clone, preserve those records under a different folder, then regenerate the local arrays:

```sh
mv results/kodak24-v1 results/reference-kodak24-v1
.venv/bin/python scripts/run_experiments.py all
.venv/bin/python scripts/audit_results.py
.venv/bin/python scripts/summarize_results.py
```

The frozen benchmark targets Apple Silicon MPS. CPU execution is supported by the denoising API, but a different backend requires a separate experiment configuration. MPS outputs are seeded, not guaranteed bitwise identical across environments.

Raw source images and large float output arrays are kept out of Git. Download URLs, SHA-256 hashes, seeds, crop coordinates, and software versions are recorded. Dataset rights remain with their original sources; no software license is assigned to the images.

The [team roles](docs/team.md) are proposed assignments. The group should confirm its actual contribution statement before submission.

## Reference

Youssef Mansour and Reinhard Heckel. *Zero-Shot Noise2Noise: Efficient Image Denoising Without Any Data*. CVPR 2023, pp. 14018–14027. [Paper](https://arxiv.org/abs/2303.11253).

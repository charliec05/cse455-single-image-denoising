# Single-Image Denoising with a 2-Layer Network

CSE 455 final project, Group 6  
Chang Liu, Charlie Chen, Harry Lu, Yuye Chen

This project reproduces and evaluates Zero-Shot Noise2Noise (ZS-N2N), a method that learns to denoise a single image without a separate training dataset. The network is initialized and optimized separately for each noisy image.

## Scope

- Independent implementation of the paper's paired downsampling and residual/consistency losses.
- Gaussian and Poisson noise at three levels, with Gaussian and bilateral filtering baselines.
- RGB PSNR, SSIM, visual comparisons, and total denoising time.
- Consistency-loss and optimization-step ablations.
- A small spatially correlated noise experiment if the main evaluation is complete.

The paper calls the architecture a two-layer network; it has two 3x3 convolution layers followed by a 1x1 output convolution. The method and experimental assumptions are documented separately from measured results.

## Files

- `docs/method.md`: equations and implementation choices.
- `docs/experiment_plan.md`: dataset split, noise, metrics, and experiment protocol.
- `sources/`: the group proposal and assignment requirements.
- `src/zsn2n/`: method, data preparation, baselines, and evaluation utilities.
- `results/`: experiment configurations, measurements, and figures as they are produced.
- `presentation/`: four-minute talk plan and speaker notes.

## Setup

```sh
uv venv --python 3.12
uv pip install --python .venv/bin/python -e '.[test]'
.venv/bin/python -m pytest
```

Dataset images are downloaded from their original sources and are not included in Git. Source URLs, file hashes, and the exact split are recorded in the data manifest. This repository does not grant a license to third-party images.

## Status

Implementation and experiments are in progress. Planned experiments are not results. Final conclusions will be linked to saved measurements and fixed configurations.

## Reference

Youssef Mansour and Reinhard Heckel. *Zero-Shot Noise2Noise: Efficient Image Denoising Without Any Data*. CVPR 2023, pp. 14018-14027. [Paper](https://arxiv.org/abs/2303.11253).


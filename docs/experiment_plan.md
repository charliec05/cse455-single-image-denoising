# Experiment plan

Status: proposed protocol, November 30, 2026. This document describes planned measurements, not completed results. Actual run counts, failures, device, and timings must be reported from saved run records.

## Scope and source alignment

The main experiment uses Kodak24 with one centered 256 x 256 RGB crop per image, Gaussian noise with sigma 10, 25, and 50 on the 0-255 scale, and Poisson noise with lambda 10, 25, and 50 on the 0-1 scale. These datasets, crop size, and noise levels follow [ZS-N2N section 4.2](https://arxiv.org/html/2303.11253v3#S4.SS2). Higher lambda means less Poisson noise.

The small classical baselines, SSIM measurement, separate development set, multiple random seeds, and optional correlated-noise experiment are project evaluation choices. They do not recreate every baseline or every experiment in the paper. Do not describe a partial run, changed metric convention, or changed dataset as a complete replication of its reported results.

## Data and fixed split

There is no external network training set: the network starts fresh and optimizes on each noisy input. Clean development images may guide implementation checks and baseline parameter choices. Test clean images are used only by the evaluator, never by the optimization loss, checkpoint selection, or parameter search.

| Role | Fixed image list | Use |
| --- | --- | --- |
| Development | Berkeley training IDs `159029`, `20008`, `155060`, `286092`, `100075`, `61060` | Correctness checks, baseline tuning, runtime pilot |
| Main test | `kodim01.png` through `kodim24.png`, inclusive | All six noise conditions, no parameter changes after evaluation begins |
| Ablation subset | Kodak IDs `01, 04, 07, 10, 13, 16, 19, 22` | Consistency-loss and iteration analyses, chosen before scores are examined |
| Optional correlation subset | The same eight ablation IDs | Fixed-variance sensitivity analysis |

The six development IDs are the first six listed on the publisher's [Berkeley training-image page](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/bsds/BSDS300/html/dataset/images/color/train-001-025.html), not selected for favorable denoising outcomes. Keep all 24 Kodak images for testing rather than tuning on part of that benchmark.

Sources and access:

- [Kodak image suite](https://r0k.us/graphics/kodak/): full images are at `https://r0k.us/graphics/kodak/kodak/kodimNN.png`. The publisher provides 24-bit PNGs, in 768 x 512 or 512 x 768 orientation. Its author says they understand Kodak released the images for unrestricted use; this is not a named modern license. Preserve source attribution and do not relabel them as CC0 or MIT.
- [Berkeley dataset](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/bsds/): the publisher permits downloading for noncommercial research and education and asks for citation of Martin et al., ICCV 2001. The individual full-color files are under `BSDS300/html/images/plain/normal/color/ID.jpg`. Download the original color images, not thumbnails or segmentation overlays.
- [McMaster author page](https://www4.comp.polyu.edu.hk/~cslzhang/CDM_Dataset.htm): an optional second test set, not required for the initial workload. The data archive is `DATA/McM.zip`; its published password is `McM_CDM`. The page asks users to cite Zhang et al., Journal of Electronic Imaging, 2011; it does not state a named image license. Do not confuse the separately linked method-code license with image rights.

Raw images stay in the ignored local data directory. The download manifests retain source URLs, file SHA-256, dimensions, and split assignments. Include manifests and download instructions in the project; do not redistribute the source images with a code license.

## Pixels, noise, and random seeds

1. Decode to RGB, retain the image's stored color values, and convert to HWC float32 by dividing by 255. Do not convert to luminance or linear-light RGB. Do not resize.
2. Center crop to 256 x 256 with top and left equal to the floor of half the excess height and width. Save the crop coordinates. This gives even spatial dimensions for paired downsampling.
3. Gaussian noise: add independent normal noise with standard deviation sigma/255 to every pixel and channel.
4. Poisson noise: for clean value x, sample a count with mean lambda*x, then divide the count by lambda. This is signal dependent and has expected output x.
5. Do not clamp, round, min-max normalize, or save/reload the noisy input as an 8-bit image before denoising. Clipping changes the noise distribution. Retain float arrays; clipping is only for display exports.
6. Ideal main experiment: three noise seed labels `0, 1, 2`. Derive each actual seed deterministically from dataset, image ID, noise type, level, and label; record it. Every method receives exactly the same corrupted array for a given case. Keep a separate recorded initialization seed for the network. Paired full-loss and no-consistency runs use the same input and initial weights.
7. If time is limited, finish a complete single-seed matrix for all 24 images and six conditions before adding seeds. Report the actual completed matrix. Do not choose seeds after looking at their scores.

## Baselines and ablations

Compare the noisy input, Gaussian spatial filtering, bilateral filtering, and the full ZS-N2N implementation. Gaussian filtering must not mix the RGB channel axis. Bilateral filtering uses RGB color distance. Use reflected image boundaries consistently and record each library's exact boundary mode.

A modest baseline development search is Gaussian spatial sigma `{0.5, 0.8, 1.2, 1.6}` pixels and bilateral spatial sigma `{1, 2, 3}` with color sigma `{0.03, 0.06, 0.12, 0.24}` in normalized intensity units. Select settings only using the six development images. If selecting a different configuration for each noise condition, label these as condition-tuned baselines; they receive more noise-condition information than a single fixed blind configuration. Freeze and save the selected configuration before final evaluation.

The proposed maximum network budget is 2,000 optimization steps, with saved observations at steps 250, 500, 1,000, and 2,000. This is our experiment budget; consult the method specification for all other optimizer settings. An iteration curve collected from one 2,000-step schedule must be described as checkpoints along that schedule, not four independently optimized schedules. Never pick each test image's highest-PSNR checkpoint as the reported result.

For the consistency-loss ablation, use the fixed eight-image subset, Gaussian sigma 25 and Poisson lambda 25, and the same seeds as the main experiment. Change only the consistency term. The full-loss reference comes from the main runs. Retain failed runs in the ledger rather than silently dropping them.

## Metric and timing conventions

- Primary PSNR uses the RGB MSE across all 256 x 256 x 3 values, computed in float64, with data range 1. Average per-image PSNR values in dB; do not replace this with PSNR of the dataset-averaged MSE.
- Primary RGB SSIM uses data range 1, channel axis last, Gaussian weights, spatial sigma 1.5, and population covariance. These settings are specified by the [scikit-image metric documentation](https://scikit-image.org/docs/stable/api/skimage.metrics.html#skimage.metrics.structural_similarity). Record the installed version. Its normal SSIM window handling applies; do not add an undocumented border crop.
- Compute primary scores on float outputs without clipping or quantization. Optionally report a separate, clearly named clipped-output score for every method. The paper text does not specify all clipping details, so a numerical difference from its table is not by itself a model failure or successful replication.
- For quality summaries, first average repeated seeds within each image, then average over images. Keep individual case scores and paired differences. Error bars over images and variation over random seeds are different quantities and should be labelled accordingly.
- Measure total per-image denoising wall time, including fresh model creation, transfers, optimization, and final output retrieval. Exclude disk decoding, noise generation, metric computation, and figure writing. Accelerator work must finish before stopping the timer. Record backend, hardware, thread count, dtype, versions, and steps. Run one development-image warm-up outside the reported timings and state that decision.
- Report CPU baseline and MPS network timings as their actual backends; they are not a controlled CPU-versus-GPU speedup experiment. Do not run multiple competing GPU jobs during timing. A fixed seed does not guarantee bitwise deterministic MPS execution.

## Optional correlated noise

Use Gaussian sigma 25 and variance-mixture weights rho `{0, 0.25, 0.5, 1}`. Let z1 and z2 be independent white normal noise fields and let k be the separable 3 x 3 binomial kernel. Define noise as sigma/255 times the sum of sqrt(1-rho)*z1 and sqrt(rho)*(k convolved with z2)/the L2 norm of k. Generate z2 on a larger canvas and take only valid convolution outputs, so the boundary has the same variance as the interior. Keep channels independent.

This keeps the theoretical marginal variance fixed while changing spatial correlation. Rho is a variance-mixture weight, not directly the adjacent-pixel correlation coefficient. Reuse z1 and z2 across rho values; rho=0 must reuse the main independent-Gaussian case. Do not rescale each noise realization to its measured standard deviation. Report this as a controlled stress test, not a claim about all real camera noise.

## Workload and saved evidence

| Block | Network fits at three seeds |
| --- | ---: |
| Main: 24 images x 6 noise conditions x 3 seeds | 432 |
| No-consistency: 8 images x 2 conditions x 3 seeds | 48 additional |
| Optional correlation: 8 images x 3 nonzero rho values x 3 seeds | 72 additional |
| Required total / including optional block | 480 / 552 |

Intermediate-step scores reuse the same trajectories, so they add metric work but no extra fits. Baseline parameter search is development-only and does not add network fits. These counts exclude short development checks.

Before committing to the three-seed matrix, measure a full 2,000-step development run. If it takes t seconds, the required network-fit budget is approximately 480*t seconds, plus evaluation and plotting overhead. For illustration only, 30, 60, and 180 seconds per fit imply roughly 4, 8, and 24 hours. These are arithmetic scenarios, not measured Apple Silicon performance.

Save a run ledger with at least: run ID, dataset/split/image ID, source and noisy-array hashes, crop coordinates, noise type and level, seed label and actual seed, initialization seed, method, parameters/config hash, code revision, device and package versions, step/checkpoint, elapsed seconds, PSNR, SSIM, status, and error text if any. Store float noisy inputs and final outputs or an exact regeneration manifest. Keep learning curves separate from final aggregate results. Distinguish planned, completed, failed, and omitted cases in the report.

Utility interfaces: `data.download_kodak24(data_root)` and `data.download_berkeley_dev(data_root)` return lists of image records; `data.load_image(path, crop_size=256)` returns RGB HWC float32; `data.add_noise(image, kind, level, seed)` preserves floating point noise; `metrics.evaluate(clean, output)` returns PSNR and SSIM; `baselines.gaussian(...)` and `baselines.bilateral(...)` return unclipped HWC float32 arrays.

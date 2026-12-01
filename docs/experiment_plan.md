# Frozen experiment protocol

The `kodak24-v1` experiment is defined by `configs/experiment.json` and `configs/baselines.json`. It evaluates our implementation of [Zero-Shot Noise2Noise](https://arxiv.org/html/2303.11253v3#S4.SS2) against Gaussian and bilateral filters. Kodak24, 256 × 256 crops, and the six noise settings follow the paper; the development split, SSIM, classical baselines, and ablations are project choices. Completion and audit status are recorded in `results/kodak24-v1/`, independently of the scheduled counts below.

## Data, attribution, and image handling

Testing uses all 24 images, `kodim01.png` through `kodim24.png`. Development uses Berkeley training IDs `159029`, `20008`, `155060`, `286092`, `100075`, and `61060`, the first six entries on the publisher's [training-image page](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/bsds/BSDS300/html/dataset/images/color/train-001-025.html). Development images support filter selection and the runtime pilot; they provide no network pretraining.

- **Kodak:** The [publisher's image suite](https://r0k.us/graphics/kodak/) supplies 24-bit PNGs at `https://r0k.us/graphics/kodak/kodak/kodimNN.png`, in 768 × 512 or portrait orientation. Its author understands Kodak to have released them for unrestricted use; the page does not supply a named modern license.
- **Berkeley:** The [dataset publisher](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/bsds/) permits noncommercial research and education and requests citation of Martin et al., ICCV 2001. Original color images are at `https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/bsds/BSDS300/html/images/plain/normal/color/ID.jpg`.

Raw images remain in the ignored local data directory. Portable manifests in `data/manifests/` retain source URLs, SHA-256 hashes, dimensions, and split assignments. The code's license does not replace image-source terms.

Images are decoded as RGB HWC float32 and divided by 255, retaining stored color values. Each receives a centered 256 × 256 crop, with offsets equal to the floor of half the excess dimension. There is no resizing, luminance conversion, or linear-light conversion. Case records preserve crop coordinates and source hashes.

## Noise and seeds

Gaussian observations are \(y=x+(\sigma/255)z\), with independent standard normal samples and \(\sigma\in\{10,25,50\}\). Poisson observations are \(y=\operatorname{Poisson}(\lambda x)/\lambda\), independently sampled per pixel and channel, with \(\lambda\in\{10,25,50\}\). Their conditional variance is \(x/\lambda\), so larger \(\lambda\) means less noise.

Every case uses seed label 0. Stable case hashes determine separate noise and initialization seeds. All methods receive the same noisy array; consistency comparisons also share initialization. Inputs and predictions remain unclipped floating-point arrays, including values outside [0,1]. Clipping and quantization apply only to display exports.

## Condition-tuned baselines

The candidates are Gaussian spatial widths `{0.5, 0.8, 1.2, 1.6}` and bilateral combinations of spatial widths `{1, 2, 3}` with color widths `{0.03, 0.06, 0.12, 0.24}`. Maximum mean raw PSNR over the six development images selects each condition's settings. The frozen choices are:

| Noise condition | Gaussian width | Bilateral spatial / color width |
| --- | ---: | ---: |
| Gaussian 10 | 0.5 | 3 / 0.03 |
| Gaussian 25 | 0.8 | 2 / 0.06 |
| Gaussian 50 | 1.6 | 2 / 0.12 |
| Poisson 10 | 1.6 | 2 / 0.24 |
| Poisson 25 | 1.2 | 2 / 0.12 |
| Poisson 50 | 0.8 | 2 / 0.06 |

SciPy Gaussian filtering operates separately on channels with `mode="mirror"`. Scikit-image bilateral filtering uses RGB color distance, `mode="reflect"`, and 10,000 bins. Both boundary modes exclude repetition of the edge sample. The full development search is saved in `results/development/baseline_search.json`.

## Network budget and fixed comparisons

The [method specification](method.md) fixes width 48, Adam at an effective constant learning rate of 0.001, and 1,000 updates on MPS. Checkpoints occur at 100, 250, 500, and 1,000 updates along the same trajectory. The last prediction is the reported output. The development pilot gained 0.1083 dB from 1,000 to 2,000 steps for another 14.4 seconds, motivating the frozen budget.

| Scheduled block | Network fits |
| --- | ---: |
| Main: 24 images × six conditions × one seed | 144 |
| No consistency: eight images × two conditions | 16 |
| Correlated noise: eight images × three nonzero weights | 24 |
| Total | 184 |

Both ablations use Kodak IDs `01, 04, 07, 10, 13, 16, 19, 22`. The consistency ablation changes only its loss weight from one to zero, using Gaussian 25 and Poisson 25. Full-loss references reuse main cases.

Correlation uses Gaussian 25 with weights \(\rho\in\{0.25,0.5,1\}\):

\[
\varepsilon_\rho=\frac{25}{255}\left[\sqrt{1-\rho}\,z_1+
\sqrt{\rho}\frac{k*z_2}{\lVert k\rVert_2}\right],\qquad
k=\frac1{16}\begin{bmatrix}1&2&1\\2&4&2\\1&2&1\end{bmatrix}.
\]

Independent white fields are reused across weights. Valid convolution on a larger canvas preserves boundary variance, and channels remain independent. Here \(\rho\) is a variance fraction; adjacent horizontal or vertical correlation is \(2\rho/3\). Weight zero exactly reuses main Gaussian cases. There is no realization-wise variance normalization or baseline retuning.

## Metrics, timing, and evidence

Primary PSNR uses float64 RGB MSE and range one, averaging per-image decibel scores. [SSIM](https://scikit-image.org/docs/stable/api/skimage.metrics.html#skimage.metrics.structural_similarity) uses range one, RGB channel averaging, Gaussian weights with sigma 1.5, and population covariance. Library window handling applies without an extra border crop. Both metrics use unclipped predictions. Cross-image variation in this one-seed matrix does not measure repeat-seed uncertainty.

The recorded machine is an Apple M4 Max with 36 GiB unified memory and 14 logical CPU cores. Network timing includes seeding, initialization, transfers, optimization, checkpoint extraction, and output retrieval, with synchronized MPS execution. CPU baseline times cover filtering. Decoding, noise generation, metrics, and saving are excluded. Each process performs ten development-image warm-up updates outside case timings. Fixed MPS seeds do not imply bitwise reproducibility.

Case records retain seeds, configuration/source hashes, scores, checkpoint losses, timings, and status; local arrays preserve float inputs and outputs. `audit.json` checks coverage and recomputed metrics. Commands and resume behavior are documented in [reproduction.md](reproduction.md).

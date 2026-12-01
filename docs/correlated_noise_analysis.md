# Correlation between the paired noise images

This analysis concerns the noise generator in `src/zsn2n/data.py`. It predicts noise statistics, not denoising scores.

## Noise construction

Let \(W\) and \(U\) be independent fields of independent standard Gaussian variables. For each color channel, define

\[
K=\frac16\begin{bmatrix}1&2&1\\2&4&2\\1&2&1\end{bmatrix},
\qquad Z=K*U,
\qquad e=\sigma\left(\sqrt{1-\rho}\,W+\sqrt\rho\,Z\right).
\]

Here \(\sigma\) uses normalized image units: the generator's 0–255 noise-level argument is divided by 255.

The kernel has unit squared coefficient sum, so \(\operatorname{Var}(Z)=1\). The implementation filters a larger noise canvas and takes valid outputs, avoiding changes in variance at the image boundary. Consequently, every input pixel has variance \(\sigma^2\), for every \(\rho\in[0,1]\).

Here \(\rho\) is the **fraction of noise variance assigned to the correlated component**. It is not itself a neighboring-pixel Pearson correlation. Inner products of shifted kernel coefficients give

\[
\operatorname{Cov}(e_{i,j},e_{i+1,j})=\frac{2\rho\sigma^2}{3},
\qquad
\operatorname{Cov}(e_{i,j},e_{i+1,j+1})=\frac{4\rho\sigma^2}{9}.
\]

## Effect of paired downsampling

Within one \(2\times2\) block, the two noise averages are

\[
A=\tfrac12(e_{0,1}+e_{1,0}),
\qquad B=\tfrac12(e_{0,0}+e_{1,1}).
\]

Each average combines two diagonal pixels. Each of the four cross-pairs between \(A\) and \(B\) consists of horizontally or vertically adjacent pixels. Therefore,

\[
\operatorname{Var}(A)=\operatorname{Var}(B)
=\frac{\sigma^2}{2}\left(1+\frac{4\rho}{9}\right),
\qquad
\operatorname{Cov}(A,B)=\frac{2\rho\sigma^2}{3},
\]

and the predicted paired-noise correlation is

\[
\boxed{\operatorname{Corr}(A,B)=\frac{12\rho}{9+4\rho}}.
\]

## Numerical check

A CPU-only check used NumPy's default generator with seed **4552026**, three independent channels, a \(512\times512\) output, \(\sigma=1\), and double-precision arithmetic. The same underlying white fields were used across settings. Statistics were pooled over channels and spatial locations.

| \(\rho\) | Predicted pair correlation | Sample pair correlation | Sample input variance |
|---:|---:|---:|---:|
| 0 | 0 | 0.000234 | 0.999607 |
| 0.25 | 0.300000 | 0.299179 | 0.999962 |
| 0.5 | \(6/11\approx0.545455\) | 0.543977 | 0.999638 |
| 1 | \(12/13\approx0.923077\) | 0.922471 | 0.997812 |

A separate coefficient-vector calculation verified the predicted variances and covariance to absolute tolerance \(10^{-14}\). The simulation is a finite-sample sanity check of the construction; it is not a neural-network experiment.

## Interpretation and limits

[ZS-N2N](https://arxiv.org/html/2303.11253v3) relies on approximately matching clean signals with independent noise in its paired images. This construction preserves full-resolution marginal noise variance while progressively violating that independence assumption. At \(\rho=1\), the paired noise correlation is approximately 0.923, so the target contains substantial noise information shared with the input.

The intervention also increases each downsampled noise variance from \(\sigma^2/2\) to \(13\sigma^2/18\). It therefore changes both pair dependence and pair variance. The formula does not prove a monotonic decline in PSNR or SSIM, or determine how the consistency loss will respond. Those questions require the separately recorded image-denoising experiments.

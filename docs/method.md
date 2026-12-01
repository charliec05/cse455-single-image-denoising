# ZS-N2N method specification

Based on Mansour and Heckel, *Zero-Shot Noise2Noise: Efficient Image Denoising Without Any Data*, CVPR 2023, sections 3.1–3.2 and supplementary material. This document distinguishes the stated method from implementation choices that still need to be resolved.

## Input and assumptions

Let \(y=x+e\in\mathbb{R}^{H\times W\times C}\) be one noisy image. Noise is assumed to have zero mean and to be independent across pixels. Nearby clean pixels are assumed to have similar values. The method fits a network separately to each noisy image, without clean training targets.

The two downsampled images therefore have approximately matching clean signals, not necessarily identical signals. Edges, fine textures, and correlated noise can challenge this approximation.

## Paired downsampling

Apply these fixed kernels independently to each channel, with stride two over non-overlapping \(2\times2\) blocks:

\[
K_1=\begin{bmatrix}0&1/2\\1/2&0\end{bmatrix},
\qquad
K_2=\begin{bmatrix}1/2&0\\0&1/2\end{bmatrix}.
\]

Define \(a=D_1(y)\) and \(b=D_2(y)\). For even \(H,W\), both have shape \((H/2)\times(W/2)\times C\). The downsamplers are not learned.

## Network and output

The paper's “two-layer” network contains **two \(3\times3\) convolutions followed by one \(1\times1\) convolution**, with no normalization or pooling layers, and approximately 22,000 parameters. Let \(f_\theta\) predict noise and define the denoising map

\[
g_\theta(z)=z-f_\theta(z).
\]

## Objective

The symmetric residual loss is equation (4):

\[
\mathcal L_{\mathrm{res}}(\theta)
=\frac12\left(
\left\|a-f_\theta(a)-b\right\|_2^2
+\left\|b-f_\theta(b)-a\right\|_2^2
\right).
\]

The symmetric consistency loss is equation (6):

\[
\mathcal L_{\mathrm{cons}}(\theta)
=\frac12\left(
\left\|a-f_\theta(a)-D_1\!\left(y-f_\theta(y)\right)\right\|_2^2
+\left\|b-f_\theta(b)-D_2\!\left(y-f_\theta(y)\right)\right\|_2^2
\right).
\]

Optimize only \(\theta\), using the unweighted sum:

\[
\hat\theta\approx\operatorname*{arg\,min}_\theta
\left[\mathcal L_{\mathrm{res}}(\theta)+\mathcal L_{\mathrm{cons}}(\theta)\right],
\qquad
\hat x=y-f_{\hat\theta}(y).
\]

All occurrences of \(f_\theta\) share parameters. The equations contain no stop-gradient operation. The paper reports typical convergence after 1,000–2,000 iterations.

## Details requiring an explicit implementation decision

The paper and its included supplement do not specify the activation, hidden widths, biases, convolution padding, initialization, optimizer name, learning rate, schedule, or exact iteration count for each experiment. They refer readers to a separate demonstration notebook for hyperparameters. That notebook was not used for this specification.

Resolve and record these choices before evaluation; do not label an assumed value as a verified paper setting. In particular:

- Preserve spatial dimensions through the network so the residual subtraction is defined. Specify boundary padding and treatment of odd image dimensions.
- The displayed objective uses squared Euclidean norms. If using mean squared errors, document the reduction and its effect on the optimization scale.
- Do not detach either network-dependent side of the consistency loss unless explicitly studying a different objective.
- Specify input scaling and any output clipping. Clipping noisy inputs changes the noise distribution and can introduce bias.
- Keep clean evaluation images out of the optimization objective. Choose settings on development images and freeze them before final tests, as required by the project proposal.
- Record initialization seeds and reset the model and optimizer for each image. Do not select a test image's stopping point using its clean reference.

## Sources

- [Official arXiv paper, version 3, including supplementary material](https://arxiv.org/html/2303.11253v3)
- [CVPR 2023 publication record](https://openaccess.thecvf.com/content/CVPR2023/html/Mansour_Zero-Shot_Noise2Noise_Efficient_Image_Denoising_Without_Any_Data_CVPR_2023_paper.html)

The specification above establishes neither implemented behavior nor reproduced experimental results.

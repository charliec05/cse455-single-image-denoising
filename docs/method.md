# ZS-N2N implementation

Our implementation follows the paired downsampling and residual/consistency objectives in Mansour and Heckel's [CVPR 2023 paper](https://openaccess.thecvf.com/content/CVPR2023/html/Mansour_Zero-Shot_Noise2Noise_Efficient_Image_Denoising_Without_Any_Data_CVPR_2023_paper.html), sections 3.1–3.2. Architecture and optimization details below are declared implementation choices. They were frozen before test evaluation; the authors' demonstration notebook was not used.

## One-image learning

For one noisy observation \(y=x+\varepsilon\in\mathbb R^{H\times W\times3}\), a fresh network and optimizer are fitted using only \(y\). Clean references appear only in the evaluator. No model weights carry between images, and clean test scores do not select stopping points.

The method assumes conditionally zero-mean noise, independence across pixels, and local similarity of clean content. Two disjoint pixel groups then provide independent noisy observations of approximately the same signal. Edges and texture can violate the clean-signal approximation, while correlated noise violates the independence assumption.

Fixed channel-wise operators average opposite corners of non-overlapping 2 × 2 blocks:

\[
K_1=\begin{bmatrix}0&1/2\\1/2&0\end{bmatrix},\qquad
K_2=\begin{bmatrix}1/2&0\\0&1/2\end{bmatrix},\qquad
a=D_1(y),\quad b=D_2(y).
\]

Strided slices implement these operators without padding or channel mixing. The interface requires even spatial dimensions; all experimental crops are 256 × 256. Each view has half the original height and width. Independent Gaussian noise has half its original variance after this averaging.

## Residual network and frozen choices

The network predicts noise, with denoised output \(g_\theta(z)=z-f_\theta(z)\). Its two spatial convolution stages are followed by a pointwise output layer, giving 22,275 trainable parameters for RGB inputs.

| Choice | Implemented setting |
| --- | --- |
| Spatial convolutions | 3 × 3, channels 3 → 48 → 48, padding 1 |
| Hidden activation | LeakyReLU, negative slope 0.2 after each spatial convolution |
| Output convolution | 1 × 1, channels 48 → 3, no activation |
| Bias and initialization | Bias in every layer; PyTorch default Conv2d initialization |
| Boundaries and dtype | Zero padding; float32 |
| Optimizer | Adam, learning rate 0.001, default moment coefficients |
| Budget and checkpoints | 1,000 updates; post-update records at 100, 250, 500, 1,000 |
| Evaluation backend | PyTorch MPS |

There is no pooling, normalization, or dropout. The fully convolutional model processes reduced and full-resolution inputs with shared weights. Its interior receptive field is 5 × 5 pixels in the supplied input. Neither noisy input nor reconstructed output is clipped during optimization or primary evaluation.

## Objective and optimization

With \(\operatorname{MSE}(u,v)=\lVert u-v\rVert_2^2/N\) over all \(N\) scalar elements, the implemented losses are

\[
\mathcal L_{\rm res}=
\tfrac12\big[\operatorname{MSE}(g_\theta(a),b)
+\operatorname{MSE}(g_\theta(b),a)\big],
\]

\[
\mathcal L_{\rm cons}=
\tfrac12\sum_{i=1}^{2}\operatorname{MSE}
\big(g_\theta(D_i(y)),D_i(g_\theta(y))\big),\qquad
\mathcal L=\mathcal L_{\rm res}+\beta\mathcal L_{\rm cons}.
\]

The primary setting uses \(\beta=1\); the ablation uses zero. Gradients pass through both network-dependent arguments of consistency, including the downsampled full-resolution prediction. Replacing the paper's summed squared norms with means scales all four residual terms equally, preserving their relative weights. The stated learning rate applies to this mean reduction.

Each fit starts from its recorded initialization seed. Adam updates precede scheduler updates. The first scheduled halving occurs after update 1,000, so every primary update uses 0.001. The final checkpoint's stored 0.0005 rate describes a hypothetical next update. The reported reconstruction is always \(g_{\theta_{1000}}(y)\).

Without consistency, ordinary training updates omit its full-resolution forward pass; checkpoint extraction still evaluates full-resolution output. Checkpoint outputs and losses describe the model after the indicated update. MPS execution is seeded, without a guarantee of bitwise-identical outputs across environments.

The [experiment protocol](experiment_plan.md) defines data, noise, baseline selection, metrics, and timing. The [paper and supplement](https://arxiv.org/html/2303.11253v3) provide the method's source derivation.

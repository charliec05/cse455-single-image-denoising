# One-minute Q&A preparation

These are short answer options. Do not try to deliver all of them in the talk.

**How can it learn without a clean target?**

We average opposite corners of each 2×2 block to make two views. Nearby clean pixels often look similar, while independent noise in the two views differs. Training one view toward the other gives an approximate noisy training pair. That approximation becomes weaker around fine detail or correlated noise.

中文理解：两张小图的信号相近，噪声来自不同像素，因此可以互相当训练目标；不是凭空得到一张干净图。

**Does “zero-shot” mean there is no training?**

No. It means there is no separate training dataset or pretrained model. We initialize and optimize a new network for each noisy input, so the reported runtime includes those optimization steps.

**Why call it a two-layer network when the implementation has three convolutions?**

The title follows the paper's two spatial 3×3 layers. A final 1×1 convolution maps the hidden features back to three RGB noise channels. Our complete network has 22,275 parameters.

**What does the consistency loss do?**

It asks two paths to agree: denoise a small view directly, or denoise the full image and then downsample. We remove that term in a matched ablation to measure what changes. It is a constraint on the learned operation, not a clean target.

中文理解：先降采样再去噪，与先去噪再降采样，输出应该接近。

**Did the network see the clean test image?**

The optimizer receives only the noisy array. Clean images are used outside the optimizer to create synthetic noise and compute PSNR and SSIM. The final result always uses 1,000 steps; we do not choose a test image's best-scoring checkpoint.

**How did you choose the settings?**

The filter parameters were selected on six separate Berkeley development images and then frozen. We chose the network budget from a development pilot before testing. Kodak images were used for final evaluation. The filters have condition-specific settings, while the network uses the same settings throughout.

**Why use Poisson noise? Is it zero mean?**

Poisson counts themselves are not zero mean. But our observation is Poisson(λx)/λ, whose expected value is x. The error relative to x therefore has zero conditional mean. Its variance depends on the image intensity, so it tests a different noise model from fixed-variance Gaussian noise.

**What does the correlation parameter mean?**

It is the fraction of noise variance coming from a spatially filtered field. We keep the theoretical total variance fixed. It is not the correlation coefficient between adjacent pixels; for our kernel, that coefficient is two-thirds of the parameter.

**Are the timing numbers comparable to the paper?**

They are local measurements on an M4 Max. Our network runs on MPS and our filters run on CPU. The network number includes optimization, transfer, and output retrieval. We do not claim a speedup over the paper's hardware or methods that we did not run.

**What is the main limit of the evaluation?**

We tested centered crops from 24 scenes with one noise realization per condition, plus a fixed eight-image ablation subset. We would next repeat seeds, add a second dataset and real noisy images, and compare with stronger denoisers. The measured results establish comparisons with our two filters, not state-of-the-art performance.

**What did you change from the original paper?**

We implemented the method from its equations and made our own explicit choices for width, activation, padding, and optimization. The project adds development-tuned filter comparisons, SSIM, local timing, and controlled ablations. It is a reproduction study rather than a new architecture.

**Why are the display images clipped but the metrics are not?**

Clipping a noisy input changes the noise distribution, so we keep float arrays throughout computation. Displays need values in a visible range, so we clip only the exported illustrations. Every numerical comparison uses the same unclipped convention.

# Speaker notes

[Google Slides](https://docs.google.com/presentation/d/1OEr7WfTC8a5curDk4hdOG2LUMEHx_94YghwInG5TG68/edit)

Four minutes of speaking, followed by one minute of Q&A. The suggested speaking split gives each person one minute. Rehearse with the slides; these assignments do not establish implementation contributions.

## Slide 1 — Single-Image Denoising with a 2-Layer Network

**Chang Liu · 15 seconds**

Hi, we're Chang, Charlie, Harry, and Yuye. We reproduced Zero-Shot Noise2Noise to study how much a small network can recover from one noisy image without a separate training dataset.

## Slide 2 — Evaluation setup

**Chang Liu · 45 seconds**

We used 24 Kodak images and six separate Berkeley development images, with 256 by 256 center crops. Gaussian and Poisson noise each have three settings and one realization per image and condition. Lower lambda means stronger Poisson noise. Clean references let us measure PSNR and SSIM, but the network learns only from the noisy input. We selected filtering settings and the thousand-step budget before testing. We compare with Gaussian and bilateral filtering, including the network’s optimization time. Charlie will explain how it learns from one image.

## Slide 3 — Learning from one image

**Charlie Chen · 60 seconds**

The method creates two smaller views. In each two-by-two block, we average one diagonal for one view and the other diagonal for the second. Nearby clean pixels often look similar, while independent noise gives the views different noise samples. The network predicts noise, which we subtract from the input. The full architecture contains two three-by-three convolutions plus a one-by-one output convolution. The residual loss trains between the views in both directions. Both views use the same weights. The consistency loss asks two routes to agree: denoise and then downsample, or downsample and then denoise. Their clean content is only approximately matched, which can matter around fine details. Harry will show the results.

## Slide 4 — Quality and time at noise level 25

**Harry Lu · 40 seconds**

This table averages 24 images at noise level 25. ZS-N2N reaches 28.71 dB for Gaussian noise, a +2.25 dB difference from the stronger filter. For Poisson noise, the difference is +2.11 dB. ZS-N2N takes 20.0 seconds per Gaussian image, including optimization. The filters use the CPU and the network uses MPS, so these timings describe our setup. The report includes all six noise settings.

## Slide 5 — Denoising examples

**Harry Lu · 20 seconds**

We show the median case and the smallest difference from Gaussian filtering, with matched crops. On the boat, more rigging and water texture remain, although visible grain is still present. Yuye will discuss the loss ablation and noise assumption.

## Slide 6 — Consistency loss and correlated noise

**Yuye Chen · 60 seconds**

We removed consistency on eight matched images, keeping other settings and seeds fixed. The full loss changes PSNR by -0.13 dB for Gaussian noise and +0.03 dB for Poisson noise. That is not a uniform PSNR gain under our settings. We also increased the correlated variance fraction while holding marginal noise variance fixed. At rho one, ZS-N2N changes by -8.36 dB relative to independent noise on the same subset. This tests the noise assumption behind the paired views. Overall, ZS-N2N has higher mean PSNR than both filters in 6 of six main conditions. Our scope is synthetic noise with one realization per image and two filtering baselines. We cannot rank it against other neural denoisers. Thank you. We have one minute for questions.

## Evidence and rehearsal

The six slides summarize the completed `kodak24-v1` run: 144 main fits, 16 loss ablations, and 24 correlated-noise fits. Full numbers are in [summary.json](../results/kodak24-v1/summary.json); the report covers all conditions. The native Slides speaker notes include source references.

The visual examples are the lower median and minimum PSNR gain over Gaussian filtering among the 24 Gaussian σ = 25 cases: `kodim06` and `kodim14`. Images show the same 256 × 256 center crops; the noise and display range are matched across methods.

At ρ = 1, pixel noise variance is unchanged, but paired-view dependence and downsampled variance both increase. Do not describe the experiment as isolating only one of these effects.

Use [Q&A preparation](qa.md) for the final minute. Keep answers to about 20 seconds so there is room for a follow-up.

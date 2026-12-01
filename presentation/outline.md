# Slide outline

**Single-Image Denoising with a 2-Layer Network**
Chang Liu, Charlie Chen, Harry Lu, Yuye Chen

The [six-slide deck](README.md) has four minutes of speaking and one minute of Q&A. Each person is assigned one minute.

| Slide | Speaker / duration | Content |
| --- | --- | --- |
| 1 | Chang / 15 s | Project title, authors, and the question of learning from a single noisy image |
| 2 | Chang / 45 s | Kodak24; six separate Berkeley development images; 256 × 256 RGB; Gaussian σ = 10, 25, 50 and Poisson λ = 10, 25, 50; fixed 1,000 steps |
| 3 | Charlie / 60 s | Opposite-diagonal averaging; two 3 × 3 convolutions and one 1 × 1 output layer; residual and consistency losses |
| 4 | Harry / 40 s | PSNR, SSIM, and time at noise level 25; gains of 2.25 dB for Gaussian and 2.11 dB for Poisson over the stronger filter |
| 5 | Harry / 20 s | Matched clean/noisy/filter/network outputs for kodim06 and kodim14; lower median and smallest gain over Gaussian filtering |
| 6 | Yuye / 60 s | Matched eight-image ablation: full loss minus no consistency is −0.13 dB Gaussian and +0.03 dB Poisson; correlated-noise drop of 8.36 dB; scope and limitations |

The main experiment covers 24 images × six noise conditions = 144 network fits. The two extensions add 16 loss-ablation fits and 24 correlated-noise fits. All displayed numbers come from the completed run, not from paper-reported scores.

The correlation graph shows ZS-N2N and the Gaussian filter on the same eight-image subset. Its ρ = 0 point reuses that subset's independent-noise results. It does not use the 24-image mean.

The complete spoken script is in [speaker_notes.md](speaker_notes.md). Exact configurations, sources, and timing boundaries are included in the report and native Slides notes.

Reference: Mansour and Heckel, *Zero-Shot Noise2Noise: Efficient Image Denoising Without Any Data*, CVPR 2023. [Paper](https://openaccess.thecvf.com/content/CVPR2023/html/Mansour_Zero-Shot_Noise2Noise_Efficient_Image_Denoising_Without_Any_Data_CVPR_2023_paper.html).

# Single-Image Denoising with a 2-Layer Network

**Chang Liu, Charlie Chen, Harry Lu, Yuye Chen**  
CSE 455 Final Project Proposal

## Motivation and Goal

For this project, we plan to reproduce Zero-Shot Noise2Noise (ZS-N2N) by Mansour and Heckel [1]. The method trains a small network directly on the image being denoised, so it does not need a separate training dataset. Our program will take one noisy RGB image and return a denoised image of the same size. We want to see how much noise it can remove without blurring edges or losing texture, and whether spending more time on each image leads to better results.

## Approach

We will write our own PyTorch implementation from the paper, including the paired downsampling step, the two-layer network, and the residual and consistency losses. The downsampling step creates two smaller images from the noisy input. These are used to train the network without a clean target image. Training happens separately for each input, and the network's predicted noise is subtracted from the original image to produce the result.

## Evaluation

Our experiments will use a small public collection of natural images with added Gaussian and Poisson noise at several strengths. Keeping the clean originals lets us check how close the outputs are to the images before noise was added, but the network will only learn from the noisy inputs. Gaussian and bilateral filters will serve as baselines. Alongside PSNR and SSIM, we will inspect close-up crops for changes in edges and texture and record the full processing time, including training. We will choose settings on a separate set of development images and keep them fixed for the final tests.

To understand the method better, we will try removing the consistency loss and changing the number of training steps. If time allows, we would also like to test spatially correlated noise, where neighboring pixels have related noise values, since this challenges one of the method's assumptions.

## Milestones

- **Week 1:** Work through the paper, prepare the test images, and get the method running on a few examples.
- **Week 2:** Run the main comparisons and collect scores, processing times, and output images.
- **Week 3:** Test the loss and training-step changes, look at unsuccessful examples, and try correlated noise if time allows.
- **Week 4:** Put together the results, draft the report, and prepare figures for the presentation.

## Reference

[1] Youssef Mansour and Reinhard Heckel. "Zero-Shot Noise2Noise: Efficient Image Denoising Without Any Data." CVPR, 2023, pp. 14018-14027. https://arxiv.org/abs/2303.11253

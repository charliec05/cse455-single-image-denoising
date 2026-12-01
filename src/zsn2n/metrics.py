"""RGB image-quality metrics on floating point, unclipped outputs."""

import numpy as np
from skimage.metrics import structural_similarity


def evaluate(clean, output) -> dict[str, float]:
    reference = np.asarray(clean, dtype=np.float64)
    prediction = np.asarray(output, dtype=np.float64)
    if reference.shape != prediction.shape or reference.ndim != 3 or reference.shape[-1] != 3:
        raise ValueError("Metrics require matching HWC RGB images")
    if min(reference.shape[:2]) < 11:
        raise ValueError("SSIM requires spatial dimensions of at least 11 pixels")
    if not np.isfinite(reference).all() or not np.isfinite(prediction).all():
        raise ValueError("Cannot evaluate nonfinite image values")
    if reference.min() < 0 or reference.max() > 1:
        raise ValueError("Reference image must be in [0, 1]")
    mse = float(np.mean((reference - prediction) ** 2))
    psnr = float("inf") if mse == 0 else float(-10 * np.log10(mse))
    ssim = structural_similarity(
        reference, prediction, data_range=1.0, channel_axis=-1,
        gaussian_weights=True, sigma=1.5, use_sample_covariance=False,
    )
    return {"psnr": psnr, "ssim": float(ssim)}

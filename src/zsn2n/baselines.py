"""Classical filters; all inputs and outputs are unclipped HWC float32 RGB."""

import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.restoration import denoise_bilateral


def _image(image):
    array = np.asarray(image, dtype=np.float32)
    if array.ndim != 3 or array.shape[-1] != 3 or not np.isfinite(array).all():
        raise ValueError("Expected finite HWC RGB input")
    return np.ascontiguousarray(array)


def gaussian(image, sigma_spatial: float = 1.0) -> np.ndarray:
    if not np.isfinite(sigma_spatial) or sigma_spatial <= 0:
        raise ValueError("Spatial sigma must be positive")
    return gaussian_filter(
        _image(image), sigma=(sigma_spatial, sigma_spatial, 0), mode="mirror"
    ).astype(np.float32, copy=False)


def bilateral(image, sigma_spatial: float = 2.0, sigma_color: float = 0.1) -> np.ndarray:
    if not all(np.isfinite(x) and x > 0 for x in (sigma_spatial, sigma_color)):
        raise ValueError("Spatial and color sigmas must be positive")
    result = denoise_bilateral(
        _image(image), sigma_spatial=sigma_spatial, sigma_color=sigma_color,
        mode="reflect", bins=10000, channel_axis=-1,
    )
    return np.asarray(result, dtype=np.float32)

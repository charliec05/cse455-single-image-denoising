"""Public image sources, fixed splits, and synthetic noise."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import urllib.request

import numpy as np
from PIL import Image
from scipy.signal import convolve2d


KODAK_IDS = tuple(f"kodim{i:02d}" for i in range(1, 25))
BERKELEY_DEV_IDS = ("159029", "20008", "155060", "286092", "100075", "61060")
ABLATION_IDS = tuple(f"kodim{i:02d}" for i in (1, 4, 7, 10, 13, 16, 19, 22))
KODAK_BASE = "https://r0k.us/graphics/kodak/kodak/"
BERKELEY_BASE = (
    "https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/bsds/"
    "BSDS300/html/images/plain/normal/color/"
)


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _download_dataset(data_root, name, split, ids, base_url, suffix):
    directory = Path(data_root).resolve() / name
    directory.mkdir(parents=True, exist_ok=True)
    manifest_path = directory / "manifest.json"
    previous = {}
    if manifest_path.exists():
        previous = {item["id"]: item for item in json.loads(manifest_path.read_text())}
    records = []
    for image_id in ids:
        path = directory / f"{image_id}{suffix}"
        url = base_url + path.name
        if not path.exists():
            request = urllib.request.Request(url, headers={"User-Agent": "CSE455-course-project/1.0"})
            with urllib.request.urlopen(request, timeout=45) as response:
                content = response.read()
            temporary = path.with_suffix(path.suffix + ".download")
            try:
                temporary.write_bytes(content)
                with Image.open(temporary) as image:
                    image.verify()
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
        digest = sha256_file(path)
        if image_id in previous and previous[image_id]["sha256"] != digest:
            raise ValueError(f"Image changed since its recorded download: {path}")
        with Image.open(path) as image:
            width, height = image.size
            if image.mode != "RGB" or min(width, height) < 256:
                raise ValueError(f"Expected an RGB image at least 256 pixels wide/high: {path}")
        records.append({
            "id": image_id, "dataset": name, "split": split,
            "path": str(path), "source_url": url, "sha256": digest,
            "width": width, "height": height,
        })
    temporary_manifest = manifest_path.with_suffix(".json.tmp")
    temporary_manifest.write_text(json.dumps(records, indent=2) + "\n")
    temporary_manifest.replace(manifest_path)
    return records


def download_kodak24(data_root: str | Path) -> list[dict]:
    return _download_dataset(data_root, "kodak24", "test", KODAK_IDS, KODAK_BASE, ".png")


def download_berkeley_dev(data_root: str | Path) -> list[dict]:
    return _download_dataset(
        data_root, "berkeley_dev", "dev", BERKELEY_DEV_IDS, BERKELEY_BASE, ".jpg"
    )


def load_image(path: str | Path, crop_size: int | None = 256) -> np.ndarray:
    with Image.open(path) as image:
        array = np.asarray(image.convert("RGB"), dtype=np.float32) / np.float32(255)
    if crop_size is not None:
        if crop_size <= 0 or min(array.shape[:2]) < crop_size:
            raise ValueError("Crop size must be positive and fit inside the image")
        top = (array.shape[0] - crop_size) // 2
        left = (array.shape[1] - crop_size) // 2
        array = array[top:top + crop_size, left:left + crop_size]
    return np.ascontiguousarray(array)


def _clean_image(image) -> np.ndarray:
    array = np.asarray(image, dtype=np.float32)
    if array.ndim != 3 or array.shape[-1] != 3 or not np.isfinite(array).all():
        raise ValueError("Expected finite HWC RGB values")
    if np.min(array) < 0 or np.max(array) > 1:
        raise ValueError("Clean image values must be in [0, 1]")
    return array


def add_noise(image, kind: str, level: float, seed: int) -> np.ndarray:
    """Gaussian level is sigma on [0,255]; Poisson level is peak count lambda."""
    clean = _clean_image(image)
    if not np.isfinite(level) or level <= 0:
        raise ValueError("Noise level must be positive")
    rng = np.random.default_rng(seed)
    if kind == "gaussian":
        noisy = clean + rng.standard_normal(clean.shape) * (level / 255)
    elif kind == "poisson":
        noisy = rng.poisson(clean.astype(np.float64) * level) / level
    else:
        raise ValueError(f"Unknown noise kind: {kind}")
    return np.asarray(noisy, dtype=np.float32)


def add_correlated_noise(image, sigma: float, rho: float, seed: int) -> np.ndarray:
    """Fixed marginal variance; rho=0 exactly matches add_noise Gaussian."""
    clean = _clean_image(image)
    if not np.isfinite(sigma) or sigma <= 0 or not np.isfinite(rho) or not 0 <= rho <= 1:
        raise ValueError("Require sigma > 0 and rho in [0, 1]")
    rng = np.random.default_rng(seed)
    white = rng.standard_normal(clean.shape)
    kernel = np.outer([1., 2., 1.], [1., 2., 1.])
    kernel /= np.sqrt(np.sum(kernel * kernel))
    canvas = rng.standard_normal((clean.shape[0] + 2, clean.shape[1] + 2, 3))
    correlated = np.stack([
        convolve2d(canvas[:, :, c], kernel, mode="valid") for c in range(3)
    ], axis=-1)
    noise = np.sqrt(1 - rho) * white + np.sqrt(rho) * correlated
    return np.asarray(clean + (sigma / 255) * noise, dtype=np.float32)

"""Compute an Otsu threshold and save a cleaned binary image."""

from __future__ import annotations

import argparse
import math
from numbers import Integral
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, grey_closing, grey_opening


def otsu_threshold(image: np.ndarray) -> int:
    """Return the first threshold at the maximum between-class variance."""
    gray = np.asarray(image)
    if gray.ndim != 2 or gray.size == 0:
        raise ValueError("Expected a non-empty, two-dimensional grayscale image.")
    if not np.issubdtype(gray.dtype, np.integer) or gray.min() < 0 or gray.max() > 255:
        raise ValueError("Grayscale intensities must be integers between 0 and 255.")

    counts = np.bincount(gray.astype(np.uint8, copy=False).ravel(), minlength=256)
    probabilities = counts / gray.size
    weighted = np.arange(256) * probabilities

    background = np.cumsum(probabilities)
    background_sum = np.cumsum(weighted)
    # Accumulate the foreground from the bright end, excluding bin t.
    foreground = np.r_[np.cumsum(probabilities[:0:-1])[::-1], 0.0]
    foreground_sum = np.r_[np.cumsum(weighted[:0:-1])[::-1], 0.0]

    valid = (background > 0) & (foreground > 0)
    variance = np.zeros(256)
    mean_difference = (background_sum[valid] / background[valid]
                       - foreground_sum[valid] / foreground[valid])
    variance[valid] = background[valid] * foreground[valid] * mean_difference**2
    return int(np.argmax(variance))


def binarize_image(
    input_path: str | Path,
    output_path: str | Path,
    sigma: float = 1.0,
    kernel_size: int = 3,
) -> int:
    """Save an 8-bit binary mask as PNG, BMP, TIFF or PGM and return its threshold."""
    if not math.isfinite(sigma):
        raise ValueError("Gaussian sigma must be finite.")
    if isinstance(kernel_size, bool) or not isinstance(kernel_size, Integral) or kernel_size < 1:
        raise ValueError("Kernel size must be a positive integer.")

    output_path = Path(output_path)
    output_format = Image.registered_extensions().get(output_path.suffix.lower())
    if output_format not in {"PNG", "BMP", "TIFF", "PPM"}:
        raise ValueError("Use a lossless output format such as PNG, BMP, TIFF or PGM.")

    with Image.open(input_path) as source:
        gray = np.asarray(source.convert("L"), dtype=np.uint8)
    if sigma > 0:
        smoothed = gaussian_filter(gray.astype(np.float32), sigma=sigma, mode="nearest")
        gray = np.rint(smoothed).astype(np.uint8)

    threshold = otsu_threshold(gray)
    mask = gray > threshold
    window = (kernel_size, kernel_size)
    opened = grey_opening(mask, size=window, mode="nearest")
    cleaned = grey_closing(opened, size=window, mode="nearest")
    Image.fromarray(cleaned.astype(np.uint8) * 255).save(output_path, format=output_format)
    return threshold


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Source image file")
    parser.add_argument("output", type=Path, help="Destination for the lossless mask")
    parser.add_argument("--sigma", type=float, default=1.0,
                        help="Gaussian sigma in pixels. Use 0 to skip smoothing (default: 1)")
    parser.add_argument("--kernel-size", type=int, default=3,
                        help="Width of the square cleanup kernel (default: 3)")
    args = parser.parse_args()
    try:
        threshold = binarize_image(args.input, args.output, args.sigma, args.kernel_size)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Otsu threshold {threshold}. Saved mask to {args.output}")


if __name__ == "__main__":
    main()

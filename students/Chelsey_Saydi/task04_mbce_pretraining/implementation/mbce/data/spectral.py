"""Spectral decomposition utilities for MBCE.

Implements the frequency-aware preprocessing described in the paper's
"Proposed Method" (Section II). Every ultrasound image is turned into:

  * a spatial view  -- histogram-equalised, denoised, resized, min-max scaled
  * three spectral sub-band views (low / mid / high) obtained by masking the
    centered 2-D Fourier transform with radial band masks and reconstructing
    each band with the inverse transform.

All spectral views are generated from the *same* preprocessed grayscale image
used for the spatial branch, so band construction is fully reproducible.
"""

import numpy as np
import torch

try:
    import cv2
    _HAS_CV2 = True
except Exception:  # pragma: no cover - optional dependency
    _HAS_CV2 = False

# Configuration (matches the values reported in the paper)
IMAGE_SIZE = 256          # H = W = 256 after resizing
LOW_CUTOFF = 0.25         # normalized radial cutoff for the low band
MID_CUTOFF = 0.65         # normalized radial cutoff separating mid / high bands
GAUSSIAN_SIGMA = 0.5      # Gaussian filter sigma used for speckle reduction
EPS = 1e-8                # avoids division by zero during min-max normalization

BANDS = ("low", "mid", "high")

_HANN_CACHE = {}
_MASK_CACHE = {}


def _hann2d(size):
    """Separable 2-D Hann window used to reduce spectral leakage."""
    if size not in _HANN_CACHE:
        w = np.hanning(size).astype(np.float32)
        _HANN_CACHE[size] = np.outer(w, w).astype(np.float32)
    return _HANN_CACHE[size]


def radial_masks(size=IMAGE_SIZE):
    """Return three non-overlapping binary masks (R_l, R_m, R_h).

    Frequency coordinates are centered so that ``u, v in {-c, ..., c-1}`` with
    ``c = size // 2``. The masks partition the spectrum such that
    ``R_l + R_m + R_h = 1`` over the valid frequency grid (Eqs. 6-8).
    """
    if size not in _MASK_CACHE:
        c = size // 2
        coords = np.arange(size) - c                      # {-c, ..., c-1}
        u, v = np.meshgrid(coords, coords, indexing="ij")
        rho = np.sqrt(u ** 2 + v ** 2)
        rho_max = np.sqrt(c ** 2 + c ** 2)                # sqrt(128^2 + 128^2)

        r_low = rho <= LOW_CUTOFF * rho_max
        r_mid = (rho > LOW_CUTOFF * rho_max) & (rho <= MID_CUTOFF * rho_max)
        r_high = (rho > MID_CUTOFF * rho_max) & (rho <= rho_max)
        _MASK_CACHE[size] = (r_low, r_mid, r_high)
    return _MASK_CACHE[size]


def _to_grayscale_uint8(image):
    """Coerce an arbitrary image array to a single-channel uint8 image."""
    img = np.asarray(image)
    if img.ndim == 3:
        if _HAS_CV2:
            img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        else:
            img = img.mean(axis=2)
    if img.dtype != np.uint8:
        mn, mx = float(img.min()), float(img.max())
        img = (img - mn) / (mx - mn + EPS) * 255.0
        img = img.astype(np.uint8)
    return img


def _equalize_hist(img_u8):
    if _HAS_CV2:
        return cv2.equalizeHist(img_u8)
    # numpy fallback: cumulative-distribution histogram equalization
    hist, _ = np.histogram(img_u8.flatten(), 256, [0, 256])
    cdf = hist.cumsum()
    cdf_masked = np.ma.masked_equal(cdf, 0)
    cdf_masked = (cdf_masked - cdf_masked.min()) * 255 / (cdf_masked.max() - cdf_masked.min())
    cdf = np.ma.filled(cdf_masked, 0).astype(np.uint8)
    return cdf[img_u8]


def _gaussian_blur(img_u8, sigma=GAUSSIAN_SIGMA):
    if _HAS_CV2:
        return cv2.GaussianBlur(img_u8, (0, 0), sigmaX=sigma)
    # Lightweight separable Gaussian fallback
    radius = max(1, int(3 * sigma))
    x = np.arange(-radius, radius + 1)
    kernel = np.exp(-(x ** 2) / (2 * sigma ** 2))
    kernel = (kernel / kernel.sum()).astype(np.float32)
    blurred = np.apply_along_axis(lambda m: np.convolve(m, kernel, mode="same"), 0, img_u8.astype(np.float32))
    blurred = np.apply_along_axis(lambda m: np.convolve(m, kernel, mode="same"), 1, blurred)
    return blurred.astype(np.uint8)


def _resize(img_u8, size):
    if _HAS_CV2:
        return cv2.resize(img_u8, (size, size), interpolation=cv2.INTER_CUBIC)
    # PIL fallback (bicubic)
    from PIL import Image
    return np.array(Image.fromarray(img_u8).resize((size, size), Image.BICUBIC))


def preprocess_grayscale(image, size=IMAGE_SIZE):
    """Full spatial preprocessing pipeline.

    histogram equalization -> Gaussian filtering (sigma=0.5) -> bicubic resize
    to ``size x size`` -> min-max normalization to [0, 1].

    Returns a ``float32`` array of shape ``(size, size)`` in [0, 1].
    """
    img = _to_grayscale_uint8(image)
    img = _equalize_hist(img)
    img = _gaussian_blur(img, GAUSSIAN_SIGMA)
    img = _resize(img, size)
    img = img.astype(np.float32)
    img = (img - img.min()) / (img.max() - img.min() + EPS)
    return img


def log_magnitude_spectrum(gray):
    """Log-magnitude spectrum M(u, v) = log(1 + |S(u, v)|) (Eq. 4)."""
    w = _hann2d(gray.shape[0])
    spectrum = np.fft.fftshift(np.fft.fft2(gray * w))
    return np.log1p(np.abs(spectrum)).astype(np.float32)


def decompose_bands(gray):
    """Decompose a preprocessed grayscale image into low/mid/high band views.

    Applies a Hann window, computes the centered FFT (Eq. 3), keeps each radial
    band in turn (Eq. 9), and reconstructs the band-limited image via the
    inverse transform (Eq. 10). Every reconstructed band is min-max normalized
    to [0, 1] (Eq. 11).

    Returns a dict ``{"low": arr, "mid": arr, "high": arr}`` of float32 arrays.
    """
    size = gray.shape[0]
    w = _hann2d(size)
    r_low, r_mid, r_high = radial_masks(size)

    spectrum = np.fft.fftshift(np.fft.fft2(gray * w))
    bands = {}
    for name, mask in (("low", r_low), ("mid", r_mid), ("high", r_high)):
        band_spectrum = spectrum * mask
        recon = np.abs(np.fft.ifft2(np.fft.ifftshift(band_spectrum))).astype(np.float32)
        recon = (recon - recon.min()) / (recon.max() - recon.min() + EPS)
        bands[name] = recon
    return bands


def to_3ch_tensor(arr):
    """Stack a single-channel float array into a 3-channel tensor (C, H, W)."""
    tensor = torch.from_numpy(np.ascontiguousarray(arr)).float().unsqueeze(0)
    return tensor.repeat(3, 1, 1)

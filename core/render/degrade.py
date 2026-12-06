"""Image degradation (Step 2e): photo-like damage to a rendered printout. Image only:
the signal and its truth are untouched (signal noise is a separate axis).

Severity 1-3 applies the whole chain with severity-scaled strength:
  grid fade        grid lines blended toward white (thermal paper ageing)
  geometry         rotation + perspective (one homography) and a crop of the
                   top/right/bottom edges; the left margin (calibration pulse) is kept
  curl             smooth vertical displacement along x (not a homography; stored, not undone)
  blur             Gaussian, as an out-of-focus phone photo
  resolution       downscale to an effective 220 / 160 / 100 dpi
  lighting, noise  Augraphy: LightingGradient, ShadowCast, SubtleNoise, InkBleed
  JPEG             saved as .jpg at quality 85 / 60 / 40

`homography` maps clean-image pixels to degraded-image pixels (rotation, perspective,
crop, scale), so a verifier can undo the geometry; curl remains as residual distortion.
Own seed: np.random.default_rng([seed, 51]); Augraphy is seeded via random / np.random.
"""
from __future__ import annotations

import random

import cv2
import numpy as np

DEGRADER_VERSION = "v1.1"  # v1.1: adds severity 4 (unreadable); s1-s3 unchanged
BACKGROUND = (200, 200, 200)   # table / background behind the paper (light grey: never "ink")

LEVELS = {
    1: {"rot_deg": (0.5, 2.0), "persp": 0.004, "crop": 0.000, "curl": 0.000, "fade": 0.0,
        "blur_px": 0.6, "dpi": 220, "jpeg": 85, "augraphy": ["LightingGradient"]},
    2: {"rot_deg": (2.0, 4.0), "persp": 0.012, "crop": 0.010, "curl": 0.002, "fade": 0.3,
        "blur_px": 1.2, "dpi": 160, "jpeg": 60, "augraphy": ["LightingGradient", "ShadowCast", "SubtleNoise"]},
    # s3 stays readable by a human: the grid must survive (NoiseTexturize and a 0.6 fade
    # erased it entirely, which makes measurement impossible rather than hard).
    3: {"rot_deg": (4.0, 8.0), "persp": 0.025, "crop": 0.020, "curl": 0.005, "fade": 0.4,
        "blur_px": 2.0, "dpi": 100, "jpeg": 40,
        "augraphy": ["LightingGradient", "ShadowCast", "SubtleNoise", "InkBleed"]},
    # s4 = deliberately unreadable (abstention set, Step 3): 50 dpi, heavy blur and texture.
    # Not part of the severity curve; human audit confirms it is unreadable (Step 4).
    4: {"rot_deg": (4.0, 8.0), "persp": 0.030, "crop": 0.020, "curl": 0.008, "fade": 0.6,
        "blur_px": 4.0, "dpi": 50, "jpeg": 25,
        "augraphy": ["LightingGradient", "ShadowCast", "NoiseTexturize", "InkBleed"]},
}


def _fade_grid(img, amount):
    """Blend non-ink pixels toward white (ink: luminance < 130 is kept)."""
    if amount <= 0:
        return img
    f = img.astype(np.float32)
    lum = f.mean(-1, keepdims=True)
    ink = lum < 130
    faded = f + (255 - f) * amount
    return np.where(ink, f, faded).astype(np.uint8)


def _augraphy(img, names, seed):
    import augraphy
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    for n in names:
        img = getattr(augraphy, n)(p=1)(img)
    return img


def degrade(src: str, dst: str, severity: int, seed: int, src_dpi: int = 300) -> dict:
    """Write a degraded copy of `src` to `dst` (.jpg). Returns metadata incl. the homography."""
    if severity not in LEVELS:
        raise ValueError("severity must be 1-3 (or 4 = unreadable)")
    L = LEVELS[severity]
    rng = np.random.default_rng([seed, 51])
    img = cv2.imread(src, cv2.IMREAD_COLOR)
    H0, W0 = img.shape[:2]
    clean_size = [W0, H0]
    img = _fade_grid(img, L["fade"])

    # geometry: rotation about the centre + random corner jitter (perspective)
    ang = float(rng.uniform(*L["rot_deg"]) * rng.choice([-1, 1]))
    R = np.vstack([cv2.getRotationMatrix2D((W0 / 2, H0 / 2), ang, 1.0), [0, 0, 1]])
    src_c = np.float32([[0, 0], [W0, 0], [W0, H0], [0, H0]])
    j = L["persp"] * min(W0, H0)
    dst_c = (src_c + rng.uniform(-j, j, size=(4, 2))).astype(np.float32)
    P = cv2.getPerspectiveTransform(src_c, dst_c)
    Hg = P @ R
    # enlarge the canvas so the whole page stays in the photo (page on a table)
    wc = cv2.perspectiveTransform(src_c[None], Hg)[0]
    pad = 0.01 * max(W0, H0)
    x0, y0 = wc.min(0) - pad
    W1, H1 = int(np.ceil(wc[:, 0].max() + pad - x0)), int(np.ceil(wc[:, 1].max() + pad - y0))
    Hg = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], float) @ Hg
    W0, H0 = W1, H1
    img = cv2.warpPerspective(img, Hg, (W0, H0), flags=cv2.INTER_LINEAR, borderValue=BACKGROUND)

    # curl: vertical displacement varying smoothly along x
    curl = None
    if L["curl"] > 0:
        amp = L["curl"] * H0 * float(rng.uniform(0.6, 1.0))
        lam = W0 * float(rng.uniform(0.6, 1.2))
        ph = float(rng.uniform(0, 2 * np.pi))
        xs, ys = np.meshgrid(np.arange(W0, dtype=np.float32), np.arange(H0, dtype=np.float32))
        ys = ys + (amp * np.sin(2 * np.pi * xs / lam + ph)).astype(np.float32)
        img = cv2.remap(img, xs, ys, cv2.INTER_LINEAR, borderValue=BACKGROUND)
        curl = {"amp_px": round(amp, 2), "wavelength_px": round(lam, 1), "phase": round(ph, 3)}

    # crop top / right / bottom (left margin holds the calibration pulse)
    top = int(L["crop"] * H0 * rng.uniform(0.3, 1.0))
    right = int(L["crop"] * W0 * rng.uniform(0.3, 1.0))
    bottom = int(L["crop"] * H0 * rng.uniform(0.3, 1.0))
    img = img[top:H0 - bottom, 0:W0 - right]
    T = np.array([[1, 0, 0], [0, 1, -top], [0, 0, 1]], float)

    # blur, then resample to the effective resolution
    if L["blur_px"] > 0:
        img = cv2.GaussianBlur(img, (0, 0), L["blur_px"])
    s = L["dpi"] / src_dpi
    img = cv2.resize(img, (max(1, round(img.shape[1] * s)), max(1, round(img.shape[0] * s))),
                     interpolation=cv2.INTER_AREA)
    S = np.diag([s, s, 1.0])

    aug_seed = int(rng.integers(0, 2 ** 31 - 1))
    img = _augraphy(img, L["augraphy"], aug_seed)
    cv2.imwrite(dst, img, [cv2.IMWRITE_JPEG_QUALITY, L["jpeg"]])

    Htot = S @ T @ Hg
    return {
        "severity": severity, "seed": [seed, 51], "degrader_version": DEGRADER_VERSION,
        "rotation_deg": round(ang, 3), "perspective_jitter_px": round(j, 1),
        "crop_px": {"top": top, "right": right, "bottom": bottom}, "curl": curl,
        "grid_fade": L["fade"], "blur_px": L["blur_px"], "effective_dpi": L["dpi"],
        "jpeg_quality": L["jpeg"], "augraphy": L["augraphy"], "augraphy_seed": aug_seed,
        "homography": [[round(float(x), 9) for x in row] for row in Htot],
        "clean_size": clean_size, "size": [int(img.shape[1]), int(img.shape[0])],
    }


def rectify(img: np.ndarray, homography, clean_size) -> np.ndarray:
    """Undo the stored geometry: map a degraded image back onto the clean canvas."""
    Hinv = np.linalg.inv(np.asarray(homography, float))
    return cv2.warpPerspective(img, Hinv, tuple(int(v) for v in clean_size),
                               flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255))

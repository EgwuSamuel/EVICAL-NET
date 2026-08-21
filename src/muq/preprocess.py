"""Patch standardisation and image integrity.

Turns heterogeneous inputs into fixed-size, normalised patches so every dataset
feeds the network identically (modality/geometry differences are absorbed here).

Two entry points:
    standardize_cell(path)         -> HxWxC float array in [0,1] (cell images)
    crop_field_box(path, box)      -> cell patch cropped from a field via bbox
The BBBC041 bounding_box uses {'minimum':{'r','c'}, 'maximum':{'r','c'}} (row/col).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image


def _resize_pad(img: np.ndarray, size: int, pad_mode: str) -> np.ndarray:
    """Resize the longer side to `size`, then pad to a square `size`x`size`."""
    h, w = img.shape[:2]
    scale = size / max(h, w)
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    pil = Image.fromarray(img).resize((nw, nh), Image.BILINEAR)
    r = np.asarray(pil)
    if r.ndim == 2:
        r = np.stack([r] * 3, axis=-1)
    ph, pw = size - nh, size - nw
    top, left = ph // 2, pw // 2
    pad = ((top, ph - top), (left, pw - left), (0, 0))
    np_mode = "reflect" if pad_mode == "reflect" and min(nh, nw) > 1 else "constant"
    return np.pad(r, pad, mode=np_mode)


def _normalize(arr: np.ndarray, method: str) -> np.ndarray:
    arr = arr.astype(np.float32)
    if method == "minmax":
        lo, hi = arr.min(), arr.max()
        return (arr - lo) / (hi - lo + 1e-6)
    if method == "imagenet":
        arr = arr / 255.0
        mean = np.array([0.485, 0.456, 0.406], np.float32)
        std = np.array([0.229, 0.224, 0.225], np.float32)
        return (arr - mean) / std
    return arr / 255.0  # 'none' -> just scale to [0,1]


def standardize_cell(path: str | Path, size: int = 128,
                     pad_mode: str = "reflect", normalize: str = "minmax") -> np.ndarray:
    img = np.asarray(Image.open(path).convert("RGB"))
    return _normalize(_resize_pad(img, size, pad_mode), normalize)


def resize_pad_uint8(path: str | Path, size: int = 128,
                     pad_mode: str = "reflect") -> np.ndarray:
    """Geometry-only standardisation to a uint8 HxWx3 patch (NO normalisation).

    This is what we cache to disk: decoding/resizing is the expensive step, while
    normalisation is a cheap vectorised op applied at load time. Caching uint8
    keeps the store ~4x smaller than float32.
    """
    img = np.asarray(Image.open(path).convert("RGB"))
    return _resize_pad(img, size, pad_mode).astype(np.uint8)


def normalize_uint8(batch: np.ndarray, method: str = "minmax") -> np.ndarray:
    """Vectorised normalisation of a cached uint8 patch (or NxHxWx3 batch)."""
    return _normalize(batch.astype(np.float32), method)


# --------------------------------------------------------------------------- #
# Reinhard (2001) stain / colour normalisation in lαβ space (pure numpy).
# Aligns each image's colour statistics to a fixed target (the NIH training
# appearance), reducing the cross-lab/scanner appearance shift that otherwise
# breaks generalisation to external datasets.
# --------------------------------------------------------------------------- #
_M_RGB2LMS = np.array([[0.3811, 0.5783, 0.0402],
                       [0.1967, 0.7244, 0.0782],
                       [0.0241, 0.1288, 0.8444]], dtype=np.float64)
_D = np.diag([1/np.sqrt(3), 1/np.sqrt(6), 1/np.sqrt(2)])
_E = np.array([[1, 1, 1], [1, 1, -2], [1, -1, 0]], dtype=np.float64)
_M_LMS2LAB = _D @ _E
_M_LMS2RGB = np.linalg.inv(_M_RGB2LMS)
_M_LAB2LMS = np.linalg.inv(_M_LMS2LAB)


def _rgb_to_lab(img01: np.ndarray) -> np.ndarray:
    lms = np.maximum(img01 @ _M_RGB2LMS.T, 1e-6)
    return np.log10(lms) @ _M_LMS2LAB.T


def _lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    lms = np.power(10.0, lab @ _M_LAB2LMS.T)
    return np.clip(lms @ _M_LMS2RGB.T, 0.0, 1.0)


def _tissue_mask(patch_uint8: np.ndarray, thr: int = 15) -> np.ndarray:
    """Boolean HxW mask of non-background pixels (excludes near-black padding /
    segmented background, which otherwise dominates colour statistics)."""
    return patch_uint8.max(axis=2) > thr


def compute_lab_target(patches_uint8: np.ndarray, sample: int = 2000,
                       seed: int = 0) -> dict:
    """Target lαβ mean/std over TISSUE pixels of a sample of (N,H,W,3) patches."""
    rng = np.random.default_rng(seed)
    n = len(patches_uint8)
    idx = rng.choice(n, size=min(sample, n), replace=False)
    means, stds = [], []
    for i in idx:
        p = np.asarray(patches_uint8[i])
        mask = _tissue_mask(p)
        if mask.sum() < 10:
            continue
        lab = _rgb_to_lab(p.astype(np.float64) / 255.0)[mask]
        means.append(lab.mean(0)); stds.append(lab.std(0))
    return {"mean": np.mean(means, 0).tolist(), "std": np.mean(stds, 0).tolist()}


def reinhard_transfer(patch_uint8: np.ndarray, tgt_mean, tgt_std) -> np.ndarray:
    """Transfer a patch's TISSUE colour stats to the target -> uint8 patch.

    Statistics are computed on non-background pixels only; the affine map is
    applied to all pixels, and background is re-zeroed to stay background.
    """
    p = np.asarray(patch_uint8)
    mask = _tissue_mask(p)
    lab = _rgb_to_lab(p.astype(np.float64) / 255.0)
    if mask.sum() >= 10:
        flat = lab[mask]
        m, s = flat.mean(0), flat.std(0) + 1e-6
        lab = (lab - m) / s * np.asarray(tgt_std) + np.asarray(tgt_mean)
    rgb = (_lab_to_rgb(lab) * 255.0).astype(np.uint8)
    rgb[~mask] = 0                      # keep background black, transfer tissue only
    return rgb


def circular_mask_uint8(patch: np.ndarray, radius_frac: float = 0.47) -> np.ndarray:
    """Isolate the centred cell: keep a centred disk, set the rest to black.

    Harmonises field-crop cells (busy background) to NIH's segmented-on-black
    structure so cross-dataset comparison reflects domain shift, not extraction
    style. radius_frac=0.47 reproduces NIH's ~31% black-background fraction.
    """
    h, w = patch.shape[:2]
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    yy, xx = np.ogrid[:h, :w]
    r = radius_frac * min(h, w)
    mask = (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r
    out = patch.copy()
    out[~mask] = 0
    return out


def crop_box_uint8(path: str | Path, box: dict, size: int = 128,
                   pad_mode: str = "reflect") -> np.ndarray:
    """Geometry-only crop of a bbox from a field image -> uint8 patch (no norm).

    Box format (BBBC041): {'minimum':{'r','c'}, 'maximum':{'r','c'}}.
    """
    img = np.asarray(Image.open(path).convert("RGB"))
    r0, c0 = max(0, int(box["minimum"]["r"])), max(0, int(box["minimum"]["c"]))
    r1, c1 = int(box["maximum"]["r"]), int(box["maximum"]["c"])
    crop = img[r0:r1, c0:c1]
    if crop.size == 0:
        crop = img
    return _resize_pad(crop, size, pad_mode).astype(np.uint8)


def patch_uint8_from_row(image_path: str, source_ref, size: int = 128,
                         pad_mode: str = "reflect") -> np.ndarray:
    """Row-aware standardisation: crop a bbox if source_ref carries one
    (BBBC041 cells), else resize the whole image (NIH pre-segmented cells)."""
    if isinstance(source_ref, str) and source_ref.strip().startswith("{"):
        try:
            box = json.loads(source_ref).get("box")
            if box and "minimum" in box:
                return crop_box_uint8(image_path, box, size, pad_mode)
        except (ValueError, KeyError, TypeError):
            pass
    return resize_pad_uint8(image_path, size, pad_mode)


def crop_field_box(path: str | Path, box: dict, size: int = 128,
                   pad_mode: str = "reflect", normalize: str = "minmax") -> np.ndarray:
    img = np.asarray(Image.open(path).convert("RGB"))
    r0, c0 = box["minimum"]["r"], box["minimum"]["c"]
    r1, c1 = box["maximum"]["r"], box["maximum"]["c"]
    r0, c0 = max(0, int(r0)), max(0, int(c0))
    crop = img[r0:int(r1), c0:int(c1)]
    if crop.size == 0:
        crop = img
    return _normalize(_resize_pad(crop, size, pad_mode), normalize)


def box_from_source_ref(source_ref: str) -> dict:
    """Parse the BBBC041 box dict stored in the manifest's source_ref."""
    return json.loads(source_ref)["box"]


def verify_readable(paths, sample: int = 200, seed: int = 0) -> dict:
    """Open a random sample of images; report unreadable/corrupt files + dims."""
    rng = np.random.default_rng(seed)
    paths = list(paths)
    idx = rng.choice(len(paths), size=min(sample, len(paths)), replace=False)
    dims, bad = [], []
    for i in idx:
        try:
            with Image.open(paths[i]) as im:
                dims.append(im.size)  # (w, h)
        except Exception as e:  # noqa: BLE001
            bad.append((str(paths[i]), type(e).__name__))
    ws = [d[0] for d in dims]; hs = [d[1] for d in dims]
    return {
        "checked": len(idx), "unreadable": len(bad), "bad_examples": bad[:5],
        "w_min": min(ws), "w_med": int(np.median(ws)), "w_max": max(ws),
        "h_min": min(hs), "h_med": int(np.median(hs)), "h_max": max(hs),
    }

"""PyTorch data plumbing built directly on the Phase-0 manifest.

A dataset/experiment is expressed as a *filter* over the unified manifest
(dataset, level, split) — never a bespoke loader. Cell patches are standardised
on the fly by muq.preprocess so every source feeds the network identically.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from . import preprocess


class CellManifestDataset(Dataset):
    """Cell-level rows from the manifest -> (CxHxW float tensor, label)."""

    def __init__(self, frame: pd.DataFrame, size: int = 128,
                 normalize: str = "minmax", pad_mode: str = "reflect"):
        self.df = frame.reset_index(drop=True)
        self.size, self.normalize, self.pad_mode = size, normalize, pad_mode

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i: int):
        row = self.df.iloc[i]
        arr = preprocess.standardize_cell(row.image_path, self.size,
                                          self.pad_mode, self.normalize)
        x = torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1))).float()
        y = int(row.label_int)
        return x, y


class CachedArrayDataset(Dataset):
    """Loads pre-standardised uint8 patches from a memmapped .npy (fast epochs).

    Normalisation is applied per item at load time (cheap), so the cache stays
    small (uint8) and normalisation strategy remains a config knob.
    """

    def __init__(self, x_path: str | Path, y_path: str | Path,
                 normalize: str = "minmax"):
        self.X = np.load(x_path, mmap_mode="r")     # (N,H,W,3) uint8
        self.y = np.load(y_path)                     # (N,) int
        self.normalize = normalize

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i: int):
        arr = preprocess.normalize_uint8(np.asarray(self.X[i]), self.normalize)
        x = torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1))).float()
        return x, int(self.y[i])


def make_cached_loader(x_path, y_path, *, normalize: str = "minmax",
                       batch_size: int = 64, shuffle: bool = False,
                       num_workers: int = 0) -> DataLoader:
    ds = CachedArrayDataset(x_path, y_path, normalize=normalize)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                      num_workers=num_workers, pin_memory=False)


class ArrayDataset(Dataset):
    """In-memory uint8 patches (N,H,W,3) -> normalised CxHxW tensors."""

    def __init__(self, X: np.ndarray, y: np.ndarray, normalize: str = "minmax"):
        self.X, self.y, self.normalize = X, y, normalize

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i: int):
        arr = preprocess.normalize_uint8(np.asarray(self.X[i]), self.normalize)
        x = torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1))).float()
        return x, int(self.y[i])


def make_array_loader(X, y, *, normalize="minmax", batch_size=64,
                      shuffle=False, num_workers=0) -> DataLoader:
    return DataLoader(ArrayDataset(X, y, normalize), batch_size=batch_size,
                      shuffle=shuffle, num_workers=num_workers, pin_memory=False)


def stratified_subsample(y: np.ndarray, max_n: int | None, seed: int = 0) -> np.ndarray:
    """Return indices of a class-stratified subsample (<= max_n). Keeps prevalence."""
    y = np.asarray(y)
    if max_n is None or len(y) <= max_n:
        return np.arange(len(y))
    rng = np.random.default_rng(seed)
    idx = []
    for cls in np.unique(y):
        pool = np.where(y == cls)[0]
        take = max(1, round(max_n * len(pool) / len(y)))
        idx.append(rng.choice(pool, size=min(take, len(pool)), replace=False))
    out = np.concatenate(idx)
    rng.shuffle(out)
    return out


def balanced_subsample(y: np.ndarray, per_class: int, seed: int = 0) -> np.ndarray:
    """Indices of a class-BALANCED subsample: up to `per_class` from each class.

    Used for the calibration comparison so ECE/AUC are estimable on heavily
    imbalanced external folds (e.g. BBBC041 at ~3% prevalence) and both classes
    are represented. The balanced protocol is stated explicitly in results.
    """
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    idx = []
    for cls in np.unique(y):
        pool = np.where(y == cls)[0]
        idx.append(rng.choice(pool, size=min(per_class, len(pool)), replace=False))
    out = np.concatenate(idx)
    rng.shuffle(out)
    return out


def load_manifest(manifests_dir: str | Path) -> pd.DataFrame:
    p = Path(manifests_dir) / "manifest_splits.parquet"
    if not p.exists():
        p = Path(manifests_dir) / "manifest_raw.parquet"
    return pd.read_parquet(p)


def subset(df: pd.DataFrame, *, dataset: str | None = None, level: str = "cell",
           split: str | None = None, lodo_role: str | None = None) -> pd.DataFrame:
    m = df["level"] == level
    if dataset is not None:
        m &= df["dataset"] == dataset
    if split is not None and "split" in df.columns:
        m &= df["split"] == split
    if lodo_role is not None and "lodo_role" in df.columns:
        m &= df["lodo_role"] == lodo_role
    return df[m].copy()


def make_loader(frame: pd.DataFrame, *, size: int = 128, normalize: str = "minmax",
                batch_size: int = 64, shuffle: bool = False, num_workers: int = 0,
                max_samples: int | None = None, seed: int = 0) -> DataLoader:
    if max_samples is not None and len(frame) > max_samples:
        frame = frame.sample(max_samples, random_state=seed)
    ds = CellManifestDataset(frame, size=size, normalize=normalize)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                      num_workers=num_workers, pin_memory=False,
                      persistent_workers=bool(num_workers))

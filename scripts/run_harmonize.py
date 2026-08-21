"""Harmonise cell extraction: apply the SAME circular cell-isolation mask to
every fold (NIH + external), writing data/processed_harm/.

Removes the segmented-on-black (NIH) vs busy-crop (BBBC041) structural confound
so the LODO comparison reflects genuine domain shift. Identical transform on both
datasets => any residual gap is real shift, not extraction style.

    python -u scripts/run_harmonize.py --folds nih_train nih_val nih_test bbbc041_all
"""
import _bootstrap  # noqa: F401
import argparse
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from tqdm import tqdm

from muq import preprocess as pp
from muq.utils import get_logger, project_root

log = get_logger()


def _transform(src: Path, dst: Path, prefix: str, radius_frac: float, workers: int):
    X = np.load(src / f"{prefix}_X.npy", mmap_mode="r")
    out = np.zeros((len(X), *X.shape[1:]), dtype=np.uint8)

    def work(i):
        return i, pp.circular_mask_uint8(np.asarray(X[i]), radius_frac)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for i, patch in tqdm(ex.map(work, range(len(X))), total=len(X), desc=prefix):
            out[i] = patch
    np.save(dst / f"{prefix}_X.npy", out)
    for suf in ("_y.npy", "_uid.npy"):
        s = src / f"{prefix}{suf}"
        if s.exists():
            shutil.copy(s, dst / f"{prefix}{suf}")
    black = (out.max(3) <= 15).mean()
    log.info("harmonised %s -> %s (%d patches, black_frac=%.2f)", prefix, dst, len(X), black)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/processed")
    ap.add_argument("--dst", default="data/processed_harm")
    ap.add_argument("--radius_frac", type=float, default=0.47)
    ap.add_argument("--folds", nargs="+",
                    default=["nih_train", "nih_val", "nih_test", "bbbc041_all"])
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    root = project_root()
    src = root / args.src; dst = root / args.dst; dst.mkdir(parents=True, exist_ok=True)
    for prefix in args.folds:
        if (src / f"{prefix}_X.npy").exists():
            _transform(src, dst, prefix, args.radius_frac, args.workers)
        else:
            log.warning("skip %s (no cache)", prefix)


if __name__ == "__main__":
    main()

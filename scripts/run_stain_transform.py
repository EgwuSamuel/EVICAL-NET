"""Generate stain-normalised caches from existing geometric caches (no re-decode).

Computes the target lαβ appearance from NIH-train tissue pixels, then applies
Reinhard transfer to every cached patch (NIH train/val/test + external folds),
writing parallel arrays under data/processed_stain/. Enables a clean
with/without-stain ablation (both cache variants kept).

    python -u scripts/run_stain_transform.py --folds nih_train nih_val nih_test bbbc041_all
"""
import _bootstrap  # noqa: F401
import argparse
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from tqdm import tqdm

from muq import preprocess as pp
from muq.utils import get_logger, project_root

log = get_logger()


def _transform_fold(src: Path, dst: Path, prefix: str, tgt: dict, workers: int):
    X = np.load(src / f"{prefix}_X.npy", mmap_mode="r")
    out = np.zeros((len(X), *X.shape[1:]), dtype=np.uint8)
    tm, ts = tgt["mean"], tgt["std"]

    def work(i):
        return i, pp.reinhard_transfer(np.asarray(X[i]), tm, ts)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for i, patch in tqdm(ex.map(work, range(len(X))), total=len(X), desc=prefix):
            out[i] = patch
    np.save(dst / f"{prefix}_X.npy", out)
    # copy labels / uids unchanged
    for suf in ("_y.npy", "_uid.npy"):
        s = src / f"{prefix}{suf}"
        if s.exists():
            shutil.copy(s, dst / f"{prefix}{suf}")
    log.info("stain-normalised %s -> %s (%d patches)", prefix, dst, len(X))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/processed")
    ap.add_argument("--dst", default="data/processed_stain")
    ap.add_argument("--target_from", default="nih_train")
    ap.add_argument("--folds", nargs="+",
                    default=["nih_train", "nih_val", "nih_test", "bbbc041_all"])
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    root = project_root()
    src = root / args.src; dst = root / args.dst; dst.mkdir(parents=True, exist_ok=True)

    nih = np.load(src / f"{args.target_from}_X.npy", mmap_mode="r")
    tgt = pp.compute_lab_target(nih, sample=2000)
    (root / "results").mkdir(exist_ok=True)
    (root / "results" / "stain_target.json").write_text(json.dumps(tgt, indent=2))
    log.info("stain target (lab) mean=%s std=%s",
             np.round(tgt["mean"], 3).tolist(), np.round(tgt["std"], 3).tolist())

    for prefix in args.folds:
        if (src / f"{prefix}_X.npy").exists():
            _transform_fold(src, dst, prefix, tgt, args.workers)
        else:
            log.warning("skip %s (no cache)", prefix)


if __name__ == "__main__":
    main()

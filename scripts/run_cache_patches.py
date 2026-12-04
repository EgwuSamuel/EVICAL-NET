"""One-time cache of standardised uint8 cell patches for fast CPU training.

For the chosen dataset/splits, decode+resize every cell ONCE and store as
    data/processed/<dataset>_<split>_X.npy   (N,size,size,3) uint8
    data/processed/<dataset>_<split>_y.npy   (N,) int64
    data/processed/<dataset>_<split>_uid.npy (N,) str
Subsequent epochs read these memmapped arrays (no PNG decoding), turning a
multi-hour CPU run into minutes.

    python scripts/run_cache_patches.py --dataset nih --splits train val test
"""
import _bootstrap  # noqa: F401
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from tqdm import tqdm

from muq import data_torch as dt
from muq import preprocess
from muq.utils import load_config, get_logger, project_root

log = get_logger()


def _cache_split(df, dataset, split, size, outdir, workers):
    # split == "all" -> every cell row of the dataset (used for external folds)
    sub = dt.subset(df, dataset=dataset, level="cell",
                    split=None if split == "all" else split)
    if sub.empty:
        log.warning("%s/%s: no rows, skipping", dataset, split); return
    rows = list(zip(sub.image_path.tolist(), sub.source_ref.tolist()))

    def load(row):
        path, sref = row
        return preprocess.patch_uint8_from_row(path, sref, size)  # box-aware

    X = np.zeros((len(rows), size, size, 3), dtype=np.uint8)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for i, arr in enumerate(tqdm(ex.map(load, rows), total=len(rows),
                                     desc=f"{dataset}/{split}")):
            X[i] = arr
    y = sub.label_int.to_numpy(dtype=np.int64)
    uid = sub.uid.to_numpy(dtype=object)
    np.save(outdir / f"{dataset}_{split}_X.npy", X)
    np.save(outdir / f"{dataset}_{split}_y.npy", y)
    np.save(outdir / f"{dataset}_{split}_uid.npy", uid)
    log.info("cached %s/%s: X=%s (%.0f MB) prevalence=%.3f",
             dataset, split, X.shape, X.nbytes / 1e6, y.mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_config", default="configs/data.yaml")
    ap.add_argument("--dataset", default="nih")
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--size", type=int, default=None, help="patch size (default: patch.size in configs/data.yaml)")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    root = project_root()
    dcfg = load_config(root / args.data_config)
    df = dt.load_manifest(root / dcfg["paths"]["manifests"])
    outdir = root / dcfg["paths"]["processed"]; outdir.mkdir(parents=True, exist_ok=True)
    args.size = args.size or dcfg["patch"]["size"]

    for sp in args.splits:
        _cache_split(df, args.dataset, sp, args.size, outdir, args.workers)


if __name__ == "__main__":
    main()

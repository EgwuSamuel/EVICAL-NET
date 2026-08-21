"""Build a SECOND external cell-level calibration site from MP-IDB.

MP-IDB ships whole fields + binary parasite masks (JPEG-compressed -> speckle).
We construct a high-precision, class-balanced cell set:
  * POSITIVES: windows centred on cleaned parasite blobs (morph-opened, size>=MIN).
  * NEGATIVES: tissue windows containing an RBC but NO parasite pixel anywhere
    inside a generously dilated mask (so negatives are confidently uninfected).
Each window is resized to `size` and circular-masked -> harmonised to NIH style.
Precision over recall: we don't need every cell, we need clean labels.

Output: data/processed_harm/mpidb_all_{X,y}.npy  (+ a QC montage).

    python -u scripts/build_mpidb_cells.py --limit 8 --qc     # test on 8 fields
    python -u scripts/build_mpidb_cells.py                     # full build
"""
import _bootstrap  # noqa: F401
import argparse
import glob
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from muq import preprocess as pp
from muq.utils import get_logger, project_root, set_seed

log = get_logger()
MPIDB = ("data/raw/mpidb/MP-IDB-The-Malaria-Parasite-Image-Database-"
         "for-Image-Processing-and-Analysis-master")
SPECIES = ["Falciparum", "Vivax", "Malariae", "Ovale"]


def _tissue_frac(win: np.ndarray) -> float:
    """Fraction of non-background (non-near-white) pixels."""
    return float((win.max(2) < 200).mean())


def _window(img, cy, cx, W):
    h, w = img.shape[:2]
    y0, x0 = max(0, cy - W // 2), max(0, cx - W // 2)
    return img[y0:min(h, cy + W // 2), x0:min(w, cx + W // 2)]


def extract_field(img, gt, W, min_par, neg_per_pos, rng):
    """Return lists of (patch96 uint8, label) for one field."""
    mask = gt > 127
    clean = ndimage.binary_opening(mask, iterations=2)
    lbl, n = ndimage.label(clean)
    if n == 0:
        return []
    sizes = ndimage.sum(np.ones_like(lbl), lbl, range(1, n + 1))
    keep = [i + 1 for i, s in enumerate(sizes) if s >= min_par]
    coms = ndimage.center_of_mass(clean, lbl, keep) if keep else []
    # exclusion zone for negatives: dilate the RAW mask generously
    excl = ndimage.binary_dilation(mask, iterations=8)

    out = []
    # positives
    for (cy, cx) in coms:
        win = _window(img, int(cy), int(cx), W)
        if win.size == 0:
            continue
        patch = pp.circular_mask_uint8(
            pp._resize_pad(win, 96, "reflect").astype(np.uint8))
        out.append((patch, 1))
    # negatives: random tissue windows with no parasite in the window
    h, w = img.shape[:2]
    n_neg, tries = 0, 0
    target = max(1, int(len(coms) * neg_per_pos))
    while n_neg < target and tries < target * 40:
        tries += 1
        cy, cx = rng.integers(W, h - W), rng.integers(W, w - W)
        if excl[cy - W // 2:cy + W // 2, cx - W // 2:cx + W // 2].any():
            continue
        win = _window(img, cy, cx, W)
        if _tissue_frac(win) < 0.35:            # must contain a cell
            continue
        patch = pp.circular_mask_uint8(
            pp._resize_pad(win, 96, "reflect").astype(np.uint8))
        out.append((patch, 0)); n_neg += 1
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--W", type=int, default=180, help="cell window px")
    ap.add_argument("--min_par", type=int, default=60, help="min parasite blob px")
    ap.add_argument("--neg_per_pos", type=float, default=1.0)
    ap.add_argument("--limit", type=int, default=0, help="limit fields (0=all)")
    ap.add_argument("--qc", action="store_true", help="save a QC montage only")
    ap.add_argument("--species", nargs="+", default=SPECIES,
                    help="species to include (default all; e.g. Vivax Malariae Ovale "
                         "for a true cross-species shift vs NIH's P. falciparum)")
    ap.add_argument("--seed", type=int, default=20260818)
    args = ap.parse_args()
    root = project_root(); set_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    log.info("species included: %s", args.species)
    fields = []
    for sp in args.species:
        for f in sorted(glob.glob(str(root / MPIDB / sp / "img" / "*"))):
            fields.append(f)
    if args.limit:
        fields = fields[:args.limit]
    log.info("extracting from %d MP-IDB fields (W=%d, min_par=%d)",
             len(fields), args.W, args.min_par)

    patches, labels, missing = [], [], 0
    for i, f in enumerate(fields):
        fp = Path(f)
        gt_dir = fp.parent.parent / "gt"
        base = "-".join(fp.stem.split("-")[:2])           # e.g. 1701151546-0013
        matches = list(gt_dir.glob(f"{base}*"))            # gt may add a stage suffix
        if not matches:
            missing += 1
            continue
        img = np.array(Image.open(f).convert("RGB"))
        gt = np.array(Image.open(matches[0]).convert("L"))
        for patch, lab in extract_field(img, gt, args.W, args.min_par,
                                        args.neg_per_pos, rng):
            patches.append(patch); labels.append(lab)
        if (i + 1) % 20 == 0:
            log.info("  %d/%d fields, %d cells so far", i + 1, len(fields), len(patches))

    if missing:
        log.warning("%d fields had no matching gt mask (skipped)", missing)
    X = np.stack(patches).astype(np.uint8); y = np.array(labels, np.int64)
    log.info("MP-IDB cells: %d total (%d parasitized, %d uninfected)",
             len(y), int(y.sum()), int((y == 0).sum()))

    figs = root / "results" / "figures"; figs.mkdir(parents=True, exist_ok=True)
    pos = X[y == 1][:8]; neg = X[y == 0][:8]
    if len(pos) and len(neg):
        mont = np.concatenate([np.concatenate(list(pos), 1),
                               np.concatenate(list(neg), 1)], 0)
        Image.fromarray(mont).save(figs / "mpidb_cells_qc.png")
        log.info("saved QC montage (row1=parasitized, row2=uninfected)")

    if not args.qc:
        out = root / "data" / "processed_harm"; out.mkdir(parents=True, exist_ok=True)
        np.save(out / "mpidb_all_X.npy", X); np.save(out / "mpidb_all_y.npy", y)
        log.info("saved -> data/processed_harm/mpidb_all_{X,y}.npy")


if __name__ == "__main__":
    main()

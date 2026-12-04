"""Rebuild the MP-IDB external cohort with RBC-CENTRED crops for BOTH classes.

The original builder (build_mpidb_cells.py) centred positive windows on the parasite but drew
negatives as random tissue windows, a label-correlated extraction artefact. Here every
sample is one segmented red blood cell, extracted exactly like BBBC041 cells: tight bounding box
-> resize/reflect-pad to 96 px -> the same circular mask (radius 0.47). The label comes from the
expert parasite mask:
  parasitized : >= MIN_PIX parasite pixels inside the RBC and >= 25% of the touching parasite blob(s)
  uninfected  : no parasite pixel within DILATE px of the RBC
  otherwise   : ambiguous -> excluded (reported)
Uninfected candidates that are mostly dark-purple (leukocytes, platelet clumps) are excluded.

Outputs (in --out):  <prefix>_X.npy (N,96,96,3 uint8), _y.npy, _group.npy (field id),
                     _species.npy, _retention.npy (fraction of the cell's parasite pixels inside
                     the circular mask; NaN for uninfected)
  prefix mpidbx = P. vivax / malariae / ovale (cross-species), mpidbf = P. falciparum (same species)
plus mpidb_rbc_stats.csv and QC montages.

    python scripts/build_mpidb_rbc.py --root <MP-IDB dir> --out data/processed_harm
"""
import argparse
import glob
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.filters import threshold_otsu
from skimage.measure import regionprops
from skimage.segmentation import clear_border, watershed

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from muq import preprocess as pp  # noqa: E402

SPECIES = {"Falciparum": "falciparum", "Vivax": "vivax", "Malariae": "malariae", "Ovale": "ovale"}
DS = 4            # segmentation runs at 1/4 resolution
MIN_PIX = 50      # min parasite pixels (full res) inside an RBC to call it parasitized
DILATE = 10       # full-res guard band (px) for confident negatives


def segment_rbcs(img):
    # Return a full-resolution label image of individual RBC candidates.
    H, W = img.shape[:2]
    small = np.asarray(Image.fromarray(img).resize((W // DS, H // DS), Image.BILINEAR)).astype(np.float32)
    g = ndi.gaussian_filter(small[..., 1], 1.0)
    t = threshold_otsu(g)
    bg_level = np.percentile(g, 95)
    fg = g < t + 0.25 * (bg_level - t)                  # lenient: keeps the paler RBC rims connected
    fg = ndi.binary_closing(fg, iterations=2)            # close rings around the central pallor
    fg = ndi.binary_opening(ndi.binary_fill_holes(fg), iterations=2)
    dist = ndi.distance_transform_edt(fg)
    # typical RBC radius = median height of the distance-map local maxima (one per cell, also inside clumps)
    cand = peak_local_max(dist, min_distance=4, labels=ndi.label(fg)[0], exclude_border=False)
    r_est = float(np.median(dist[tuple(cand.T)])) if len(cand) else 12.0
    peaks = peak_local_max(dist, min_distance=max(4, int(0.7 * r_est)), labels=ndi.label(fg)[0],
                           exclude_border=False)
    markers = np.zeros(dist.shape, np.int32)
    markers[tuple(peaks.T)] = np.arange(1, len(peaks) + 1)
    lab = watershed(-dist, markers, mask=fg)
    lab = clear_border(lab, buffer_size=3)
    props = regionprops(lab)
    if not props:
        return np.zeros((H, W), np.int32), {}
    areas = np.array([p.area for p in props])
    solid = np.array([p.solidity for p in props])
    med = np.median(areas[solid > 0.9]) if (solid > 0.9).sum() >= 5 else np.median(areas)
    def _aspect(p):
        h, w = p.bbox[2] - p.bbox[0], p.bbox[3] - p.bbox[1]
        return max(h, w) / max(1, min(h, w))
    keep = {p.label for p, a, s in zip(props, areas, solid)
            if 0.45 * med <= a <= 2.0 * med and s >= 0.90 and _aspect(p) <= 1.4}
    lab[~np.isin(lab, list(keep))] = 0
    full = np.asarray(Image.fromarray(lab.astype(np.int32)).resize((W, H), Image.NEAREST)).astype(np.int32)
    return full, {"r_est_small": r_est, "median_area_small": float(med), "candidates": len(props), "kept": len(keep)}


def process_field(img, gt, field_id, sp, size, rng):
    H, W = img.shape[:2]
    par = ndi.binary_opening(gt > 127, iterations=2)
    plab, npar = ndi.label(par)
    if npar:
        psize = ndi.sum(np.ones_like(plab), plab, range(1, npar + 1))
        small_blobs = np.where(psize < 60)[0] + 1
        par[np.isin(plab, small_blobs)] = False
        plab, npar = ndi.label(par)
        psize = ndi.sum(np.ones_like(plab), plab, range(1, npar + 1))
    guard = ndi.binary_dilation(gt > 127, iterations=DILATE)
    dark = img.max(2) < 0.55 * np.percentile(img.max(2), 95)        # dark purple (nuclei, parasites)

    lab, info = segment_rbcs(img)
    rows, crops = [], []
    captured = set()
    for p in regionprops(lab):
        r0, c0, r1, c1 = p.bbox
        cell = lab[r0:r1, c0:c1] == p.label
        pin = par[r0:r1, c0:c1] & cell
        n_in = int(pin.sum())
        touching = np.unique(plab[r0:r1, c0:c1][pin])
        touching = touching[touching > 0]
        blob_area = float(psize[touching - 1].sum()) if len(touching) else 0.0
        near = bool((guard[r0:r1, c0:c1] & cell).any())
        if n_in >= MIN_PIX and n_in >= 0.25 * blob_area:
            label = 1
            captured.update(touching.tolist())
        elif not near:
            if (dark[r0:r1, c0:c1] & cell).mean() > 0.15:      # leukocyte / platelet clump, not an RBC
                rows.append({"status": "excluded_dark"}); continue
            label = 0
        else:
            rows.append({"status": "ambiguous"}); continue
        # retention: share of this cell's parasite pixels inside the circular mask (radius 0.47*max side)
        ret = np.nan
        if label == 1:
            yy, xx = np.nonzero(pin)
            cy, cx = (r1 - r0 - 1) / 2.0, (c1 - c0 - 1) / 2.0
            ret = float((((yy - cy) ** 2 + (xx - cx) ** 2) <= (0.47 * max(r1 - r0, c1 - c0)) ** 2).mean())
        patch = pp.circular_mask_uint8(pp._resize_pad(img[r0:r1, c0:c1], size, "reflect").astype(np.uint8), 0.47)
        crops.append(patch)
        rows.append({"status": "kept", "y": label, "group": field_id, "species": sp, "retention": ret,
                     "area": int(p.area)})
    stats = {"field": field_id, "species": sp, "parasite_blobs": int(npar),
             "parasite_blobs_captured": len(captured), **info}
    return crops, rows, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="MP-IDB root with <Species>/img and <Species>/gt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=96)
    ap.add_argument("--limit", type=int, default=0, help="fields per species (0 = all)")
    args = ap.parse_args()
    root, out = Path(args.root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)

    data = {"mpidbx": [], "mpidbf": []}
    meta = {"mpidbx": [], "mpidbf": []}
    fstats, allrows = [], []
    fid = 0
    for folder, sp in SPECIES.items():
        imgs = sorted(glob.glob(str(root / folder / "img" / "*")))
        if args.limit:
            imgs = imgs[:args.limit]
        for f in imgs:
            gtf = root / folder / "gt" / Path(f).name
            if not gtf.exists():
                cand = sorted((root / folder / "gt").glob("-".join(Path(f).stem.split("-")[:2]) + "*"))
                if not cand:
                    continue
                gtf = cand[0]
            img = np.asarray(Image.open(f).convert("RGB"))
            gt = np.asarray(Image.open(gtf).convert("L"))
            crops, rows, st = process_field(img, gt, fid, sp, args.size, rng)
            key = "mpidbf" if sp == "falciparum" else "mpidbx"
            data[key] += crops
            meta[key] += [r for r in rows if r["status"] == "kept"]
            allrows += [{**r, "species": sp} for r in rows]
            fstats.append({**st, "file": Path(f).name})
            fid += 1
        print(f"{folder}: {len(imgs)} fields processed", flush=True)

    for key in data:
        if not data[key]:
            continue
        X = np.stack(data[key]).astype(np.uint8)
        m = pd.DataFrame(meta[key])
        np.save(out / f"{key}_all_X.npy", X)
        np.save(out / f"{key}_all_y.npy", m.y.to_numpy(np.int64))
        np.save(out / f"{key}_all_group.npy", m.group.to_numpy(np.int64))
        np.save(out / f"{key}_all_species.npy", m.species.to_numpy(str))
        np.save(out / f"{key}_all_retention.npy", m.retention.to_numpy(np.float32))
        # QC montage: rows 1-2 parasitized, rows 3-4 uninfected (6 cells per row)
        pos, neg = X[m.y.values == 1], X[m.y.values == 0]
        if len(pos) >= 12 and len(neg) >= 12:
            pi = rng.choice(len(pos), 12, replace=False)
            ni = rng.choice(len(neg), 12, replace=False)
            rows_img = [np.concatenate(list(arr[idx[r * 6:(r + 1) * 6]]), 1)
                        for arr, idx in ((pos, pi), (neg, ni)) for r in range(2)]
            Image.fromarray(np.concatenate(rows_img, 0)).save(out / f"{key}_qc.png")

    fs = pd.DataFrame(fstats)
    ar = pd.DataFrame(allrows)
    summ = []
    for sp, g in ar.groupby("species"):
        kept = g[g.status == "kept"]
        f = fs[fs.species == sp]
        summ.append({"species": sp, "fields": len(f), "parasitized": int((kept.y == 1).sum()),
                     "uninfected": int((kept.y == 0).sum()), "ambiguous_excluded": int((g.status == "ambiguous").sum()),
                     "dark_excluded": int((g.status == "excluded_dark").sum()),
                     "parasite_blobs": int(f.parasite_blobs.sum()),
                     "blobs_captured_in_kept_rbc": int(f.parasite_blobs_captured.sum()),
                     "median_retention": float(kept.retention.median()),
                     "share_pos_retention_below_0.8": float((kept.retention < 0.8).sum() / max(1, (kept.y == 1).sum()))})
    summ = pd.DataFrame(summ)
    summ.to_csv(out / "mpidb_rbc_stats.csv", index=False)
    fs.to_csv(out / "mpidb_rbc_fields.csv", index=False)
    print(summ.to_string(index=False))


if __name__ == "__main__":
    main()

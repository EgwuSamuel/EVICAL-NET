"""Multi-scale (cell -> field) evaluation on BBBC041.

Predicts every cell in a field with the EDL model, then aggregates to a field
infection decision three ways:
  * ours  : reliability-weighted, confidence-gated evidential OR (muq.multiscale)
  * mean  : average of cell parasite probabilities (naive)
  * max   : maximum cell parasite probability
Field labels come from the manifest (a field is infected if it has any parasite).
Demonstrates that evidential gated aggregation recovers infected fields that
probability-averaging dilutes away.

Alignment between the cell cache and the manifest is asserted (fails loudly).

    python scripts/run_multiscale.py --tag _harm --dataset bbbc041
"""
import _bootstrap  # noqa: F401
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from muq import data_torch as dt
from muq import edl, engine, inference, metrics, multiscale
from muq.utils import get_logger, load_config, project_root

log = get_logger()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="_harm")
    ap.add_argument("--dataset", default="bbbc041")
    ap.add_argument("--gate", type=float, default=0.5)
    args = ap.parse_args()
    root = project_root()
    tcfg = load_config(root / "configs/train.yaml")
    dcfg = load_config(root / "configs/data.yaml")
    dev = tcfg["device"]; size = tcfg["input"]["size"]; norm = tcfg["input"]["normalize"]
    proc = root / "data" / "processed_harm"

    man = pd.read_parquet(root / dcfg["paths"]["manifests"] / "manifest_splits.parquet")
    cells = man[(man.dataset == args.dataset) & (man.level == "cell")].reset_index(drop=True)
    fields = man[(man.dataset == args.dataset) & (man.level == "field")]
    y_cell = np.load(proc / f"{args.dataset}_all_y.npy")

    # --- alignment guard: cache order must match the manifest cell order ---
    assert len(cells) == len(y_cell), f"len mismatch {len(cells)} vs {len(y_cell)}"
    assert (cells.label_int.values == y_cell).all(), \
        "cache/manifest label mismatch -> misaligned; aborting"
    log.info("alignment OK: %d cells across %d fields", len(cells),
             cells.patient_id.nunique())

    # --- per-cell EDL predictions from the cache (mmap, memory-safe) ---
    model = edl.EvidentialCNN(num_classes=2, input_size=size)
    model.load_state_dict(torch.load(root / tcfg["paths"]["checkpoints"] /
                                     f"edl_nih{args.tag}.pt")["model"])
    loader = dt.make_cached_loader(proc / f"{args.dataset}_all_X.npy",
                                   proc / f"{args.dataset}_all_y.npy",
                                   normalize=norm, batch_size=256)
    probs, _ = engine.predict_proba_edl(model, loader, dev)     # (N,2)
    cert = inference.edl_certainty(model, loader, dev)          # (N,) reliability
    group = cells.patient_id.values

    # --- field labels ---
    flab = fields.set_index("patient_id").label_int.to_dict()

    # --- aggregate three ways ---
    agg = multiscale.aggregate_field(probs, group, reliability=cert, gate=args.gate)
    gids, p_ours = multiscale.field_predictions(agg)
    df = pd.DataFrame({"g": group, "p": probs[:, 1]})
    mean_p = df.groupby("g").p.mean(); max_p = df.groupby("g").p.max()
    y_field = np.array([flab[g] for g in gids])
    p_mean = mean_p.loc[gids].values; p_max = max_p.loc[gids].values

    log.info("field-level: %d fields (%d infected, %d clean)", len(y_field),
             int(y_field.sum()), int((y_field == 0).sum()))
    rows = []
    for name, p in [("evidential_gated_ours", p_ours), ("mean_cell", p_mean),
                    ("max_cell", p_max)]:
        pf = np.stack([1 - p, p], 1)
        m = metrics.summary(pf, y_field)
        rows.append({"aggregation": name,
                     **{k: round(float(m[k]), 4) for k in
                        ("accuracy", "auc", "sensitivity", "specificity", "ece")}})
        log.info("  %-22s acc=%.3f auc=%.3f sens=%.3f spec=%.3f ece=%.3f",
                 name, m["accuracy"], m["auc"], m["sensitivity"], m["specificity"], m["ece"])

    out = root / "results" / "tables"; out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / f"multiscale_{args.dataset}{args.tag}.csv", index=False)
    log.info("saved -> results/tables/multiscale_%s%s.csv", args.dataset, args.tag)


if __name__ == "__main__":
    main()

"""Phase 7 - statistical validation from dumped per-sample predictions.

For each fold: 95% bootstrap CIs on AUC/ECE/accuracy per method, plus paired
bootstrap tests of OUR methods (edl, edl_er_ours) vs the best baseline.

    python scripts/run_stats.py --tag _harm
"""
import _bootstrap  # noqa: F401
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from muq import stats
from muq.utils import get_logger, project_root

log = get_logger()

METHODS = ["softmax", "mc_dropout", "avg_fusion", "weighted_fusion",
           "rel_fusion", "edl", "edl_er_ours", "evical_net"]
OURS = ["evical_net", "edl_er_ours", "edl"]
BASELINES = ["softmax", "mc_dropout", "avg_fusion", "weighted_fusion", "rel_fusion"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="_harm")
    ap.add_argument("--n_boot", type=int, default=2000)
    args = ap.parse_args()
    root = project_root()
    p3 = root / "reports" / "phase3"
    tables = root / "results" / "tables"; tables.mkdir(parents=True, exist_ok=True)

    npzs = sorted(p3.glob(f"preds{args.tag}__*.npz"))
    if not npzs:
        raise SystemExit(f"no dumped preds preds{args.tag}__*.npz — run eval with --dump")

    ci_rows, diff_rows = [], []
    for npz in npzs:
        fold = npz.stem.split("__")[1]
        d = np.load(npz)
        y = d["y"]
        present = [m for m in METHODS if m in d.files]
        log.info("[%s] n=%d methods=%s", fold, len(y), present)

        for m in present:
            for metric in ("auc", "ece", "accuracy"):
                r = stats.bootstrap_ci(d[m], y, metric, n_boot=args.n_boot)
                ci_rows.append({"fold": fold, "method": m, "metric": metric,
                                **{k: round(v, 4) for k, v in r.items()}})

        # best baseline by ECE (calibration is the claim)
        base_present = [b for b in BASELINES if b in d.files]
        best_base = min(base_present, key=lambda b: stats.bootstrap_ci(d[b], y, "ece")["point"])
        for ours in [o for o in OURS if o in d.files]:
            for metric in ("ece", "auc"):
                r = stats.paired_diff(d[ours], d[best_base], y, metric, n_boot=args.n_boot)
                sig = "***" if r["p_value"] < 0.001 else "**" if r["p_value"] < 0.01 \
                    else "*" if r["p_value"] < 0.05 else "ns"
                diff_rows.append({"fold": fold, "comparison": f"{ours} - {best_base}",
                                  "metric": metric, **{k: round(v, 4) for k, v in r.items()},
                                  "sig": sig})
                log.info("  [%s] %s Δ%s = %+.4f (95%% CI %.4f..%.4f) p=%.4g %s",
                         fold, f"{ours} vs {best_base}", metric, r["diff"],
                         r["lo"], r["hi"], r["p_value"], sig)

    pd.DataFrame(ci_rows).to_csv(tables / f"phase7_ci{args.tag}.csv", index=False)
    pd.DataFrame(diff_rows).to_csv(tables / f"phase7_paired{args.tag}.csv", index=False)
    log.info("saved -> results/tables/phase7_ci%s.csv + phase7_paired%s.csv", args.tag, args.tag)


if __name__ == "__main__":
    main()

"""Phase 5 - selective prediction / defer-to-expert on the external fold.

Uses each method's predictive entropy to rank cases; sweeps coverage and reports
the risk-coverage curve + metrics at 80% autonomous coverage. Clinical framing:
how much sensitivity is retained while deferring only the most-uncertain smears.

    python scripts/run_selective.py --tag _harm --fold bbbc041_external
"""
import _bootstrap  # noqa: F401
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from muq import selective
from muq.plots import C, NICE
from muq.utils import get_logger, project_root

log = get_logger()
METHODS = ["softmax", "mc_dropout", "avg_fusion", "rel_fusion", "edl",
           "edl_er_ours", "evical_net"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="_harm")
    ap.add_argument("--fold", default="bbbc041_external")
    ap.add_argument("--coverage", type=float, default=0.8)
    args = ap.parse_args()
    root = project_root(); p3 = root / "reports" / "phase3"
    tables = root / "results" / "tables"; figs = root / "results" / "figures"
    tables.mkdir(parents=True, exist_ok=True)

    d = np.load(p3 / f"preds{args.tag}__{args.fold}.npz")
    y = d["y"]
    present = [m for m in METHODS if m in d.files]

    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    rows = []
    for m in present:
        probs = d[m]
        unc = selective.predictive_entropy(probs)
        rc = selective.risk_coverage(probs, y, unc)
        pt = selective.at_coverage(rc, args.coverage)
        rows.append({"method": m, "coverage": args.coverage,
                     "risk": round(pt["risk"], 4),
                     "sensitivity": round(pt["sensitivity"], 4),
                     "specificity": round(pt["specificity"], 4)})
        log.info("[%s] %-16s @cov=%.2f: risk=%.3f sens=%.3f spec=%.3f",
                 args.fold, m, args.coverage, pt["risk"], pt["sensitivity"], pt["specificity"])
        ax.plot(rc["coverage"], rc["risk"], "-", label=NICE.get(m, m),
                color=C.get(m, "#888"), lw=2 if m == "edl_er_ours" else 1)
    ax.set_xlabel("coverage (fraction auto-decided)"); ax.set_ylabel("selective risk (error)")
    ax.set_title(f"Risk-coverage on {args.fold}"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(figs / f"risk_coverage{args.tag}.png", dpi=150); plt.close(fig)

    pd.DataFrame(rows).to_csv(tables / f"phase5_selective{args.tag}.csv", index=False)
    log.info("saved -> results/tables/phase5_selective%s.csv + risk_coverage figure", args.tag)


if __name__ == "__main__":
    main()

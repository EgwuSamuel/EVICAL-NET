"""Phase 4 - OOD detection: does uncertainty separate in-domain from external?

Uses dumped per-sample predictions. Scores in-domain (NIH) vs external (BBBC041)
with several uncertainty signals and reports the separation AUROC. Expectation:
EDL vacuity / evidential entropy separate the domains; softmax confidence barely.

    python scripts/run_ood.py --tag _harm
"""
import _bootstrap  # noqa: F401
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from muq import ood, plots
from muq.utils import get_logger, project_root

log = get_logger()


def _scores(d):
    s = {
        "edl_vacuity": d["edl_vacuity"],
        "edl_entropy": ood.entropy(d["edl"]),
        "mc_dropout_entropy": ood.entropy(d["mc_dropout"]),
        "softmax_confidence": ood.confidence(d["softmax"]),
    }
    if "evical_net" in d.files:
        s["evical_net_entropy"] = ood.entropy(d["evical_net"])
    return s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="_harm")
    ap.add_argument("--in_fold", default="nih_indomain")
    ap.add_argument("--out_fold", default="bbbc041_external")
    args = ap.parse_args()
    root = project_root(); p3 = root / "reports" / "phase3"
    tables = root / "results" / "tables"; figs = root / "results" / "figures"
    tables.mkdir(parents=True, exist_ok=True)

    din = np.load(p3 / f"preds{args.tag}__{args.in_fold}.npz")
    dout = np.load(p3 / f"preds{args.tag}__{args.out_fold}.npz")
    sin, sout = _scores(din), _scores(dout)

    rows = []
    for name in sin:
        auroc = ood.ood_auroc(sin[name], sout[name])
        rows.append({"score": name, "ood_auroc": round(auroc, 4)})
        log.info("OOD-AUROC (%s vs %s) via %-20s = %.3f",
                 args.in_fold, args.out_fold, name, auroc)
    pd.DataFrame(rows).sort_values("ood_auroc", ascending=False).to_csv(
        tables / f"phase4_ood{args.tag}.csv", index=False)

    plots.ood_hist(sin["edl_vacuity"], sout["edl_vacuity"],
                   figs / f"ood_vacuity{args.tag}.png", xlabel="EDL vacuity")
    log.info("saved -> results/tables/phase4_ood%s.csv + ood_vacuity figure", args.tag)


if __name__ == "__main__":
    main()

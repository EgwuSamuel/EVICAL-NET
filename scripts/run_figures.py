"""Generate all available research figures into results/figures/.

Regenerates whatever the current results support:
  * Phase 1/2 training curves (from *_history.json)          -> always
  * Phase 3 ECE-by-fold + accuracy-by-fold (from lodo_results) -> once LODO run
As later phases produce data (reliability bins, risk-coverage, OOD scores),
their figures are added here too.
"""
import _bootstrap  # noqa: F401
from pathlib import Path

from muq import plots
from muq.utils import get_logger, project_root

log = get_logger()


def main() -> None:
    root = project_root()
    figs = root / "results" / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    p1 = root / "reports" / "phase1"
    p3 = root / "reports" / "phase3"

    made = []
    # Training curves
    for name, title in [("baseline_nih", "Softmax baseline (NIH)"),
                        ("edl_nih", "Evidential model / EDL (NIH)")]:
        hist = p1 / f"{name}_history.json"
        if hist.exists():
            plots.training_curves(hist, figs / f"training_{name}.png", title)
            made.append(f"training_{name}.png")

    # Headline: calibration + accuracy by fold
    lodo = p3 / "lodo_results.csv"
    if lodo.exists():
        plots.ece_by_fold(lodo, figs / "headline_ece_by_fold.png"); made.append("headline_ece_by_fold.png")
        plots.metric_by_fold(lodo, figs / "accuracy_by_fold.png", "accuracy"); made.append("accuracy_by_fold.png")
        plots.metric_by_fold(lodo, figs / "auc_by_fold.png", "auc"); made.append("auc_by_fold.png")
    else:
        log.info("no LODO results yet -> headline figures pending Phase 3")

    log.info("generated %d figure(s) in %s:\n  %s", len(made), figs, "\n  ".join(made))


if __name__ == "__main__":
    main()

"""Integrity checks + dataset-shift EDA.

Produces the numbers and figures that justify the LODO design: class balance,
patient counts, and the domain-shift matrix (how each external set differs from
the NIH training distribution).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .schema import summarize
from .utils import get_logger

log = get_logger()

# Axes of acquisition shift we care about, in order of expected severity.
SHIFT_AXES = ["species", "smear_type", "device", "magnification", "site"]


def integrity_report(df: pd.DataFrame) -> dict:
    """Cheap, decisive checks. Returns a dict of findings (also logged)."""
    findings = {
        "n_rows": len(df),
        "n_datasets": df.dataset.nunique(),
        "missing_image_paths": int(df.image_path.isnull().sum()),
        "dup_uids": int(df.uid.duplicated().sum()),
        "cell_rows": int((df.level == "cell").sum()),
        "field_rows": int((df.level == "field").sum()),
        "global_prevalence": round(float(df.label_int.mean()), 3),
    }
    for k, v in findings.items():
        log.info("integrity | %-22s = %s", k, v)
    return findings


def shift_matrix(df: pd.DataFrame, reference: str = "nih") -> pd.DataFrame:
    """For each dataset, mark on which axes it differs from the reference domain.

    A '≠' means a distribution shift the model will face at deployment; more
    marks ~ more severe out-of-distribution. This table becomes Table 1's
    companion in the study.
    """
    ref = df[df.dataset == reference]
    ref_vals = {ax: set(ref[ax].dropna().unique()) for ax in SHIFT_AXES}

    recs = []
    for ds, g in df.groupby("dataset"):
        row = {"dataset": ds}
        n_diff = 0
        for ax in SHIFT_AXES:
            vals = set(g[ax].dropna().unique())
            differs = ds != reference and not vals.issubset(ref_vals[ax])
            row[ax] = "shift" if differs else "same"
            n_diff += int(differs)
        row["shift_severity"] = n_diff
        recs.append(row)
    out = pd.DataFrame(recs).sort_values("shift_severity").reset_index(drop=True)
    return out


def save_figures(df: pd.DataFrame, outdir: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=True)

    # Class balance per dataset
    tab = df.groupby(["dataset", "label"]).size().unstack(fill_value=0)
    ax = tab.plot(kind="bar", stacked=True, figsize=(7, 4))
    ax.set_ylabel("samples"); ax.set_title("Class balance by dataset")
    plt.tight_layout(); plt.savefig(outdir / "class_balance.png", dpi=130); plt.close()

    # Patients per dataset (leakage-safety capacity)
    pat = df.groupby("dataset")["patient_id"].nunique()
    ax = pat.plot(kind="bar", figsize=(6, 4), color="#4C78A8")
    ax.set_ylabel("distinct patient/slide groups")
    ax.set_title("Grouping capacity for leakage-safe splits")
    plt.tight_layout(); plt.savefig(outdir / "patients_per_dataset.png", dpi=130); plt.close()

    log.info("figures written to %s", outdir)


def write_report(df: pd.DataFrame, reports_dir: Path) -> None:
    reports_dir.mkdir(parents=True, exist_ok=True)
    summ = summarize(df)
    shift = shift_matrix(df)
    summ.to_csv(reports_dir / "dataset_summary.csv", index=False)
    shift.to_csv(reports_dir / "shift_matrix.csv", index=False)
    save_figures(df, reports_dir / "figures")
    log.info("EDA summary:\n%s", summ.to_string(index=False))
    log.info("Shift matrix (vs nih):\n%s", shift.to_string(index=False))

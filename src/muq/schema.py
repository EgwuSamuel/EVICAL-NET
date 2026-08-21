"""The unified cross-dataset manifest schema.

Every dataset — however different its native format — is normalised into ONE
tabular schema so that in-domain training and Leave-One-Dataset-Out (LODO)
external validation are a matter of filtering rows, not rewriting code.

One row = one *sample*:
    * Track A (cell-level): a single segmented/cropped cell.
    * Track B (field-level): a whole microscopy field.

The `level` column distinguishes the two so a loader never mixes them by mistake.
"""
from __future__ import annotations

import pandas as pd

# Canonical column order for every manifest we write.
COLUMNS: list[str] = [
    "uid",              # stable unique id (sha1 of dataset+path+box)
    "dataset",          # nih | bbbc041 | mpidb | makerere
    "level",            # cell | field
    "image_path",       # path relative to data/ root
    "label",            # parasitized | uninfected
    "label_int",        # 1 = parasitized, 0 = uninfected
    "species",          # falciparum | vivax | malariae | ovale | mixed | unknown
    "smear_type",       # thin | thick
    "device",           # brightfield | smartphone
    "magnification",    # int or 'unknown'
    "stain",            # giemsa | unknown
    "site",             # geographic origin (proxy for acquisition domain)
    "patient_id",       # GROUPING KEY for leakage-safe splits (may be slide id)
    "parasite_count",   # field-level: n annotated parasites; cell-level: 0/1
    "source_ref",       # pointer back to native annotation (file / box index)
]

LABEL_TO_INT = {"uninfected": 0, "parasitized": 1}
PARASITE_CATEGORIES = {  # native class names that mean "infected" across datasets
    "gametocyte", "ring", "trophozoite", "schizont",
    "parasite", "parasitized", "infected",
}


def empty_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=COLUMNS)


def validate(df: pd.DataFrame, *, strict: bool = True) -> pd.DataFrame:
    """Assert the manifest is well-formed. Returns the frame (for chaining).

    Checks that matter for a world-class pipeline:
      - all required columns present, in order;
      - labels/label_int consistent;
      - no null uids and uids unique (no accidental duplication);
      - level in {cell, field}.
    """
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"manifest missing columns: {missing}")

    df = df[COLUMNS].copy()

    bad_level = set(df["level"]) - {"cell", "field"}
    if bad_level:
        raise ValueError(f"invalid level values: {bad_level}")

    bad_label = set(df["label"]) - set(LABEL_TO_INT)
    if bad_label:
        raise ValueError(f"invalid label values: {bad_label}")

    # label / label_int consistency
    expected = df["label"].map(LABEL_TO_INT)
    if not (expected == df["label_int"]).all():
        raise ValueError("label and label_int disagree on some rows")

    if df["uid"].isnull().any():
        raise ValueError("null uid present")
    dupes = df["uid"].duplicated().sum()
    if dupes:
        msg = f"{dupes} duplicate uid(s) — samples would leak/double-count"
        if strict:
            raise ValueError(msg)

    return df


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Per-dataset roll-up used in the data card and EDA report."""
    g = df.groupby("dataset")
    out = pd.DataFrame({
        "n_samples":   g.size(),
        "n_parasitized": g["label_int"].sum(),
        "prevalence":  g["label_int"].mean().round(3),
        "n_patients":  g["patient_id"].nunique(),
        "level":       g["level"].agg(lambda s: "/".join(sorted(set(s)))),
        "species":     g["species"].agg(lambda s: "/".join(sorted(set(s)))),
        "smear_type":  g["smear_type"].agg(lambda s: "/".join(sorted(set(s)))),
        "device":      g["device"].agg(lambda s: "/".join(sorted(set(s)))),
        "site":        g["site"].agg(lambda s: "/".join(sorted(set(s)))),
    })
    return out.reset_index()

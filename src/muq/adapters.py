"""Per-dataset manifest builders.

Each adapter reads a dataset's *native* layout and emits rows in the unified
schema (see muq.schema). Adapters never resize or copy pixels — they only index
and label. Actual patch extraction is a separate, cached step (preprocess).

Validation status (2026-08):
    NIH       fully implemented + tested against the real release layout.
    BBBC041   parses the official COCO-style JSON (training.json/test.json).
    MP-IDB    field-level index by species from the GitHub folder layout.
    Makerere  field-level index from the Dataverse bbox CSV (format may vary;
              docstring lists the expected columns — adjust after download).
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

from . import schema
from .schema import PARASITE_CATEGORIES
from .utils import get_logger, stable_uid

log = get_logger()

# NIH cell filenames encode the originating slide, e.g.
#   Parasitized: "C100P61ThinF_IMG_20150918_144104_cell_162.png"  -> C100P61
#   Uninfected:  "C1_thinF_IMG_20150604_104722_cell_9.png"        -> C1
# We use that slide id as the leakage-safe grouping key (patient_id).
_NIH_SLIDE_RE = re.compile(r"^(C\d+(?:P\d+)?)", re.IGNORECASE)


def _row(**kw: Any) -> dict:
    """Build one schema row, defaulting anything unspecified sensibly."""
    base = {c: None for c in schema.COLUMNS}
    base.update(kw)
    base["label_int"] = schema.LABEL_TO_INT[base["label"]]
    return base


# --------------------------------------------------------------------------- #
# NIH-NLM (primary, cell-level)
# --------------------------------------------------------------------------- #
def build_nih(root: Path, meta: dict) -> pd.DataFrame:
    """Index the NIH cell_images/{Parasitized,Uninfected} release.

    root: directory containing 'Parasitized' and 'Uninfected' subfolders.
    """
    rows: list[dict] = []
    folders = {"Parasitized": "parasitized", "Uninfected": "uninfected"}
    n_no_slide = 0
    for folder, label in folders.items():
        d = root / folder
        if not d.is_dir():
            raise FileNotFoundError(f"expected NIH folder missing: {d}")
        for p in sorted(d.glob("*.png")):
            m = _NIH_SLIDE_RE.match(p.name)
            slide = m.group(1).upper() if m else None
            if slide is None:
                n_no_slide += 1
                # Fallback grouping: file stem, so it is never split-shared blindly
                slide = f"UNK_{p.stem}"
            rows.append(_row(
                uid=stable_uid("nih", p.name),
                dataset="nih", level="cell",
                image_path=str(p),
                label=label,
                species=meta["species"], smear_type=meta["smear"],
                device=meta["device"], magnification=meta["magnification"],
                stain=meta["stain"], site=meta["site"],
                patient_id=slide,
                parasite_count=1 if label == "parasitized" else 0,
                source_ref=f"{folder}/{p.name}",
            ))
    df = pd.DataFrame(rows)
    n_slides = df["patient_id"].nunique()
    log.info("NIH: %d cells, %d slides (patient groups); %d files without slide id",
             len(df), n_slides, n_no_slide)
    if n_no_slide > 0.05 * len(df):
        log.warning("NIH: >5%% of files lack a parseable slide id — check the "
                    "release; leakage-safe grouping may be degraded.")
    return df


# --------------------------------------------------------------------------- #
# BBBC041 (external, field-level with cell boxes)
# --------------------------------------------------------------------------- #
def build_bbbc041(root: Path, meta: dict) -> pd.DataFrame:
    """Index BBBC041 from its COCO-style JSON annotation files.

    Emits BOTH levels:
      * field rows  (label = parasitized if the field has any parasite object);
      * cell rows   (one per bbox: parasite categories -> parasitized,
                     'red blood cell' -> uninfected; leukocyte/difficult skipped),
    with box coordinates stored in source_ref so preprocess can crop them.
    """
    rows: list[dict] = []
    jsons = [p for p in root.rglob("*.json")
             if p.stem.lower() in {"training", "test", "train"}]
    if not jsons:
        raise FileNotFoundError(f"no BBBC041 JSON annotations under {root}")

    for jf in jsons:
        records = json.loads(jf.read_text())
        for rec in records:
            img_rel = rec["image"]["pathname"].lstrip("/")
            img_path = root / img_rel
            objs = rec.get("objects", [])
            field_pos = False
            for i, ob in enumerate(objs):
                cat = str(ob["category"]).lower()
                bbox = ob.get("bounding_box", {})
                if cat in PARASITE_CATEGORIES:
                    lbl, field_pos = "parasitized", True
                elif cat in {"red blood cell", "rbc"}:
                    lbl = "uninfected"
                else:
                    continue  # leukocyte / difficult -> not a binary RBC sample
                rows.append(_row(
                    uid=stable_uid("bbbc041", img_rel, i),
                    dataset="bbbc041", level="cell",
                    image_path=str(img_path), label=lbl,
                    species=meta["species"], smear_type=meta["smear"],
                    device=meta["device"], magnification=meta["magnification"],
                    stain=meta["stain"], site=meta["site"],
                    patient_id=f"bbbc041::{Path(img_rel).stem}",  # field = group
                    parasite_count=1 if lbl == "parasitized" else 0,
                    source_ref=json.dumps({"box": bbox, "cat": cat}),
                ))
            rows.append(_row(
                uid=stable_uid("bbbc041-field", img_rel),
                dataset="bbbc041", level="field",
                image_path=str(img_path),
                label="parasitized" if field_pos else "uninfected",
                species=meta["species"], smear_type=meta["smear"],
                device=meta["device"], magnification=meta["magnification"],
                stain=meta["stain"], site=meta["site"],
                patient_id=f"bbbc041::{Path(img_rel).stem}",
                parasite_count=sum(1 for o in objs
                                   if str(o["category"]).lower() in PARASITE_CATEGORIES),
                source_ref=str(jf.name),
            ))
    df = pd.DataFrame(rows)
    log.info("BBBC041: %d rows (%d cell, %d field)",
             len(df), (df.level == "cell").sum(), (df.level == "field").sum())
    return df


# --------------------------------------------------------------------------- #
# MP-IDB (external, multi-species, field-level)
# --------------------------------------------------------------------------- #
def build_mpidb(root: Path, meta: dict) -> pd.DataFrame:
    """Index MP-IDB field images by species folder (Falciparum/Vivax/...).

    All MP-IDB images contain parasites, so every field is 'parasitized'.
    Species is taken from the folder name -> supports species-shift analysis.
    Cell-level extraction needs RBC segmentation and is a Track-A extension
    (left as future work; masks are indexed via source_ref for later use).
    """
    rows: list[dict] = []
    species_map = {"falciparum": "falciparum", "vivax": "vivax",
                   "malariae": "malariae", "ovale": "ovale"}
    # Field images live in per-species '.../<Species>/img/'. Masks ('gt/') and
    # individual parasite 'crops/' are excluded by requiring the 'img' parent.
    imgs = [p for p in root.rglob("*")
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
            and p.parent.name.lower() == "img"]
    for p in sorted(imgs):
        sp = "mixed"
        for key, val in species_map.items():
            if key in str(p).lower():
                sp = val
                break
        rows.append(_row(
            uid=stable_uid("mpidb", p.name),
            dataset="mpidb", level="field",
            image_path=str(p), label="parasitized",
            species=sp, smear_type=meta["smear"],
            device=meta["device"], magnification=meta["magnification"],
            stain=meta["stain"], site=meta["site"],
            patient_id=f"mpidb::{p.stem}",
            parasite_count=-1,  # -1 = not yet counted from mask
            source_ref=p.name,
        ))
    df = pd.DataFrame(rows)
    log.info("MP-IDB: %d field images across species=%s",
             len(df), sorted(df.species.unique()))
    return df


# --------------------------------------------------------------------------- #
# Makerere / Lacuna (external, smartphone, field-level)
# --------------------------------------------------------------------------- #
# Makerere CSV 'Class' values that indicate an infected field.
_MAKERERE_PARASITE = {"parasitized cell", "trophozoite", "gametocyte",
                      "ring", "schizont"}


def build_makerere(root: Path, meta: dict) -> pd.DataFrame:
    """Index Makerere smartphone-microscopy fields from 'Labels-CSV.csv'.

    Verified format of the Uganda thin-smear release:
        columns = [Image_name, xmin, ymin, width, height, Class]
        Class in {'Parasitized cell','Trophozoite','Gametocyte','WBC','Artifact'}.
    A field is 'parasitized' if it has any parasite-class box, else 'uninfected'
    (fields with only WBC/Artifact). This dataset annotates no uninfected RBCs,
    so it is used at FIELD level (a device/site-shift external test), not for
    cell-level classification. Images are JPEG under 'images/'.
    """
    csvs = [c for c in root.rglob("*.csv") if "labels" in c.name.lower()]
    if not csvs:
        csvs = list(root.rglob("*.csv"))
    if not csvs:
        raise FileNotFoundError(
            f"no Makerere Labels CSV under {root} — extract the RAR first")
    ann = pd.concat([pd.read_csv(c) for c in csvs], ignore_index=True)
    cols = {c.lower(): c for c in ann.columns}
    id_col = cols.get("image_name") or cols.get("image_id") or cols.get("filename")
    cls_col = cols.get("class") or cols.get("label")
    if id_col is None or cls_col is None:
        raise ValueError(f"Makerere CSV columns not recognised: {list(ann.columns)}")

    img_dir = next((d for d in root.rglob("images") if d.is_dir()), root)
    smear = "thin" if "thin" in root.name.lower() or "thin" in str(csvs[0]).lower() \
        else meta.get("smear", "thin")

    rows: list[dict] = []
    for img_name, grp in ann.groupby(id_col):
        classes = {str(c).strip().lower() for c in grp[cls_col]}
        n_par = int(sum(str(c).strip().lower() in _MAKERERE_PARASITE
                        for c in grp[cls_col]))
        img_path = img_dir / str(img_name)
        rows.append(_row(
            uid=stable_uid("makerere", img_name),
            dataset="makerere", level="field",
            image_path=str(img_path),
            label="parasitized" if n_par > 0 else "uninfected",
            species=meta["species"], smear_type=smear,
            device=meta["device"], magnification=meta["magnification"],
            stain=meta["stain"], site=meta["site"],
            patient_id=f"makerere::{Path(str(img_name)).stem}",  # no slide meta here
            parasite_count=n_par,
            source_ref=str(img_name),
        ))
    df = pd.DataFrame(rows)
    log.info("Makerere: %d fields (%d parasitized, %d uninfected); smear=%s",
             len(df), int((df.label == 'parasitized').sum()),
             int((df.label == 'uninfected').sum()), smear)
    return df


BUILDERS = {
    "nih": build_nih,
    "bbbc041": build_bbbc041,
    "mpidb": build_mpidb,
    "makerere": build_makerere,
}

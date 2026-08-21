# Data Card

Provenance, licensing, and known limitations of every dataset used. Kept in sync
with `configs/data.yaml`. Report figures/tables regenerate via `scripts/run_eda.py`.

## 1. NIH–NLM Thin Blood Smear (primary, cell-level)
- **Content:** 27,558 segmented single-cell images (13,779 parasitized /
  13,779 uninfected), Giemsa-stained thin smears, *P. falciparum*.
- **Acquisition:** 150 infected + 50 healthy patients, Chittagong Medical
  College Hospital, Bangladesh; expert-annotated (Mahidol-Oxford, Bangkok).
- **Source:** https://data.lhncbc.nlm.nih.gov/public/Malaria/cell_images.zip
- **License:** U.S. National Library of Medicine open-access (public domain).
- **Patient grouping:** slide id parsed from filename (`C###P##`) → used as
  `patient_id` for leakage-safe splits. *Caveat:* the segmented-cell release does
  not ship an explicit patient table; the filename-derived id is the best
  available grouping key and is documented as such.

## 2. BBBC041 — P. vivax (external)
- **Content:** 1,364 fields (~80k cells), bounding boxes for RBC, leukocyte, and
  4 parasite stages (ring/trophozoite/schizont/gametocyte).
- **Acquisition:** P. vivax patients, Manaus (Brazil) & Thailand; 3 expert annotators.
- **Source:** https://bbbc.broadinstitute.org/BBBC041
- **License:** **CC BY-NC-SA 3.0 — NON-COMMERCIAL.** State this in the paper;
  fine for academic research, not for commercial redistribution.
- **Shift vs NIH:** species (Pv), geography, magnification.

## 3. MP-IDB — Malaria Parasite Image Database (external)
- **Content:** 229 fields (~48k cells, 840 parasites), 4 species (Pf/Pv/Pm/Po),
  life-cycle-stage labels; ground-truth masks per image.
- **Source:** https://github.com/andrealoddo/MP-IDB-The-Malaria-Parasite-Image-Database-for-Image-Processing-and-Analysis
- **License:** MIT.
- **Shift vs NIH:** multi-species, different lab/staining. Cell-level extraction
  requires RBC segmentation (future Track-A extension); indexed at field level now.

## 4. Makerere / Lacuna — smartphone microscopy (external)
- **Content:** thick + thin smear fields captured on a smartphone mounted to a
  microscope; bounding boxes for parasites and white blood cells (~thousands of
  slides). *P. falciparum.*
- **Acquisition:** Mulago & Kiruddu hospitals, Uganda (Makerere AI Lab + MinoHealth).
- **Source:** Harvard Dataverse, DOI 10.7910/DVN/VEADSE
- **License:** verify exact CC terms on Dataverse before any redistribution.
- **Shift vs NIH:** **device (smartphone)**, African site, and — for thick films —
  a fundamentally different preparation with no individual RBCs (extreme OOD probe).

## Ethics
All four are de-identified, public research datasets released under their
respective open licenses; this study is secondary analysis only. No new human-
subject data is collected.

## Integration status (verified 2026-08-18)
| Dataset | Downloaded | Integrated | Rows | Real annotation format confirmed |
|---|---|---|---|---|
| NIH | ✅ 353 MB | ✅ train/in-domain | 27,558 cell | folder Parasitized/Uninfected; 200 slide groups |
| BBBC041 | ✅ 2.26 GB | ✅ external | 85,486 cell + 1,328 field | COCO-JSON, bbox min/max r,c; cats ring/troph/schizont/gametocyte |
| MP-IDB | ✅ 738 MB | ✅ external | 210 field | per-species `<Species>/img/`; 4 species |
| Makerere | ✅ 730 MB (Thin_Uganda) | ✅ external | 1,003 field | `Labels-CSV.csv` [Image_name,xmin,ymin,width,height,Class] |

**Deferred:** Makerere **Ghana thick** smears (`Thick_Ghana.part1-3.rar`, ~5 GB) — a
different preparation (no RBCs); reserved as the future *extreme-OOD* probe. All
raw archives (~4 GB) are kept under `data/raw/` (git-ignored); SHA-256 in
`manifests/archive_checksums.json`.

**LODO cell-classification caveat:** clean cell-level external validation is
NIH↔BBBC041 (both carry RBC-level labels). MP-IDB and Makerere annotate only
parasites (no uninfected RBCs), so they serve field-level / detection and
field-level OOD analysis — not binary cell classification.

## Integrity checks enforced by the pipeline
- unified-schema validation (`muq.schema.validate`);
- unique, non-null sample uids;
- label / label_int consistency;
- **hard leakage assertion**: every `patient_id` group lives in exactly one split.

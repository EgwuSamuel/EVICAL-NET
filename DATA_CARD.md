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
- **Content:** 210 fields (104 *P. falciparum*, 40 *P. vivax*, 37 *P. malariae*, 29 *P. ovale*) with expert
  binary parasite masks; no red-cell annotations.
- **Source:** https://github.com/andrealoddo/MP-IDB-The-Malaria-Parasite-Image-Database-for-Image-Processing-and-Analysis
- **License:** MIT.
- **Rebuilt cohort (`scripts/build_mpidb_rbc.py`):** red cells are segmented in every field (watershed on the
  distance transform) and cropped like BBBC041 cells. A cell is parasitised if at least 50 mask pixels lie inside
  it and they form at least 25% of the touching parasite blob; uninfected if no mask pixel lies within 10 px;
  otherwise it is excluded as ambiguous. Dark-purple uninfected candidates (leukocytes, platelet clumps) are
  excluded. Result: 8,753 cross-species cells (110 parasitised) and 7,139 *P. falciparum* cells (531
  parasitised). Per-species counts, parasite capture and retention are in `results/robustness/mpidb_rbc_stats.csv`.
- **Legacy cohort (`scripts/build_mpidb_cells.py`):** 271 cells; positives are windows centred on parasites and
  negatives are random tissue windows. Kept only for comparison, because the two classes are cropped differently.

## 4. Makerere / Lacuna — smartphone microscopy (not used in the study)
- Indexed by the manifest code (field level) but not used in the reported experiments; it annotates parasites
  and leukocytes only. Harvard Dataverse, DOI 10.7910/DVN/VEADSE (check the licence before redistribution).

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

**External-validation note:** BBBC041 carries red-cell boxes, so its cells are cropped from the annotations.
MP-IDB has parasite masks only, so its cell-level cohort is built by red-cell segmentation (section 3).

## Integrity checks enforced by the pipeline
- unified-schema validation (`muq.schema.validate`);
- unique, non-null sample uids;
- label / label_int consistency;
- **hard leakage assertion**: every `patient_id` group lives in exactly one split.

"""malaria-uq: calibrated evidential deep learning for malaria microscopy.

Phase 0 subpackage provides leakage-safe, fully-provenanced data engineering:
    muq.utils     - seeding, logging, checksums, config loading
    muq.schema    - the unified cross-dataset manifest schema + validation
    muq.adapters  - per-dataset manifest builders (NIH, BBBC041, MP-IDB, Makerere)
    muq.splits    - patient-grouped in-domain splits and LODO folds
    muq.eda       - integrity checks and dataset-shift summary statistics
"""

__version__ = "0.1.0"

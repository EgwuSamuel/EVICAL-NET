"""Integrity checks, dataset-shift matrix, and figures for the data card."""
import _bootstrap  # noqa: F401
import argparse

import pandas as pd

from muq import eda
from muq.utils import load_config, get_logger, project_root

log = get_logger()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    args = ap.parse_args()

    root = project_root()
    cfg = load_config(root / args.config)
    man_dir = root / cfg["paths"]["manifests"]
    reports = root / cfg["paths"]["reports"]

    path = man_dir / "manifest_splits.parquet"
    if not path.exists():
        path = man_dir / "manifest_raw.parquet"
    df = pd.read_parquet(path)

    eda.integrity_report(df)
    eda.write_report(df, reports)


if __name__ == "__main__":
    main()

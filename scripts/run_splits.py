"""Apply leakage-safe in-domain splits + LODO roles; save the split manifest.

Output:
    manifests/manifest_splits.parquet / .csv   (adds `split` and `lodo_role`)
"""
import _bootstrap  # noqa: F401
import argparse

import pandas as pd

from muq import splits
from muq.utils import load_config, get_logger, project_root, set_seed

log = get_logger()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    args = ap.parse_args()

    root = project_root()
    cfg = load_config(root / args.config)
    set_seed(cfg["seed"])
    man_dir = root / cfg["paths"]["manifests"]

    df = pd.read_parquet(man_dir / "manifest_raw.parquet")

    sp = cfg["splits"]
    df = splits.in_domain_split(
        df,
        dataset=sp["in_domain"]["dataset"],
        fractions=sp["in_domain"]["fractions"],
        group_key=sp["group_key"],
        stratify_by=sp["in_domain"]["stratify_by"],
        seed=cfg["seed"],
    )
    df = splits.lodo_folds(df, train_on=sp["lodo"]["train_on"],
                           hold_out=sp["lodo"]["hold_out"])

    df.to_parquet(man_dir / "manifest_splits.parquet", index=False)
    df.to_csv(man_dir / "manifest_splits.csv", index=False)
    log.info("wrote split manifest: %d rows", len(df))


if __name__ == "__main__":
    main()

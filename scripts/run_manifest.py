"""Build the unified manifest from every enabled dataset, validate, and save.

Outputs (committed as provenance):
    manifests/manifest_raw.parquet   full unified index
    manifests/manifest_raw.csv       human-readable copy
    reports/dataset_summary.csv      per-dataset roll-up
"""
import _bootstrap  # noqa: F401
import argparse
from pathlib import Path

import pandas as pd

from muq import adapters, schema
from muq.utils import load_config, get_logger, project_root, set_seed, git_revision

log = get_logger()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    args = ap.parse_args()

    root = project_root()
    cfg = load_config(root / args.config)
    set_seed(cfg["seed"])
    raw = root / cfg["paths"]["raw"]
    man_dir = root / cfg["paths"]["manifests"]
    man_dir.mkdir(parents=True, exist_ok=True)

    frames = []
    for key, d in cfg["datasets"].items():
        if not d.get("enabled", False):
            continue
        ds_root = raw / d["root"]
        if not ds_root.exists():
            # try raw/<key> (download.py extracts there) then configured root
            alt = raw / key
            ds_root = ds_root if ds_root.exists() else alt
        if not ds_root.exists():
            log.warning("%s enabled but raw data not found at %s — skipping", key, ds_root)
            continue
        log.info("building manifest: %s (%s)", key, ds_root)
        frames.append(adapters.BUILDERS[key](ds_root, d))

    if not frames:
        raise SystemExit("No datasets available. Run scripts/run_download.py first.")

    df = pd.concat(frames, ignore_index=True)
    df = schema.validate(df, strict=True)
    df.attrs["git"] = git_revision()

    df.to_parquet(man_dir / "manifest_raw.parquet", index=False)
    df.to_csv(man_dir / "manifest_raw.csv", index=False)
    schema.summarize(df).to_csv(man_dir / "dataset_summary.csv", index=False)
    log.info("wrote manifest: %d rows (git=%s)", len(df), df.attrs["git"])
    log.info("\n%s", schema.summarize(df).to_string(index=False))


if __name__ == "__main__":
    main()

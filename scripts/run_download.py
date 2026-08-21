"""Acquire raw datasets with checksum verification.

Handles HTTP-zip datasets automatically (NIH, BBBC041). For git (MP-IDB) and
Dataverse (Makerere) it prints the exact commands, because those are large and
you may want to run them deliberately / with credentials.

Usage:
    python scripts/run_download.py --only nih
    python scripts/run_download.py            # all enabled http datasets
"""
import _bootstrap  # noqa: F401
import argparse
import zipfile
from pathlib import Path

import requests

from muq.utils import load_config, get_logger, sha256_file, project_root, set_seed

log = get_logger()


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        log.info("already present: %s (%.1f MB)", dest.name, dest.stat().st_size / 1e6)
        return
    log.info("downloading %s -> %s", url, dest.name)
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        total = int(r.headers.get("Content-Length", 0))
        got = 0
        with open(dest, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk); got += len(chunk)
                if total:
                    print(f"\r  {got/1e6:7.1f}/{total/1e6:7.1f} MB", end="")
        print()
    log.info("done: %s", dest.name)


def _unzip(archive: Path, out: Path) -> None:
    if out.exists() and any(out.iterdir()):
        log.info("already extracted: %s", out)
        return
    out.mkdir(parents=True, exist_ok=True)
    log.info("extracting %s -> %s", archive.name, out)
    with zipfile.ZipFile(archive) as z:
        z.extractall(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--only", nargs="*", help="subset of dataset keys")
    args = ap.parse_args()

    root = project_root()
    cfg = load_config(root / args.config)
    set_seed(cfg["seed"])
    raw = root / cfg["paths"]["raw"]

    for key, d in cfg["datasets"].items():
        if args.only and key not in args.only:
            continue
        if not d.get("enabled", False):
            log.info("%s: disabled (enable in %s once ready)", key, args.config)
        dl = d.get("download", {})

        if "url" in dl:  # HTTP zip (NIH, BBBC041)
            archive = raw / dl["archive"]
            _download(dl["url"], archive)
            digest = sha256_file(archive)
            expected = dl.get("sha256")
            if expected and expected != digest:
                raise SystemExit(f"CHECKSUM MISMATCH for {key}: {digest} != {expected}")
            log.info("%s sha256=%s %s", key, digest,
                     "(verified)" if expected else "(record this in data.yaml)")
            _unzip(archive, raw / key)

        elif "git" in dl:  # MP-IDB
            log.info("%s: clone manually ->\n    git clone %s %s",
                     key, dl["git"], raw / key)

        elif "dataverse_doi" in dl:  # Makerere
            log.info("%s: download from Harvard Dataverse DOI %s into %s\n"
                     "    (Dataverse 'Access Dataset' -> Download; or use the "
                     "pyDataverse API with your token)",
                     key, dl["dataverse_doi"], raw / key)


if __name__ == "__main__":
    main()

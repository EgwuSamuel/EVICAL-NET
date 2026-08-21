"""Resumable, retrying downloader for large dataset archives.

Uses HTTP Range requests to resume a partial file, retrying on connection
drops (which are common on multi-GB research-data mirrors). Verifies the final
size against Content-Length and writes a .sha256 sidecar.

    python scripts/resumable_download.py <url> <dest> [--retries 100]
"""
import argparse
import hashlib
import os
import time

import requests


def head_size(url: str) -> int:
    r = requests.head(url, timeout=60, allow_redirects=True)
    r.raise_for_status()
    return int(r.headers.get("Content-Length", 0))


def download(url: str, dest: str, retries: int = 100) -> None:
    total = head_size(url)
    print(f"target size: {total/1e9:.2f} GB")
    attempt = 0
    while attempt < retries:
        have = os.path.getsize(dest) if os.path.exists(dest) else 0
        if total and have >= total:
            print("already complete")
            break
        headers = {"Range": f"bytes={have}-"} if have else {}
        mode = "ab" if have else "wb"
        try:
            with requests.get(url, stream=True, timeout=120, headers=headers) as r:
                if have and r.status_code != 206:
                    print(f"server ignored Range (status {r.status_code}); restarting")
                    os.remove(dest); continue
                r.raise_for_status()
                with open(dest, mode) as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk); have += len(chunk)
                        if total:
                            print(f"\r  {have/1e9:6.2f}/{total/1e9:6.2f} GB "
                                  f"({100*have/total:5.1f}%)", end="")
            print()
        except (requests.exceptions.ChunkedEncodingError,
                requests.exceptions.ConnectionError,
                requests.exceptions.ReadTimeout) as e:
            attempt += 1
            wait = min(30, 2 ** attempt)
            print(f"\n  [drop] {type(e).__name__}; retry {attempt}/{retries} in {wait}s")
            time.sleep(wait)
            continue
        if total and os.path.getsize(dest) >= total:
            break
    final = os.path.getsize(dest)
    if total and final < total:
        raise SystemExit(f"INCOMPLETE: {final}/{total} bytes after {retries} retries")
    h = hashlib.sha256()
    with open(dest, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    open(dest + ".sha256", "w").write(h.hexdigest())
    print(f"DONE {final} bytes  sha256={h.hexdigest()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("url"); ap.add_argument("dest")
    ap.add_argument("--retries", type=int, default=100)
    a = ap.parse_args()
    download(a.url, a.dest, a.retries)

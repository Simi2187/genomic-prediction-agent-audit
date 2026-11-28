"""Download and verify the Genomes to Fields 2022 competition data."""

from __future__ import annotations

import re
import sys
import time
from pathlib import Path

import httpx

BASE = ("https://data.cyverse.org/dav-anon/iplant/projects/commons_repo/curated/"
        "GenomesToFields_GenotypeByEnvironment_PredictionCompetition_2023")
OUT = Path(__file__).resolve().parents[1] / "data" / "raw" / "g2f2022"
FOLDERS = ["Training_data", "Testing_data", ""]
TOP_FILES = {"readme.txt", "COMPETITION_DATA_README.docx"}


def client() -> httpx.Client:
    return httpx.Client(trust_env=False, timeout=httpx.Timeout(60.0, read=600.0), follow_redirects=True)


def listing(c: httpx.Client, folder: str) -> dict[str, int]:
    url = f"{BASE}/{folder}/" if folder else f"{BASE}/"
    for attempt in range(120):  # the server is intermittently unavailable (503); keep trying ~1-2 h
        try:
            r = c.request("PROPFIND", url, headers={"Depth": "1"})
            if r.status_code in (200, 207):
                files = {}
                for resp in re.findall(r"<(?:\w+:)?response\b[^>]*>(.*?)</(?:\w+:)?response>", r.text, flags=re.S | re.I):
                    href = re.search(r"<(?:\w+:)?href>([^<]+)</(?:\w+:)?href>", resp, flags=re.I)
                    size = re.search(r"<(?:\w+:)?getcontentlength>(\d+)", resp, flags=re.I)
                    if href and size:
                        name = href.group(1).rstrip("/").split("/")[-1]
                        files[name] = int(size.group(1))
                if files:  # an empty listing is never accepted as success
                    return files
            print(f"  listing {folder or '/'}: status {r.status_code}, retrying", flush=True)
        except httpx.HTTPError:
            pass
        time.sleep(min(60, 5 * (attempt + 1)))
    raise RuntimeError(f"could not list {url}")


def fetch(c: httpx.Client, rel: str, size: int) -> bool:
    dest = OUT / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size == size:
        return True
    if dest.exists() and dest.stat().st_size > size:
        dest.unlink()
    for attempt in range(40):
        have = dest.stat().st_size if dest.exists() else 0
        headers = {"Range": f"bytes={have}-"} if have else {}
        try:
            with c.stream("GET", f"{BASE}/{rel}", headers=headers) as r:
                if r.status_code == 416 and have:
                    # The WebDAV listing can be stale (seen: listing 79,996 B, served 80,005 B).
                    # Accept the file when its size equals what the server actually serves.
                    served = int(c.head(f"{BASE}/{rel}").headers.get("content-length", -1))
                    if served == have:
                        print(f"  note {rel}: listing says {size:,d} B, server serves {served:,d} B; accepted",
                              flush=True)
                        return True
                if r.status_code not in (200, 206):
                    raise httpx.HTTPStatusError(f"status {r.status_code}", request=r.request, response=r)
                mode = "ab" if (have and r.status_code == 206) else "wb"
                with open(dest, mode) as fh:
                    for chunk in r.iter_bytes(1 << 20):
                        fh.write(chunk)
            if dest.stat().st_size == size:
                return True
        except httpx.HTTPError as exc:
            print(f"  retry {attempt + 1} {rel}: {exc}", flush=True)
        time.sleep(min(60, 5 * (attempt + 1)))
    return False


def main() -> int:
    ok = True
    n_files = 0
    with client() as c:
        for folder in FOLDERS:
            try:
                files = listing(c, folder)
            except RuntimeError as exc:
                print(f"FAIL listing: {exc}", flush=True)
                ok = False
                continue
            n_files += len(files)
            if not folder:
                files = {k: v for k, v in files.items() if k in TOP_FILES}
            for name, size in sorted(files.items()):
                rel = f"{folder}/{name}" if folder else name
                done = fetch(c, rel, size)
                ok &= done
                print(f"{'OK  ' if done else 'FAIL'} {size:>12,d}  {rel}", flush=True)
    ok &= n_files >= 17  # 9 training + 6 testing + 2 top-level files expected
    print(f"{n_files} files listed. " + ("ALL COMPLETE" if ok else "INCOMPLETE - re-run this script"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

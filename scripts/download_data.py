"""Download authentic, openly licensed datasets for the Path B SAMe prototype.

Sources (verified, non-restricted):
  1. Uberon Anatomy Ontology (`basic.obo`, OBO Foundry, CC BY 3.0)
     http://purl.obolibrary.org/obo/uberon/basic.obo
  2. PMC-Patients (`PMC-Patients.csv`, PubMed Central case reports, CC BY-NC-SA 4.0)
     https://huggingface.co/datasets/zhengyun21/PMC-Patients/resolve/main/PMC-Patients.csv

NOTE: This is a Path B public-data substitute for MIMIC-IV-Note v2.2 (which requires
PhysioNet credentialed access + CITI training + DUA). It does NOT redistribute or
reproduce MIMIC-IV-Note v2.2 or SAMe's exact published MIMIC benchmark numbers.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import requests
from tqdm import tqdm

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"

SOURCES = {
    "uberon": {
        "filename": "uberon_basic.obo",
        "url": "http://purl.obolibrary.org/obo/uberon/basic.obo",
        "license": "CC BY 3.0",
        "citation": "Mungall et al., Uberon, Genome Biology 2012 (OBO Foundry)",
    },
    "pmc_patients": {
        "filename": "PMC-Patients.csv",
        "url": "https://huggingface.co/datasets/zhengyun21/PMC-Patients/resolve/main/PMC-Patients.csv",
        "license": "CC BY-NC-SA 4.0",
        "citation": "Zhao et al., PMC-Patients, Scientific Data 2023 (zhengyun21/PMC-Patients)",
    },
}


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def download_file(url: str, dest: Path, force: bool = False) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0 and not force:
        print(f"[skip] {dest.name} already exists ({dest.stat().st_size / 1e6:.2f} MB)")
        return dest

    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=60, allow_redirects=True) as r:
        r.raise_for_status()
        total = int(r.headers.get("Content-Length", 0))
        with tmp.open("wb") as f, tqdm(
            total=total if total > 0 else None,
            unit="B",
            unit_scale=True,
            desc=dest.name,
        ) as bar:
            for chunk in r.iter_content(chunk_size=1 << 20):
                if chunk:
                    f.write(chunk)
                    bar.update(len(chunk))
    tmp.replace(dest)
    print(f"[done] {dest.name} ({dest.stat().st_size / 1e6:.2f} MB)")
    return dest


def main() -> int:
    parser = argparse.ArgumentParser(description="Download authentic open datasets for SAMe Path B prototype.")
    parser.add_argument("--only", choices=list(SOURCES.keys()), help="Download only one source.")
    parser.add_argument("--force", action="store_true", help="Re-download existing files.")
    args = parser.parse_args()

    keys = [args.only] if args.only else list(SOURCES.keys())
    manifest_path = RAW_DIR / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}

    for key in keys:
        meta = SOURCES[key]
        dest = RAW_DIR / meta["filename"]
        download_file(meta["url"], dest, force=args.force)
        manifest[key] = {
            **meta,
            "path": str(dest),
            "bytes": dest.stat().st_size,
            "sha256": sha256_file(dest),
        }

    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[manifest] updated {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

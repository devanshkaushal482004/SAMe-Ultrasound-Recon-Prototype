"""Resumable multi-stream range downloader for TotalSegmentator v2.0.1 full (HF CT-Lite mirror).

Downloads `Masks.zip` (823 MB) first, then `Images.zip` (22.6 GB) with 8 parallel byte-range
streams and automatic retries. Logs progress clearly.

Source: https://huggingface.co/datasets/YongchengYAO/TotalSegmentator-CT-Lite
(Verbatim CC BY 4.0 derivative of Zenodo 10047292 / TotalSegmentator v2.0.1, 1228 CTs.)
"""

from __future__ import annotations

import concurrent.futures
import json
import sys
import time
import urllib.request
from pathlib import Path

BASE = "https://huggingface.co/datasets/YongchengYAO/TotalSegmentator-CT-Lite/resolve/main"
OUT_DIR = Path(__file__).resolve().parents[2] / "data" / "raw" / "totalseg_v201_full"
CHUNK_BYTES = 16 * 1024 * 1024  # 16 MB per part chunk
WORKERS = 8


def get_remote_size(url: str) -> int:
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=20) as r:
        # Handle redirect length cleanly
        cl = r.headers.get("Content-Length")
        if cl:
            return int(cl)
    req2 = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
    with urllib.request.urlopen(req2, timeout=20) as r:
        cr = r.headers.get("Content-Range", "")
        return int(cr.split("/")[-1])


def download_file_parallel(filename: str) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / filename
    url = f"{BASE}/{filename}"
    total = get_remote_size(url)
    if out_path.exists() and out_path.stat().st_size == total:
        print(f"[SKIP] {filename} already complete ({total / 1e9:.3f} GB)", flush=True)
        return out_path

    parts_dir = OUT_DIR / f".parts_{filename}"
    parts_dir.mkdir(parents=True, exist_ok=True)
    n_chunks = (total + CHUNK_BYTES - 1) // CHUNK_BYTES
    print(f"[START] {filename}: {total / 1e9:.3f} GB across {n_chunks} chunks ({WORKERS} workers)", flush=True)

    def fetch_chunk(idx: int) -> int:
        start = idx * CHUNK_BYTES
        end = min(total - 1, start + CHUNK_BYTES - 1)
        expected = end - start + 1
        pp = parts_dir / f"{idx:05d}.part"
        if pp.exists() and pp.stat().st_size == expected:
            return 0  # already done
        for attempt in range(8):
            try:
                req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
                with urllib.request.urlopen(req, timeout=60) as r:
                    data = r.read()
                if len(data) != expected:
                    raise IOError(f"Short read {len(data)} != {expected}")
                tmp = parts_dir / f"{idx:05d}.tmp"
                tmp.write_bytes(data)
                tmp.replace(pp)
                return expected
            except Exception as e:
                wait = min(20, 2 ** attempt)
                if attempt == 7:
                    raise RuntimeError(f"Chunk {idx} failed after 8 attempts: {e}") from e
                time.sleep(wait)
        return 0

    t0 = time.time()
    done_bytes = 0
    done_chunks = 0
    last_log = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = [ex.submit(fetch_chunk, i) for i in range(n_chunks)]
        for fut in concurrent.futures.as_completed(futs):
            b = fut.result()
            done_bytes += b
            done_chunks += 1
            now = time.time()
            if now - last_log >= 15 or done_chunks == n_chunks:
                elapsed = max(now - t0, 1e-3)
                rate = done_bytes / 1e6 / elapsed
                rem = max(0, n_chunks - done_chunks)
                pct = 100.0 * done_chunks / n_chunks
                print(f"  [{filename}] {done_chunks}/{n_chunks} ({pct:.1f}%) | avg {rate:.2f} MB/s | rem={rem} chunks", flush=True)
                last_log = now

    print(f"[MERGE] Assembling {filename}...", flush=True)
    with out_path.open("wb") as out_f:
        for idx in range(n_chunks):
            pp = parts_dir / f"{idx:05d}.part"
            out_f.write(pp.read_bytes())
    assert out_path.stat().st_size == total, f"Size mismatch: {out_path.stat().st_size} != {total}"
    # Clean up parts once verified
    for pp in parts_dir.glob("*"):
        pp.unlink()
    parts_dir.rmdir()
    print(f"[DONE] {filename} verified ({total / 1e9:.3f} GB) in {(time.time() - t0)/60:.2f} min", flush=True)
    return out_path


if __name__ == "__main__":
    targets = sys.argv[1:] if len(sys.argv) > 1 else ["Masks.zip", "Images.zip"]
    for fn in targets:
        download_file_parallel(fn)

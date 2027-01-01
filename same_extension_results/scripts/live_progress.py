"""Live 1-second terminal progress bar for the FULL TotalSegmentator v2.0.1 run.

Reads REAL progress straight from disk and active task logs (zero fake progress).
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "totalseg_v201_full"
PROC = ROOT / "data" / "processed" / "ari_totalseg_full"
EXT = ROOT / "same_extension_results"
CACHE = EXT / "cache_full"
FIGS = EXT / "figures"
LOG_DIR = Path(r"C:\Users\FDP_Students\.gemini\antigravity\brain\ce08b03f-037c-4ca9-a716-f570709400f0\.system_generated\tasks")


def bar(cur: float, tot: float, width: int = 30) -> str:
    tot = max(tot, 1.0)
    frac = max(0.0, min(1.0, cur / tot))
    fill = int(round(frac * width))
    return "[" + ("#" * fill) + ("-" * (width - fill)) + f"] {frac*100:5.1f}%"


def count_files(d: Path, pat: str) -> int:
    return len(list(d.glob(pat))) if d.is_dir() else 0


def count_dirs(d: Path) -> int:
    return sum(1 for p in d.iterdir() if p.is_dir()) if d.is_dir() else 0


def latest_log_match(task_file: str, pattern: str) -> tuple[int, int] | None:
    p = LOG_DIR / task_file
    if not p.exists():
        return None
    try:
        txt = p.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return None
    ms = re.findall(pattern, txt)
    if not ms:
        return None
    a, b = ms[-1]
    return int(a), int(b)


def find_task_logs() -> dict[str, Path]:
    found: dict[str, Path] = {}
    if not LOG_DIR.is_dir():
        return found
    for p in sorted(LOG_DIR.glob("task-*.log"), key=lambda x: x.stat().st_mtime):
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        if "Loading subjects: train=333" in txt:
            found["step2"] = p
        if "Running parallel visibility audit across 139" in txt:
            found["step3"] = p
        if "Building full-v2.0.1 Right-Kidney SSM" in txt or "Evaluating 5 methods on 139" in txt:
            found["step5"] = p
        if "Running fixed NBV comparison across 139" in txt:
            found["step6"] = p
    return found


def parse_step(p: Path | None, rx: str) -> tuple[int, int, str]:
    if p is None or not p.exists():
        return 0, 1, "pending"
    try:
        txt = p.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return 0, 1, "reading..."
    if rx == "count_organs":
        cnt = len(re.findall(r"organ\s+\w+\s+\(tr=", txt))
        return cnt, 11, f"{cnt}/11 organs"
    ms = re.findall(rx, txt)
    if ms:
        a, b = int(ms[-1][0]), int(ms[-1][1])
        return a, b, f"{a}/{b}"
    return 0, 1, "working..."


def main() -> None:
    while True:
        splits_p = EXT / "splits.json"
        n_elig = 555
        splits_mtime = 0.0
        if splits_p.exists():
            splits_mtime = splits_p.stat().st_mtime
            try:
                n_elig = int(json.loads(splits_p.read_text())["eligible_count"])
            except Exception:
                pass

        n_masks = count_files(RAW / "Masks", "*.nii.gz")
        n_imgs = count_files(RAW / "Images", "*.nii.gz")
        n_proc = count_dirs(PROC)
        n_occ = count_files(CACHE / "occluders", "occ_*.npz")
        n_rk = count_files(CACHE / "rk_meshes", "rk_*_s1.npz")
        logs = find_task_logs()

        # Step 2
        if (CACHE / "step2_stats.json").exists():
            s2_c, s2_t, s2_lbl = 11, 11, "DONE (11/11 organs)"
        else:
            s2_c, s2_t, s2_lbl = parse_step(logs.get("step2"), "count_organs")
            if s2_lbl == "0/11 organs" and "step2" in logs:
                s2_lbl = "loading 555 CTs..."

        # Step 3
        if (CACHE / "step3_visibility_per_subject.csv").exists():
            s3_c, s3_t, s3_lbl = 139, 139, "DONE (139/139)"
        else:
            s3_c, s3_t, s3_lbl = parse_step(logs.get("step3"), r"audited\s+(\d+)/(\d+)")

        # Step 5a (SSM) & 5b (Eval)
        if (CACHE / "ssm_qa.json").exists():
            s5a_c, s5a_t, s5a_lbl = 333, 333, "DONE (333 train)"
        else:
            s5a_c, s5a_t, s5a_lbl = parse_step(logs.get("step5"), r"registered train\s+(\d+)/(\d+)")

        if (CACHE / "step5_meta.json").exists():
            s5b_c, s5b_t, s5b_lbl = 139, 139, "DONE (139/139)"
        else:
            s5b_c, s5b_t, s5b_lbl = parse_step(logs.get("step5"), r"evaluated\s+(\d+)/(\d+)")

        # Step 6 (NBV)
        if (CACHE / "step6_nbv_summary.json").exists():
            s6_c, s6_t, s6_lbl = 139, 139, "DONE (139/139)"
        else:
            s6_c, s6_t, s6_lbl = parse_step(logs.get("step6"), r"NBV\s+(\d+)/(\d+)")

        # Step 7 (only count PDFs UPDATED AFTER new full splits.json!)
        new_figs = sum(1 for p in FIGS.glob("*.pdf") if p.stat().st_mtime > splits_mtime) if FIGS.is_dir() else 0

        os.system("cls" if os.name == "nt" else "clear")
        print("=" * 78)
        print("  SAMe FULL TotalSegmentator v2.0.1 -- LIVE PROGRESS (1s refresh)")
        print("  Press Ctrl+C to close monitor (pipeline keeps running safely)")
        print("=" * 78)
        print(f"  1a. Masks.zip + Extract    {bar(n_masks, 1228)}  ({n_masks}/1228)")
        print(f"  1b. Images.zip + CTs       {bar(n_imgs, n_elig)}  ({n_imgs}/{n_elig})")
        print(f"  1c. Prepare Organ Meshes   {bar(n_proc, n_elig)}  ({n_proc}/{n_elig})")
        print(f"  1d. High-Res Right Kidney  {bar(n_rk, n_elig)}  ({n_rk}/{n_elig})")
        print(f"  1e. Val/Test Occluders     {bar(n_occ, int(round(n_elig*0.40)))}  ({n_occ}/222)")
        print("-" * 78)
        print(f"  2.  Anatomy Baselines      {bar(s2_c, s2_t)}  ({s2_lbl})")
        print(f"  3.  Visibility Audit       {bar(s3_c, s3_t)}  ({s3_lbl})")
        print(f"  5a. Right-Kidney SSM       {bar(s5a_c, s5a_t)}  ({s5a_lbl})")
        print(f"  5b. Shape-Prior Recon      {bar(s5b_c, s5b_t)}  ({s5b_lbl})")
        print(f"  6.  Fixed NBV + Check      {bar(s6_c, s6_t)}  ({s6_lbl})")
        print(f"  7.  Updated Figures (PDF)  {bar(new_figs, 6)}  ({new_figs}/6 new)")
        print("=" * 78)
        print(f"  Updated: {time.strftime('%H:%M:%S')}")
        time.sleep(1.0)


if __name__ == "__main__":
    main()

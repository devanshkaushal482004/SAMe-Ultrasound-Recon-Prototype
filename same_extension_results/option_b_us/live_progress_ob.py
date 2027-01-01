"""Live 1-second PowerShell progress monitor for Option B (2D B-Mode Ultrasound -> 2D Seg -> 3D Recon).

Reads REAL progress straight from disk and active task log (zero fake progress).
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

OB_DIR = Path(__file__).resolve().parent
TAB_OB = OB_DIR / "tables"
MOD_OB = OB_DIR / "models"
FIG_OB = OB_DIR / "figures"
LOG_DIR = Path(r"C:\Users\FDP_Students\.gemini\antigravity\brain\ce08b03f-037c-4ca9-a716-f570709400f0\.system_generated\tasks")
ORGANS = ["right_kidney", "left_kidney", "bladder", "thyroid"]


def bar(cur: float, tot: float, width: int = 26) -> str:
    tot = max(tot, 1.0)
    frac = max(0.0, min(1.0, cur / tot))
    fill = int(round(frac * width))
    return "[" + ("#" * fill) + ("-" * (width - fill)) + f"] {frac*100:5.1f}%"


def fmt_t(sec: float) -> str:
    sec = max(0, int(round(sec)))
    m, s = divmod(sec, 60)
    return f"{m}m{s:02d}s"


def find_log_txt() -> str:
    if not LOG_DIR.is_dir():
        return ""
    for p in sorted(LOG_DIR.glob("task-*.log"), key=lambda x: x.stat().st_mtime, reverse=True):
        try:
            t = p.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        if "=== Option B [" in t:
            return t
    return ""


def main() -> None:
    while True:
        txt = find_log_txt()
        n_mod = len(list(MOD_OB.glob("*_seg.pkl"))) if MOD_OB.is_dir() else 0
        n_eval = len(list(TAB_OB.glob("*_raw.csv"))) if TAB_OB.is_dir() else 0
        n_fig = len(list(FIG_OB.glob("ob_fig*.pdf"))) if FIG_OB.is_dir() else 0
        done_all = (OB_DIR / "option_b_meta.json").exists() and n_fig >= 3

        # Parse active step lines
        m_gen = re.findall(r"ob_gen\s+(\w+)\s+(\d+)/(\d+)\s+elapsed=(\d+)s\s+eta=(\d+)s", txt)
        m_tr = re.findall(r"ob_train\s+(\w+)\s+DONE\s+val_dice_2d=([0-9.]+)\s+thr=([0-9.]+)\s+time=([0-9.]+)s", txt)
        m_ev = re.findall(r"ob_eval\s+(\w+)\s+(\d+)/(\d+)\s+elapsed=(\d+)s\s+eta=(\d+)s", txt)
        m_res = re.findall(r"RESULT\s+(\w+):\s+(.+)", txt)

        os.system("cls" if os.name == "nt" else "clear")
        print("=" * 84)
        print("  OPTION B: REAL 2D B-MODE ULTRASOUND -> 2D SEG -> 3D RECON (LIVE 1s STATS)")
        print("  Press Ctrl+C to close monitor (pipeline keeps running safely)")
        print("=" * 84)

        for idx, org in enumerate(ORGANS):
            has_mod = (MOD_OB / f"{org}_seg.pkl").exists()
            has_raw = (TAB_OB / f"{org}_raw.csv").exists()
            if has_raw:
                st = "DONE (100%)"
                frac = 1.0
            elif has_mod:
                hits = [x for x in m_ev if x[0] == org]
                if hits:
                    _, d, t, el, eta = hits[-1]
                    frac = 0.50 + 0.50 * (int(d) / max(int(t), 1))
                    st = f"Eval {d}/{t} | {fmt_t(float(el))} (ETA {fmt_t(float(eta))})"
                else:
                    frac = 0.50
                    st = "Eval starting..."
            else:
                hits = [x for x in m_gen if x[0] == org]
                if hits:
                    _, d, t, el, eta = hits[-1]
                    frac = 0.40 * (int(d) / max(int(t), 1))
                    st = f"B-Mode Gen {d}/{t} | {fmt_t(float(el))} (ETA {fmt_t(float(eta))})"
                else:
                    frac = 0.0
                    st = "Waiting"
            print(f"  {idx+1}. {org:13s}  {bar(frac, 1.0)}  {st}")

        print("-" * 84)
        print(f"  Models Trained : {bar(n_mod, 4)}  ({n_mod}/4 2D B-mode segmenters)")
        print(f"  Organs Tested  : {bar(n_eval, 4)}  ({n_eval}/4 end-to-end 3D)")
        print(f"  Figures (PDF)  : {bar(n_fig, 3)}  ({n_fig}/3 figures)")

        if m_res:
            print("-" * 84)
            print("  LIVE COMPLETED RESULTS:")
            for o, line in m_res[-4:]:
                print(f"    {o:13s} -> {line}")

        if done_all:
            print("-" * 84)
            print("  STATUS: ALL DONE! Open option_b_us/figures/ob_fig1_bmode_gallery.png")

        print("=" * 84)
        print(f"  Updated: {time.strftime('%Y-%m-%d %H:%M:%S')}")
        time.sleep(1.0)


if __name__ == "__main__":
    main()

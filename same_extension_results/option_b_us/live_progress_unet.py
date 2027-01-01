"""Live 1-second PowerShell progress monitor for Option B Colab U-Net ONNX evaluation."""

from __future__ import annotations

import os
import re
import time
from pathlib import Path

OB_DIR = Path(__file__).resolve().parent
TAB_OUT = OB_DIR / "tables_unet"
FIG_OUT = OB_DIR / "figures_unet"
LOG_DIR = Path(r"C:\Users\FDP_Students\.gemini\antigravity\brain\ce08b03f-037c-4ca9-a716-f570709400f0\.system_generated\tasks")
ORGANS = ["right_kidney", "left_kidney", "bladder", "thyroid"]


def bar(cur: float, tot: float, width: int = 26) -> str:
    frac = max(0.0, min(1.0, cur / max(tot, 1.0)))
    fill = int(round(frac * width))
    return "[" + ("#" * fill) + ("-" * (width - fill)) + f"] {frac*100:5.1f}%"


def find_log() -> str:
    if not LOG_DIR.is_dir():
        return ""
    for p in sorted(LOG_DIR.glob("task-*.log"), key=lambda x: x.stat().st_mtime, reverse=True):
        try:
            t = p.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        if "[U-Net ONNX]" in t:
            return t
    return ""


def main() -> None:
    while True:
        txt = find_log()
        m_prog = re.findall(r"^\s*(\w+)\s+(\d+)/(\d+)\s+\((\d+)s\)", txt, re.M)
        m_done = re.findall(r"DONE\s+(\w+):\s+(.+)", txt)
        n_fig = len(list(FIG_OUT.glob("ob_fig*.pdf"))) if FIG_OUT.is_dir() else 0
        all_done = "ALL U-NET ONNX EVAL DONE" in txt

        os.system("cls" if os.name == "nt" else "clear")
        print("=" * 84)
        print("  OPTION B (REAL 2D U-NET ONNX) -- LIVE EVALUATION STATS (1s refresh)")
        print("  Press Ctrl+C to close monitor (evaluation keeps running safely)")
        print("=" * 84)
        for i, org in enumerate(ORGANS, 1):
            hits = [x for x in m_prog if x[0] == org]
            dhit = [x for x in m_done if x[0] == org]
            if dhit or (TAB_OUT / f"{org}_unet_raw.csv").exists():
                print(f"  {i}. {org:13s}  {bar(50, 50)}  DONE")
            elif hits:
                _, d, t, el = hits[-1]
                print(f"  {i}. {org:13s}  {bar(int(d), int(t))}  {d}/{t} ({el}s elapsed)")
            else:
                print(f"  {i}. {org:13s}  {bar(0, 50)}  Waiting")
        print("-" * 84)
        print(f"  Figures (PDF) : {bar(n_fig, 3)}  ({n_fig}/3)")
        if m_done:
            print("-" * 84)
            print("  LIVE COMPLETED RESULTS:")
            for o, line in m_done:
                print(f"    {o:13s} -> {line}")
        if all_done:
            print("-" * 84)
            print("  STATUS: ALL DONE! Open option_b_us/figures_unet/ob_fig1_bmode_gallery.png")
        print("=" * 84)
        print(f"  Updated: {time.strftime('%Y-%m-%d %H:%M:%S')}")
        time.sleep(1.0)


if __name__ == "__main__":
    main()

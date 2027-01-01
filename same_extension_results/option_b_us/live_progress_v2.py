"""1-second live progress monitor for Option B Clean v2 ONNX evaluation."""
from __future__ import annotations

import os
import re
import time
from datetime import datetime
from pathlib import Path

LOG_PATH = Path(r"C:\Users\FDP_Students\.gemini\antigravity\brain\ce08b03f-037c-4ca9-a716-f570709400f0\.system_generated\tasks\task-1746.log")
ORGANS = ["right_kidney", "left_kidney", "bladder", "thyroid"]
TOTAL_PER_ORG = 50


def bar(pct: float, width: int = 28) -> str:
    pct = max(0.0, min(100.0, pct))
    filled = int(round(width * pct / 100.0))
    return "#" * filled + "-" * (width - filled)


def parse_log(text: str) -> tuple[dict[str, int], dict[str, str], bool]:
    counts = {o: 0 for o in ORGANS}
    notes = {o: "pending" for o in ORGANS}
    done_all = "ALL CLEAN V2 EVAL DONE" in text
    for line in text.splitlines():
        m = re.match(r"^\s*(right_kidney|left_kidney|bladder|thyroid)\s+(\d+)/(\d+)\s+\((\d+)s\)", line)
        if m:
            o, cur, tot, sec = m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4))
            counts[o] = cur
            notes[o] = f"{cur}/{tot}  ({sec}s elapsed)"
        m2 = re.match(r"^\s*DONE\s+(right_kidney|left_kidney|bladder|thyroid):\s*(.+)$", line)
        if m2:
            o = m2.group(1)
            counts[o] = TOTAL_PER_ORG
            notes[o] = "DONE | " + m2.group(2).strip()
        m3 = re.match(r"^\[Clean v2\]\s+(right_kidney|left_kidney|bladder|thyroid)\s+\((.+)\)\.\.\.", line)
        if m3 and counts[m3.group(1)] == 0:
            notes[m3.group(1)] = f"running ({m3.group(2)})"
    return counts, notes, done_all


def main() -> None:
    while True:
        txt = LOG_PATH.read_text(encoding="utf-8", errors="ignore") if LOG_PATH.exists() else ""
        counts, notes, done_all = parse_log(txt)
        total_done = sum(counts.values())
        total_all = TOTAL_PER_ORG * len(ORGANS)
        overall_pct = 100.0 * total_done / total_all

        os.system("cls")
        print("=" * 78)
        print(" OPTION B CLEAN v2 (VAL-GATED U-NET + 3D CONSENSUS) — LIVE STATS (1s)")
        print(" Press Ctrl+C to close monitor (evaluation keeps running safely)")
        print("=" * 78)
        for o in ORGANS:
            pct = 100.0 * counts[o] / TOTAL_PER_ORG
            print(f" {o:<13} [{bar(pct)}] {pct:5.1f}%  {notes[o]}")
        print("-" * 78)
        print(f" {'TOTAL':<13} [{bar(overall_pct)}] {overall_pct:5.1f}%  ({total_done}/{total_all} test subjects)")
        print(f" Status: {'FINISHED!' if done_all else 'RUNNING...'}   Updated: {datetime.now().strftime('%H:%M:%S')}")
        print("=" * 78)
        if done_all:
            print("\nEvaluation complete! Press Enter or close this window.")
            break
        time.sleep(1.0)


if __name__ == "__main__":
    main()

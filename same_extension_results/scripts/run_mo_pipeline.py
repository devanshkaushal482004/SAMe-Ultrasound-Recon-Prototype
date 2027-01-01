"""Chain Stages 2 -> 3 -> 4 -> 5 -> 6 sequentially with clean logs and zero wasted time."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

for _ev in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_ev] = "1"

ROOT = Path(__file__).resolve().parents[2]
PY = ROOT / ".venv" / "Scripts" / "python.exe"
SCRIPTS = Path(__file__).resolve().parent
STAGES = [
    ("Stage 4 (Step 5 Eval 0/10/30/50%)", SCRIPTS / "mo_stage4_step5.py"),
    ("Stage 5 (Step 6 NBV 8v / 12v liver)", SCRIPTS / "mo_stage5_step6.py"),
    ("Stage 6 (Multi-Organ Figures)", SCRIPTS / "mo_stage6_figures.py"),
]


def main() -> None:
    t_all = time.time()
    for name, sp in STAGES:
        print(f"\n{'='*72}\nSTARTING {name}\n{'='*72}", flush=True)
        t0 = time.time()
        res = subprocess.run([str(PY), "-u", str(sp)], cwd=str(ROOT))
        if res.returncode != 0:
            print(f"FAILED {name} with exit code {res.returncode}", flush=True)
            sys.exit(res.returncode)
        print(f"FINISHED {name} in {(time.time()-t0)/60:.2f} min", flush=True)
    print(f"\nALL STAGES 2-6 FINISHED in {(time.time()-t_all)/60:.2f} min!", flush=True)


if __name__ == "__main__":
    main()

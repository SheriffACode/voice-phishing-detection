"""Run the project from any working directory."""
from pathlib import Path
import os
import sys

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "implementation"))
from summary import main

if __name__ == "__main__":
    out = ROOT / "outputs"
    out.mkdir(exist_ok=True)
    main(out)
    if not list(out.rglob("*.csv")) or not list(out.rglob("*.png")):
        raise RuntimeError("Expected both a table and a plot")
    print(f"Results saved in {out}")

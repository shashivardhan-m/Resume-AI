"""CLI entry point: run the full evaluation and write reports.

    PYTHONPATH=. python3 scripts/run_evaluation.py
"""
import os
import sys

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.eval.run import run

if __name__ == "__main__":
    out = run()
    print(out["results_df"].to_string(index=False))
    print("\nSkill extraction:", out["skill"])
    print("\nReports written to reports/")
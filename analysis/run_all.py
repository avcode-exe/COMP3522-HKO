"""Run the full analysis pipeline in dependency order.

Usage (from the repository root):

    .venv/Scripts/python.exe analysis/run_all.py            # everything
    .venv/Scripts/python.exe analysis/run_all.py --task1    # Task 1 only
    .venv/Scripts/python.exe analysis/run_all.py --task3    # Task 3 only

Each step reads tables from ``analysis/hf_cache`` (or ``COMP3522_DATA_DIR``) and
writes tables/figures to ``analysis/outputs/``. ``task1_evaluation.py`` must run
after ``task1.py`` because it reads task1's fitted-model summaries.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ANALYSIS_DIR = Path(__file__).resolve().parent

TASK1 = ["task1.py", "task1_evaluation.py"]
TASK3 = ["task3.py", "task3_models.py"]


def run(scripts):
    for script in scripts:
        path = ANALYSIS_DIR / script
        print("\n" + "=" * 80)
        print("running", path.name)
        print("=" * 80, flush=True)
        started = time.perf_counter()
        result = subprocess.run([sys.executable, str(path)], cwd=str(ANALYSIS_DIR))
        elapsed = time.perf_counter() - started
        if result.returncode != 0:
            raise SystemExit("{} failed with exit code {} after {:.1f}s".format(
                path.name, result.returncode, elapsed))
        print("{} finished in {:.1f}s".format(path.name, elapsed), flush=True)


def main():
    parser = argparse.ArgumentParser(description="Run the Task 1 / Task 3 analysis pipeline")
    parser.add_argument("--task1", action="store_true", help="run only Task 1 scripts")
    parser.add_argument("--task3", action="store_true", help="run only Task 3 scripts")
    args = parser.parse_args()

    if args.task1:
        scripts = TASK1
    elif args.task3:
        scripts = TASK3
    else:
        scripts = TASK1 + TASK3

    run(scripts)
    print("\nAnalysis pipeline complete. Outputs in", ANALYSIS_DIR / "outputs")


if __name__ == "__main__":
    main()

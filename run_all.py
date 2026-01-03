"""
run_all.py

Driver script to run the full pipeline in sequence:
 - descriptive_analysis.py -> outputs to analysis_output
 - eda_preprocessing.py -> outputs to eda_output
 - geospatial_analysis.py -> outputs to geo_output (optional deps)
 - modeling_example.py -> outputs to model_output (requires scikit-learn)

It will check for required packages and report any that are missing.
"""
from __future__ import annotations

import importlib
import subprocess
import sys

SCRIPTS = [
    ("descriptive_analysis.py", ["pandas"]),
    ("eda_preprocessing.py", ["pandas"]),
    ("geospatial_analysis.py", ["pandas", "folium", "matplotlib"]),
    ("modeling_example.py", ["pandas", "sklearn"]),
]


def check_packages(pkgs: list[str]) -> list[str]:
    missing = []
    for p in pkgs:
        try:
            importlib.import_module(p)
        except Exception:
            missing.append(p)
    return missing


def run_script(script: str, args: list[str] | None = None) -> int:
    cmd = [sys.executable, script]
    if args:
        cmd.extend(args)
    print(f"Running: {' '.join(cmd)}")
    return subprocess.call(cmd)


def main() -> None:
    overall_missing = set()
    for script, pkgs in SCRIPTS:
        miss = check_packages(pkgs)
        if miss:
            print(f"Skipping {script} - missing packages: {', '.join(miss)}")
            overall_missing.update(miss)
            continue
        code = run_script(script)
        if code != 0:
            print(f"Script {script} exited with code {code}")

    if overall_missing:
        print("\nSome scripts were skipped due to missing packages. Install them with:")
        print("python -m pip install " + " ".join(sorted(overall_missing)))


if __name__ == '__main__':
    main()

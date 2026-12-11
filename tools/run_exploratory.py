#!/usr/bin/env python3
"""Run the published post-lockbox controls from the public checkout."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from reproduce import audit, build_workspace  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=REPO / "outputs/exploratory")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        parser.error(f"Output already exists: {output}. Choose a new directory.")
    audit()
    with tempfile.TemporaryDirectory(prefix="pcnd_exploratory_") as tmp:
        root = Path(tmp)
        primary_dir = build_workspace(root, use_frozen_patient_summary=True)
        primary = REPO / "expected_outputs/PRIMARY_PATIENT_DELTAS.csv"
        shutil.copy2(primary, primary_dir / primary.name)
        env = dict(os.environ, PCND_SOURCE_ROOT=str(root))
        subprocess.run(
            [sys.executable, str(REPO / "exploratory/run_correspondence_robustness.py")],
            cwd=root, env=env, check=True,
        )
        generated = root / "results/external_lockbox/ds004080_exploratory_robustness_v1"
        expected = set(pd.read_csv(primary)["subject"])
        for name in ("COLLISION_PATIENT_LEVEL.csv", "MATCHED_NEGATIVE_PATIENT_LEVEL.csv",
                     "SPATIAL_STRESS_PATIENT_LEVEL.csv"):
            actual = set(pd.read_csv(generated / name)["subject"])
            if actual != expected:
                raise RuntimeError(f"Patient coverage differs in {name}")
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(generated, output)
    print(f"Exploratory results: {output}")


if __name__ == "__main__":
    main()

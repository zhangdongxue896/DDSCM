#!/usr/bin/env python3
"""Minimal command-line example for the original DDSCM sampler.

Input CSV (no header):  id, feature_1, ..., feature_d, reference_label
The sampler receives every column except the last one, as in the original
Drilling-sampling/well-*.py experiment scripts.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from Drilling import well_sampling  # noqa: E402  (original DDSCM implementation)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the original DDSCM well sampler on a CSV file."
    )
    parser.add_argument(
        "--data",
        required=True,
        type=Path,
        help="CSV without header: id, feature columns..., reference_label",
    )
    parser.add_argument(
        "--max-samples",
        required=True,
        type=int,
        help="Target size of the sampled set (p * N).",
    )
    parser.add_argument("--interval", type=int, default=100, help="Initial well interval.")
    parser.add_argument("--wells", type=int, default=10, help="Initial number of wells.")
    parser.add_argument(
        "--k1",
        type=float,
        default=0.1,
        help="Initial well size factor: int(k1 * sqrt(N)).",
    )
    parser.add_argument("--dmax", type=int, default=10, help="Stopping parameter passed to well_sampling.")
    parser.add_argument("--seed", type=int, default=0, help="Seed for NumPy's legacy global RNG.")
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path("runs/ddscm"),
        help="Directory for the sampled outputs and intermediate Drill files.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_path = args.data.resolve()
    data = pd.read_csv(data_path, header=None)
    if data.shape[1] < 3:
        raise SystemExit("Expected at least three columns: id, one feature, and a label.")

    n = len(data)
    initial_well_size = max(1, int(args.k1 * np.sqrt(n)))
    # First column is the row ID; the last column is the reference label.
    # The sampler uses the ID column plus all feature columns.
    input_data = data.iloc[:, :-1].values

    work_dir = args.work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    (work_dir / "Drill").mkdir(exist_ok=True)

    print(f"[DDSCM] n={n} dimensions={data.shape[1] - 2} "
          f"initial_well_size={initial_well_size} target={args.max_samples}", flush=True)

    previous_dir = Path.cwd()
    os.chdir(work_dir)
    try:
        np.random.seed(args.seed)
        sampled_data, well_samples = well_sampling(
            input_data,
            args.interval,
            initial_well_size,
            args.wells,
            args.dmax,
            args.max_samples,
        )
    finally:
        os.chdir(previous_dir)

    well_out = work_dir / "well_samples.csv"
    sampled_out = work_dir / "sampled_data.csv"
    pd.DataFrame(well_samples).to_csv(well_out, header=False, index=False)
    pd.DataFrame(sampled_data).to_csv(sampled_out, header=False, index=False)
    print(f"[DDSCM] well_samples: {len(well_samples)} rows -> {well_out}")
    print(f"[DDSCM] sampled_data: {len(sampled_data)} rows -> {sampled_out}")


if __name__ == "__main__":
    main()

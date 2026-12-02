"""Validate flat Task 1 HDF5 outputs produced by a submission container."""
from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-case-id", default=None)
    parser.add_argument("--expected-dim", type=int, default=2048)
    return parser.parse_args()


def validate_feature_file(path: Path, expected_dim: int) -> tuple[float, int]:
    with h5py.File(path, "r") as handle:
        if set(handle.keys()) != {"y_hat"}:
            raise ValueError(f"{path}: expected only dataset 'y_hat', found {list(handle.keys())}")
        feature = np.asarray(handle["y_hat"])

    if feature.shape != (expected_dim,):
        raise ValueError(f"{path}: expected shape {(expected_dim,)}, got {feature.shape}")
    if feature.dtype != np.float32:
        raise ValueError(f"{path}: expected float32, got {feature.dtype}")
    if not np.isfinite(feature).all():
        raise ValueError(f"{path}: feature contains NaN or infinity")

    nonzero = int(np.count_nonzero(feature))
    norm = float(np.linalg.norm(feature))
    if nonzero == 0 or not np.isfinite(norm) or norm <= 0:
        raise ValueError(f"{path}: feature is empty or degenerate")
    return norm, nonzero


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    if not output_dir.is_dir():
        raise FileNotFoundError(f"Output directory does not exist: {output_dir}")

    nested_h5 = sorted(path for path in output_dir.rglob("*.h5") if path.parent != output_dir)
    if nested_h5:
        raise ValueError(
            "Task 1 Docker outputs must be flat under /workspace/outputs; "
            f"found nested file {nested_h5[0]}"
        )

    feature_files = sorted(output_dir.glob("*.h5"))
    if not feature_files:
        raise FileNotFoundError(f"No .h5 feature files found in {output_dir}")
    if args.expected_case_id is not None:
        expected = output_dir / f"{args.expected_case_id}.h5"
        if not expected.is_file():
            raise FileNotFoundError(f"Expected output is missing: {expected}")

    for path in feature_files:
        norm, nonzero = validate_feature_file(path, args.expected_dim)
        print(f"{path.name}: shape=({args.expected_dim},) dtype=float32 norm={norm:.6f} nonzero={nonzero}")
    print(f"Validated {len(feature_files)} flat Task 1 feature file(s).")


if __name__ == "__main__":
    main()

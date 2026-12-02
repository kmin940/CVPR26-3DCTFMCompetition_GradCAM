"""Run official Task 1 linear-probe training and validation inference."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OFFICIAL_ROOT = ROOT / "external" / "CVPR26-3DCTFMCompetition"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official-root", type=Path, default=DEFAULT_OFFICIAL_ROOT)
    parser.add_argument("--embeds-root", type=Path, default=Path("outputs/cvpr26_task1_flexict3d"))
    parser.add_argument("--labels-root", type=Path, default=Path("data/cvpr26_task1_eval/labels"))
    parser.add_argument("--targets", nargs="+", default=None, help="Optional target subset.")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument(
        "--top-k-checkpoints",
        type=int,
        default=1000,
        help="Use a high value on Windows to avoid checkpoint-pruning delete races.",
    )
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-inference", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    official_root = args.official_root.resolve()
    embeds_root = args.embeds_root.resolve()
    labels_root = args.labels_root.resolve()

    targets = sorted(path.stem for path in labels_root.glob("*.csv"))
    if args.targets:
        requested = set(args.targets)
        missing = sorted(requested - set(targets))
        if missing:
            raise FileNotFoundError(f"Requested targets are not present under {labels_root}: {missing}")
        targets = [target for target in targets if target in requested]

    env = os.environ.copy()
    env.setdefault("MPLBACKEND", "Agg")
    env.setdefault("WANDB_DISABLED", "true")
    env.setdefault("WANDB_MODE", "disabled")
    env.setdefault("MPLCONFIGDIR", str((ROOT / "outputs" / "mplconfig_lp").resolve()))
    env.setdefault("TEMP", str((ROOT / "outputs" / "tmp").resolve()))
    env.setdefault("TMP", env["TEMP"])
    Path(env["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    Path(env["TEMP"]).mkdir(parents=True, exist_ok=True)

    for target in targets:
        embeddings_dir = embeds_root / target / "embeddings"
        if not embeddings_dir.exists() or not any(embeddings_dir.glob("*.h5")):
            print(f"[{target}] no embeddings found, skipping")
            continue

        results_dir = embeds_root / target / "results_noprune"
        metrics_path = results_dir / "val_metrics.csv"
        if metrics_path.exists():
            print(f"[{target}] val metrics already exist, skipping")
            continue

        if not args.skip_train:
            run_lp = [
                sys.executable,
                "run_LP.py",
                "--embeds_root",
                str(embeds_root),
                "--labels_root",
                str(labels_root),
                "--target",
                target,
                "--out_dir",
                str(results_dir),
                "--batch_size",
                str(args.batch_size),
                "--num_workers",
                str(args.num_workers),
                "--epochs",
                str(args.epochs),
                "--patience",
                str(args.patience),
                "--top_k_checkpoints",
                str(args.top_k_checkpoints),
            ]
            print(" ".join(run_lp))
            if not args.dry_run:
                subprocess.run(run_lp, cwd=official_root, env=env, check=True)

        if not args.skip_inference:
            infer = [
                sys.executable,
                "cvpr26_inference_LP.py",
                "--embeds_root",
                str(embeds_root),
                "--labels_root",
                str(labels_root),
                "--target",
                target,
                "--split",
                "val",
                "--ckpt_dir",
                str(results_dir),
                "--batch_size",
                str(args.batch_size),
                "--num_workers",
                str(args.num_workers),
            ]
            print(" ".join(infer))
            if not args.dry_run:
                subprocess.run(infer, cwd=official_root, env=env, check=True)


if __name__ == "__main__":
    main()


"""Run FlexiCT Task 1 embedding extraction over a formatted eval layout."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
EXTRACTOR_3D = ROOT / "downstream" / "cvpr26_3dctfm" / "extract_features_lp.py"
EXTRACTOR_2D = ROOT / "downstream" / "cvpr26_3dctfm" / "extract_features_lp_2d.py"

DEFAULT_OUTPUTS = {
    "flexict3d": Path("outputs/cvpr26_task1_flexict3d"),
    "flexict-vlm": Path("outputs/cvpr26_task1_flexictvlm"),
    "flexict2d": Path("outputs/cvpr26_task1_flexict2d"),
}
DEFAULT_CHECKPOINTS = {
    "flexict3d": Path("3D_final_model.pth"),
    "flexict-vlm": Path("3D_VLM_final_model.pth"),
    "flexict2d": Path("2D_final_model.pth"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-root", type=Path, default=Path("data/cvpr26_task1_eval"))
    parser.add_argument("--embeds-root", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--model", choices=["flexict3d", "flexict-vlm", "flexict2d"], default="flexict3d")
    parser.add_argument("--targets", nargs="+", default=None, help="Optional target subset.")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--target-spacing", default="2,2,2")
    parser.add_argument("--max-shape", default="96,192,192")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--num-slices", type=int, default=0, help="FlexiCT-2D only. 0 uses all slices.")
    parser.add_argument("--roi-crop-min-size", type=int, default=128, help="FlexiCT-2D only.")
    parser.add_argument("--output-dim", default="2048")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    eval_root = args.eval_root.resolve()
    embeds_root = (args.embeds_root or DEFAULT_OUTPUTS[args.model]).resolve()
    checkpoint = (args.checkpoint or DEFAULT_CHECKPOINTS[args.model]).resolve()
    extractor = EXTRACTOR_2D if args.model == "flexict2d" else EXTRACTOR_3D

    if not extractor.exists():
        raise FileNotFoundError(f"Extractor not found: {extractor}")
    if not checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

    labels_dir = eval_root / "labels"
    targets = sorted(path.stem for path in labels_dir.glob("*.csv"))
    if args.targets:
        requested = set(args.targets)
        missing = sorted(requested - set(targets))
        if missing:
            raise FileNotFoundError(f"Requested targets are not present under {labels_dir}: {missing}")
        targets = [target for target in targets if target in requested]

    for target in targets:
        label_path = labels_dir / f"{target}.csv"
        image_dir = eval_root / "images" / target
        mask_dir = eval_root / "fg_masks" / target
        output_dir = embeds_root / target
        expected = expected_case_ids(label_path)
        complete = count_existing_embeddings(output_dir / "embeddings", expected)
        print(f"[{target}] {complete}/{len(expected)} embeddings present")
        if complete == len(expected):
            continue

        cmd = [
            sys.executable,
            str(extractor),
            "--input-dir",
            str(image_dir),
            "--output-dir",
            str(output_dir),
            "--checkpoint",
            str(checkpoint),
            "--target-spacing",
            args.target_spacing,
            "--device",
            args.device,
            "--output-dim",
            args.output_dim,
        ]
        if args.model == "flexict2d":
            cmd.extend(
                [
                    "--batch-size",
                    str(args.batch_size or 16),
                    "--image-size",
                    str(args.image_size),
                    "--num-slices",
                    str(args.num_slices),
                    "--roi-crop-min-size",
                    str(args.roi_crop_min_size),
                ]
            )
        else:
            cmd.extend(
                [
                    "--model",
                    args.model,
                    "--max-shape",
                    args.max_shape,
                    "--batch-size",
                    str(args.batch_size or 1),
                ]
            )
        if mask_dir.exists():
            cmd.extend(["--masks-dir", str(mask_dir)])
        cmd.append("--no-amp" if args.no_amp else "--amp")

        print(" ".join(cmd))
        if not args.dry_run:
            subprocess.run(cmd, cwd=ROOT, check=True)


def expected_case_ids(label_path: Path) -> list[str]:
    df = pd.read_csv(label_path)
    case_ids = []
    for case_id in df["case_id"].astype(str):
        if case_id.endswith(".nii.gz"):
            case_ids.append(case_id[:-7])
        elif case_id.endswith(".nii"):
            case_ids.append(case_id[:-4])
        elif case_id.endswith(".h5"):
            case_ids.append(case_id[:-3])
        else:
            case_ids.append(case_id)
    return sorted(set(case_ids))


def count_existing_embeddings(embeddings_dir: Path, expected: list[str]) -> int:
    if not embeddings_dir.exists():
        return 0
    return sum((embeddings_dir / f"{case_id}.h5").exists() for case_id in expected)


if __name__ == "__main__":
    main()

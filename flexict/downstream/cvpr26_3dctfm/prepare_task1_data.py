"""Download and format CVPR26 3DCTFM Task 1 downstream data.

The Hugging Face dataset stores AMOS, COVID-CT, and LUNA25 under different
source roots. This script creates one evaluation-oriented layout:

    eval_root/
      images/<target>/*.nii.gz
      fg_masks/<target>/*.nii.gz
      labels/<target>.csv

Files are hardlinked by default so repeated AMOS images across targets do not
consume duplicate disk space.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from huggingface_hub import snapshot_download


REPO_ID = "kmin06/CVPR26-3DCTFMCompetition"
DEFAULT_DATA_ROOT = Path("data/CVPR26-3DCTFMCompetition")
DEFAULT_EVAL_ROOT = Path("data/cvpr26_task1_eval")

AMOS_ROOT = "AMOS-clf-tr-val"
COVID_ROOT = "COVID-CT"
LUNA_ROOT = "LUNA25"

COVID_TARGET = "covid"
LUNA_TARGET = "lung_nodule_malignancy"

ROI_TARGETS = {
    "adrenal_hyperplasia",
    "cholecystitis",
    "fatty_liver",
    "gallstone",
    "hydronephrosis",
    "kidney_stone",
    "liver_calcifications",
    "liver_cyst",
    "liver_lesion",
    "renal_cyst",
    "splenomegaly",
}


@dataclass(frozen=True)
class TargetSpec:
    target: str
    source_root: str
    label_relpath: str
    image_dir_relpath: str
    mask_dir_relpath: str | None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", default=REPO_ID)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--eval-root", type=Path, default=DEFAULT_EVAL_ROOT)
    parser.add_argument(
        "--targets",
        nargs="+",
        default=None,
        help="Optional target subset. Defaults to every downloaded label CSV.",
    )
    parser.add_argument(
        "--labels-only",
        action="store_true",
        help="Download labels/README and prepare label metadata only.",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Only format files already present under --data-root.",
    )
    parser.add_argument("--max-workers", type=int, default=8)
    parser.add_argument(
        "--download-mode",
        choices=["grouped", "exact"],
        default="grouped",
        help=(
            "grouped downloads source image dirs and selected ROI mask dirs; exact "
            "downloads only case IDs referenced by labels but can be slow to filter."
        ),
    )
    parser.add_argument(
        "--copy-mode",
        choices=["hardlink", "copy"],
        default="hardlink",
        help="How to place files into eval-root target folders.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_root = args.data_root.expanduser()
    eval_root = args.eval_root.expanduser()

    if not args.skip_download:
        download_labels(args.repo_id, data_root, args.max_workers)

    specs = discover_targets(data_root, requested_targets=args.targets)
    if not specs:
        raise RuntimeError(f"No target label CSVs found under {data_root}")

    if not args.labels_only and not args.skip_download:
        if args.download_mode == "exact":
            patterns = build_case_file_patterns(data_root, specs)
        else:
            patterns = build_grouped_file_patterns(specs)
        print(f"Downloading {len(patterns)} {args.download_mode} patterns from {args.repo_id}")
        snapshot_download(
            repo_id=args.repo_id,
            repo_type="dataset",
            local_dir=str(data_root),
            allow_patterns=sorted(patterns),
            max_workers=args.max_workers,
        )

    summary = format_eval_layout(
        data_root=data_root,
        eval_root=eval_root,
        specs=specs,
        labels_only=args.labels_only,
        copy_mode=args.copy_mode,
    )
    write_summary(eval_root, summary)
    print(json.dumps(summary, indent=2, sort_keys=True))


def download_labels(repo_id: str, data_root: Path, max_workers: int) -> None:
    print(f"Downloading label CSVs into {data_root}")
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=str(data_root),
        allow_patterns=[
            "README.md",
            "AMOS-clf-tr-val/labels/*.csv",
            "COVID-CT/labels/*.csv",
            "LUNA25/labels/*.csv",
        ],
        max_workers=max_workers,
    )


def discover_targets(data_root: Path, requested_targets: list[str] | None) -> list[TargetSpec]:
    specs: list[TargetSpec] = []
    requested = set(requested_targets or [])

    label_roots = [
        (AMOS_ROOT, data_root / AMOS_ROOT / "labels"),
        (COVID_ROOT, data_root / COVID_ROOT / "labels"),
        (LUNA_ROOT, data_root / LUNA_ROOT / "labels"),
    ]
    for source_root, label_dir in label_roots:
        if not label_dir.exists():
            continue
        for csv_path in sorted(label_dir.glob("*.csv")):
            target = csv_path.stem
            if requested and target not in requested:
                continue
            specs.append(
                TargetSpec(
                    target=target,
                    source_root=source_root,
                    label_relpath=rel(csv_path, data_root),
                    image_dir_relpath=f"{source_root}/images",
                    mask_dir_relpath=(
                        f"{source_root}/fg_masks/{target}"
                        if source_root == AMOS_ROOT and target in ROI_TARGETS
                        else None
                    ),
                )
            )

    found = {spec.target for spec in specs}
    missing = sorted(requested - found)
    if missing:
        raise FileNotFoundError(f"Requested targets have no label CSV under {data_root}: {missing}")
    return specs


def build_case_file_patterns(data_root: Path, specs: list[TargetSpec]) -> set[str]:
    patterns = {"README.md"}
    for spec in specs:
        label_path = data_root / spec.label_relpath
        df = pd.read_csv(label_path)
        patterns.add(spec.label_relpath)
        for case_id in df["case_id"].astype(str):
            patterns.add(f"{spec.image_dir_relpath}/{case_id}")
            if spec.mask_dir_relpath is not None:
                patterns.add(f"{spec.mask_dir_relpath}/{case_id}")
    return patterns


def build_grouped_file_patterns(specs: list[TargetSpec]) -> set[str]:
    patterns = {"README.md"}
    for spec in specs:
        patterns.add(spec.label_relpath)
        patterns.add(f"{spec.image_dir_relpath}/*")
        if spec.mask_dir_relpath is not None:
            patterns.add(f"{spec.mask_dir_relpath}/*")
    return patterns


def format_eval_layout(
    *,
    data_root: Path,
    eval_root: Path,
    specs: list[TargetSpec],
    labels_only: bool,
    copy_mode: str,
) -> dict[str, object]:
    (eval_root / "labels").mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    summary_targets: dict[str, dict[str, object]] = {}
    missing_images = 0
    missing_masks = 0

    for spec in specs:
        label_src = data_root / spec.label_relpath
        label_dst = eval_root / "labels" / f"{spec.target}.csv"
        shutil.copy2(label_src, label_dst)

        df = pd.read_csv(label_src)
        target_img_dir = eval_root / "images" / spec.target
        target_mask_dir = eval_root / "fg_masks" / spec.target if spec.mask_dir_relpath else None
        if not labels_only:
            target_img_dir.mkdir(parents=True, exist_ok=True)
            if target_mask_dir is not None:
                target_mask_dir.mkdir(parents=True, exist_ok=True)

        target_missing_images = 0
        target_missing_masks = 0
        for case_id in df["case_id"].astype(str):
            image_src = data_root / spec.image_dir_relpath / case_id
            image_dst = target_img_dir / case_id
            image_exists = image_src.exists()
            mask_exists = True

            if not labels_only and image_exists:
                place_file(image_src, image_dst, copy_mode=copy_mode)
            elif not image_exists:
                missing_images += 1
                target_missing_images += 1

            if spec.mask_dir_relpath is not None:
                mask_src = data_root / spec.mask_dir_relpath / case_id
                mask_dst = target_mask_dir / case_id if target_mask_dir is not None else None
                mask_exists = mask_src.exists()
                if not labels_only and mask_exists and mask_dst is not None:
                    place_file(mask_src, mask_dst, copy_mode=copy_mode)
                elif not mask_exists:
                    missing_masks += 1
                    target_missing_masks += 1

            rows.append(
                {
                    "target": spec.target,
                    "case_id": case_id,
                    "split": str(df.loc[df["case_id"].astype(str) == case_id, "split"].iloc[0]),
                    "label": int(df.loc[df["case_id"].astype(str) == case_id, spec.target].iloc[0]),
                    "image_path": str(image_dst),
                    "mask_path": str((target_mask_dir / case_id) if target_mask_dir is not None else ""),
                    "source_root": spec.source_root,
                    "has_image": bool(image_exists),
                    "has_mask": bool(mask_exists) if spec.mask_dir_relpath is not None else "",
                }
            )

        summary_targets[spec.target] = {
            "source_root": spec.source_root,
            "num_rows": int(len(df)),
            "num_train": int((df["split"] == "train").sum()),
            "num_val": int((df["split"] == "val").sum()),
            "uses_roi_mask": bool(spec.mask_dir_relpath is not None),
            "missing_images": int(target_missing_images),
            "missing_masks": int(target_missing_masks),
        }

    manifest = pd.DataFrame(rows)
    manifest.to_csv(eval_root / "manifest.csv", index=False)

    return {
        "data_root": str(data_root),
        "eval_root": str(eval_root),
        "num_targets": len(specs),
        "labels_only": bool(labels_only),
        "copy_mode": copy_mode,
        "missing_images": int(missing_images),
        "missing_masks": int(missing_masks),
        "targets": summary_targets,
    }


def place_file(src: Path, dst: Path, *, copy_mode: str) -> None:
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if copy_mode == "copy":
        shutil.copy2(src, dst)
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def write_summary(eval_root: Path, summary: dict[str, object]) -> None:
    eval_root.mkdir(parents=True, exist_ok=True)
    with (eval_root / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, sort_keys=True)


def rel(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


if __name__ == "__main__":
    main()

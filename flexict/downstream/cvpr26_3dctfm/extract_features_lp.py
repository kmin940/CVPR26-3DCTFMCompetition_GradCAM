"""Extract FlexiCT-3D features in the CVPR26 3D-CTFM LP HDF5 format."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from flexi_ct import Flexi_CT_3D  # noqa: E402
from flexi_ct.checkpoints import resolve_flexict_checkpoint  # noqa: E402
from flexi_ct.flexi_ct_2d import _BACKBONE_KWARGS  # noqa: E402
from flexi_ct.models import flexi_ct_backbone_base  # noqa: E402

from downstream.cvpr26_3dctfm.pooling import build_embedding, build_vlm_embedding  # noqa: E402
from downstream.cvpr26_3dctfm.preprocess import (  # noqa: E402
    DEFAULT_MAX_SHAPE,
    DEFAULT_PATCH_SIZE,
    DEFAULT_TARGET_SPACING,
    is_nifti_path,
    iter_nifti_files,
    load_preprocessed_volume,
    nifti_case_id,
    parse_float_triplet,
    parse_optional_int_triplet,
)

try:
    import h5py
except ImportError as exc:  # pragma: no cover - runtime dependency.
    raise RuntimeError("h5py is required to write Codabench feature files.") from exc

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - keep CLI usable in minimal envs.
    tqdm = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, help="Directory or single .nii/.nii.gz file to process.")
    parser.add_argument("--output-dir", required=True, help="Codabench output root. Writes embeddings/*.h5.")
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="FlexiCT checkpoint. Falls back to FLEXICT_CHECKPOINT or the variant-specific env var.",
    )
    parser.add_argument(
        "--model",
        choices=["flexict3d", "flexict-vlm"],
        default="flexict3d",
        help="Feature source: raw FlexiCT-3D CLS+patch concat or FlexiCT-VLM image projection.",
    )
    parser.add_argument("--masks-dir", default=None, help="Optional directory of ROI masks matched by case id.")
    parser.add_argument(
        "--target-spacing",
        default=",".join(str(v) for v in DEFAULT_TARGET_SPACING),
        help="Resampled CT spacing in SimpleITK XYZ order, e.g. '2,2,2'.",
    )
    parser.add_argument(
        "--max-shape",
        default=",".join(str(v) for v in DEFAULT_MAX_SHAPE),
        help="Optional crop cap in array ZYX order before padding, e.g. '96,192,192' or 'none'.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Torch device: auto, cuda, cuda:0, or cpu.",
    )
    parser.add_argument("--batch-size", type=int, default=1, help="Only batch-size 1 is supported for 3D volumes.")
    parser.add_argument("--amp", dest="amp", action="store_true", default=None, help="Enable CUDA autocast.")
    parser.add_argument("--no-amp", dest="amp", action="store_false", help="Disable autocast.")
    parser.add_argument("--patch-size", type=int, default=DEFAULT_PATCH_SIZE, help="FlexiCT patch size.")
    parser.add_argument(
        "--output-dim",
        type=int,
        default=2048,
        help="Final y_hat dimension. Use 0 for the model-native concat dimension.",
    )
    parser.add_argument(
        "--output-layout",
        choices=["embeddings", "flat"],
        default="embeddings",
        help="Write embeddings/<case>.h5 by default, or flat <case>.h5 for organizer Docker wrappers.",
    )
    parser.add_argument(
        "--allow-missing-masks",
        action="store_true",
        help="Use global pooling when --masks-dir has no match. Challenge ROI runs should leave this disabled.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.batch_size != 1:
        raise ValueError("FlexiCT-3D challenge extraction supports --batch-size 1 only.")

    target_spacing = parse_float_triplet(args.target_spacing)
    max_shape = parse_optional_int_triplet(args.max_shape)
    device = resolve_device(args.device)
    use_amp = device.type == "cuda" if args.amp is None else bool(args.amp)
    output_dim = None if args.output_dim <= 0 else int(args.output_dim)

    variant = "vlm" if args.model == "flexict-vlm" else "3d"
    checkpoint_path = resolve_flexict_checkpoint(variant, args.checkpoint)
    cases = exclude_mask_subtree(iter_nifti_files(args.input_dir), args.masks_dir)
    if not cases:
        raise FileNotFoundError(f"No .nii or .nii.gz files found under {args.input_dir}")
    validate_unique_case_ids(cases)

    mask_index = build_mask_index(args.masks_dir)
    embeddings_dir = resolve_embeddings_dir(args.output_dir, args.output_layout)
    embeddings_dir.mkdir(parents=True, exist_ok=True)

    print(f"Input cases: {len(cases)}")
    print(f"Output: {embeddings_dir}")
    print(f"Device: {device}  AMP: {use_amp and device.type == 'cuda'}")
    print(f"Model: {args.model}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Target spacing XYZ: {target_spacing}  Max shape ZYX: {max_shape}")
    print(f"Output dim: {output_dim if output_dim is not None else 'native'}")

    if args.model == "flexict-vlm":
        model = FlexiCTVLMImageEncoder(checkpoint_path=checkpoint_path, device=device)
    else:
        model = Flexi_CT_3D(checkpoint_path=checkpoint_path, device=device)
    model.eval()

    desc = "Extracting FlexiCT-VLM" if args.model == "flexict-vlm" else "Extracting FlexiCT-3D"
    iterator = tqdm(cases, desc=desc) if tqdm is not None else cases
    for ct_path in iterator:
        case_id = nifti_case_id(ct_path)
        mask_path = find_matching_mask(case_id, mask_index)
        if args.masks_dir is not None and mask_path is None and not args.allow_missing_masks:
            raise FileNotFoundError(f"No ROI mask matching case {case_id!r} under {args.masks_dir}")
        feature = extract_case_feature(
            model=model,
            model_name=args.model,
            ct_path=ct_path,
            mask_path=mask_path,
            target_spacing=target_spacing,
            max_shape=max_shape,
            patch_size=args.patch_size,
            device=device,
            use_amp=use_amp,
            output_dim=output_dim,
        )
        write_feature_h5(embeddings_dir / f"{case_id}.h5", feature)


def extract_case_feature(
    *,
    model: torch.nn.Module,
    model_name: str,
    ct_path: str | Path,
    mask_path: str | Path | None,
    target_spacing: tuple[float, float, float],
    max_shape: tuple[int, int, int] | None,
    patch_size: int,
    device: torch.device,
    use_amp: bool,
    output_dim: int | None,
) -> np.ndarray:
    prepared = load_preprocessed_volume(
        ct_path,
        mask_path=mask_path,
        target_spacing=target_spacing,
        max_shape=max_shape,
        patch_size=patch_size,
    )
    volume = torch.from_numpy(prepared.image)[None, None].to(device=device, dtype=torch.float32)

    with torch.no_grad():
        with torch.autocast(device_type=device.type, enabled=bool(use_amp and device.type == "cuda")):
            out = model(volume)
            if model_name == "flexict-vlm":
                embedding = build_vlm_embedding(
                    out["cls_token"],
                    out["patch_tokens"],
                    projection=model.vlm_vision_projection,
                    patch_grid=prepared.patch_grid,
                    mask=prepared.mask,
                    patch_size=patch_size,
                    output_dim=output_dim,
                )
            else:
                embedding = build_embedding(
                    out["cls_token"],
                    out["patch_tokens"],
                    patch_grid=prepared.patch_grid,
                    mask=prepared.mask,
                    patch_size=patch_size,
                    output_dim=output_dim,
                )

    feature = embedding.squeeze(0).detach().float().cpu().numpy().astype(np.float32, copy=False)
    if not np.isfinite(feature).all():
        raise FloatingPointError(f"Non-finite feature values for case {ct_path}")
    return feature


def write_feature_h5(path: str | Path, feature: np.ndarray) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out_path, "w") as handle:
        handle.create_dataset("y_hat", data=np.asarray(feature, dtype=np.float32))


def resolve_embeddings_dir(output_dir: str | Path, output_layout: str) -> Path:
    root = Path(output_dir).expanduser()
    if output_layout == "flat":
        return root
    if output_layout == "embeddings":
        return root / "embeddings"
    raise ValueError(f"Unknown output layout: {output_layout}")


def resolve_device(value: str) -> torch.device:
    requested = value.lower()
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"Requested device {value!r}, but CUDA is not available.")
    return device


class FlexiCTVLMImageEncoder(nn.Module):
    """Image-only FlexiCT-VLM encoder for Task 1 feature extraction."""

    def __init__(self, checkpoint_path: str | Path, device: str | torch.device) -> None:
        super().__init__()
        self.vision_model = flexi_ct_backbone_base(**_BACKBONE_KWARGS)
        embed_dim = int(self.vision_model.embed_dim)
        self.vlm_vision_projection = nn.Linear(2 * embed_dim, 1024, bias=False)
        self._load(checkpoint_path)
        self.to(device)

    def _load(self, checkpoint_path: str | Path) -> None:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state_dict = checkpoint["model"]
        vision_state = {
            key[len("vision_model.") :]: value
            for key, value in state_dict.items()
            if key.startswith("vision_model.")
        }
        missing, unexpected = self.vision_model.load_state_dict(vision_state, strict=True)
        if missing or unexpected:
            raise RuntimeError(f"VLM vision mismatch: missing={missing} unexpected={unexpected}")
        self.vlm_vision_projection.load_state_dict(
            {"weight": state_dict["vlm_vision_projection.weight"]},
            strict=True,
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        out = self.vision_model(x, is_training=True)
        return {
            "cls_token": out["x_norm_clstoken"],
            "patch_tokens": out["x_norm_patchtokens"],
        }


def build_mask_index(masks_dir: str | Path | None) -> dict[str, Path]:
    if masks_dir is None:
        return {}
    root = Path(masks_dir).expanduser()
    if not root.exists():
        raise FileNotFoundError(f"Masks directory does not exist: {root}")
    index: dict[str, Path] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and is_nifti_path(path):
            index.setdefault(nifti_case_id(path), path)
    return index


def exclude_mask_subtree(paths: list[Path], masks_dir: str | Path | None) -> list[Path]:
    if masks_dir is None:
        return paths
    mask_root = Path(masks_dir).expanduser().resolve()
    excluded_roots = {mask_root}
    excluded_roots.update(parent for parent in (mask_root, *mask_root.parents) if parent.name.lower() == "fg_masks")
    filtered: list[Path] = []
    for path in paths:
        resolved = path.expanduser().resolve()
        if any(resolved == root or root in resolved.parents for root in excluded_roots):
            continue
        filtered.append(path)
    return filtered


def validate_unique_case_ids(paths: list[Path]) -> None:
    seen: dict[str, Path] = {}
    duplicates: list[str] = []
    for path in paths:
        case_id = nifti_case_id(path)
        if case_id in seen:
            duplicates.append(f"{case_id}: {seen[case_id]} and {path}")
        else:
            seen[case_id] = path
    if duplicates:
        joined = "\n".join(duplicates)
        raise ValueError(f"Duplicate case ids would overwrite outputs:\n{joined}")


def find_matching_mask(case_id: str, mask_index: dict[str, Path]) -> Path | None:
    if not mask_index:
        return None

    candidates = [case_id]
    if case_id.endswith("_0000"):
        candidates.append(case_id[:-5])
    else:
        candidates.append(f"{case_id}_0000")

    base_candidates = list(candidates)
    for base in base_candidates:
        candidates.extend([f"{base}_mask", f"{base}_seg", f"{base}_label", f"{base}_labels"])

    for candidate in candidates:
        if candidate in mask_index:
            return mask_index[candidate]
    return None


if __name__ == "__main__":
    main()

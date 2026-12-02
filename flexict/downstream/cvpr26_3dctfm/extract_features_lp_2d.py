"""Extract FlexiCT-2D features in the CVPR26 3D-CTFM LP HDF5 format.

This follows the Curia challenge Docker's 2D volume workflow: process axial LPS
slices at 512x512 and average slice features across the volume. Feature
composition follows Curia's ROI strategy: with no ROI mask the per-slice feature
is the CLS token; with a mask, each masked slice is mask-centered cropped and the
per-slice feature is the masked patch-token mean only (CLS is not used).
Intensity handling stays FlexiCT-specific: HU clipping and per-volume z-score
normalization are applied before slice padding/resizing.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from flexi_ct import Flexi_CT_2D  # noqa: E402
from flexi_ct.checkpoints import resolve_flexict_checkpoint  # noqa: E402

from downstream.cvpr26_3dctfm.pooling import resize_embedding_dim  # noqa: E402
from downstream.cvpr26_3dctfm.preprocess import (  # noqa: E402
    DEFAULT_BACKGROUND_HU,
    DEFAULT_CLIP_RANGE,
    DEFAULT_PATCH_SIZE,
    DEFAULT_TARGET_SPACING,
    is_nifti_path,
    iter_nifti_files,
    load_resampled_lps_image,
    nifti_case_id,
    parse_float_triplet,
    resample_mask_to_reference,
    sitk_array_and_metadata,
    zscore_clipped_volume,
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
        help="FlexiCT-2D checkpoint. Falls back to FLEXICT_CHECKPOINT or FLEXICT_2D_CHECKPOINT.",
    )
    parser.add_argument("--masks-dir", default=None, help="Optional directory of ROI masks matched by case id.")
    parser.add_argument(
        "--target-spacing",
        default=",".join(str(v) for v in DEFAULT_TARGET_SPACING),
        help="Resampled CT spacing in SimpleITK XYZ order, e.g. '2,2,2'.",
    )
    parser.add_argument("--device", default="auto", help="Torch device: auto, cuda, cuda:0, or cpu.")
    parser.add_argument("--batch-size", type=int, default=16, help="Number of 2D slices per forward pass.")
    parser.add_argument("--amp", dest="amp", action="store_true", default=None, help="Enable CUDA autocast.")
    parser.add_argument("--no-amp", dest="amp", action="store_false", help="Disable autocast.")
    parser.add_argument("--patch-size", type=int, default=DEFAULT_PATCH_SIZE, help="FlexiCT-2D patch size.")
    parser.add_argument("--image-size", type=int, default=512, help="Square 2D model input resolution.")
    parser.add_argument(
        "--num-slices",
        type=int,
        default=0,
        help="Uniformly subsample to at most this many slices after ROI filtering. 0 uses all slices.",
    )
    parser.add_argument(
        "--roi-crop-min-size",
        type=int,
        default=128,
        help="Minimum square crop side, in resampled voxels, for ROI slices.",
    )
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
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.batch_size <= 0:
        raise ValueError(f"--batch-size must be positive, got {args.batch_size}")
    if args.image_size <= 0:
        raise ValueError(f"--image-size must be positive, got {args.image_size}")
    if args.patch_size <= 0:
        raise ValueError(f"--patch-size must be positive, got {args.patch_size}")
    if args.image_size % args.patch_size != 0:
        raise ValueError(f"--image-size must be divisible by --patch-size, got {args.image_size}/{args.patch_size}")
    if args.num_slices < 0:
        raise ValueError(f"--num-slices must be >= 0, got {args.num_slices}")
    if args.roi_crop_min_size <= 0:
        raise ValueError(f"--roi-crop-min-size must be positive, got {args.roi_crop_min_size}")

    target_spacing = parse_float_triplet(args.target_spacing)
    device = resolve_device(args.device)
    use_amp = device.type == "cuda" if args.amp is None else bool(args.amp)
    output_dim = None if args.output_dim <= 0 else int(args.output_dim)
    checkpoint_path = resolve_flexict_checkpoint("2d", args.checkpoint)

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
    print("Model: flexict2d")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Target spacing XYZ: {target_spacing}")
    print(f"Image size: {args.image_size}  Patch size: {args.patch_size}")
    print(f"Batch size: {args.batch_size}  Num slices: {args.num_slices if args.num_slices else 'all'}")
    print(f"Output dim: {output_dim if output_dim is not None else 'native'}")

    model = Flexi_CT_2D(checkpoint_path=checkpoint_path, device=device)
    model.eval()

    iterator = tqdm(cases, desc="Extracting FlexiCT-2D") if tqdm is not None else cases
    for ct_path in iterator:
        case_id = nifti_case_id(ct_path)
        mask_path = find_matching_mask(case_id, mask_index)
        feature = extract_case_feature(
            model=model,
            ct_path=ct_path,
            mask_path=mask_path,
            target_spacing=target_spacing,
            image_size=args.image_size,
            patch_size=args.patch_size,
            batch_size=args.batch_size,
            num_slices=args.num_slices,
            roi_crop_min_size=args.roi_crop_min_size,
            device=device,
            use_amp=use_amp,
            output_dim=output_dim,
        )
        write_feature_h5(embeddings_dir / f"{case_id}.h5", feature)


def extract_case_feature(
    *,
    model: torch.nn.Module,
    ct_path: str | Path,
    mask_path: str | Path | None,
    target_spacing: tuple[float, float, float],
    image_size: int,
    patch_size: int,
    batch_size: int,
    num_slices: int,
    roi_crop_min_size: int,
    device: torch.device,
    use_amp: bool,
    output_dim: int | None,
) -> np.ndarray:
    volume, mask_volume, pad_value = load_preprocessed_2d_volume(
        ct_path,
        mask_path=mask_path,
        target_spacing=target_spacing,
    )

    roi_enabled = mask_volume is not None and bool(np.any(mask_volume > 0))
    slice_indices = select_slice_indices(volume.shape[0], mask_volume if roi_enabled else None, num_slices)
    if not slice_indices:
        raise ValueError(f"No slices selected for case {ct_path}")

    all_feats: list[torch.Tensor] = []

    with torch.no_grad():
        for start in range(0, len(slice_indices), batch_size):
            batch_indices = slice_indices[start : start + batch_size]
            images: list[np.ndarray] = []
            masks: list[np.ndarray] = []
            for z_index in batch_indices:
                mask_slice = mask_volume[z_index] if roi_enabled and mask_volume is not None else None
                image_2d, mask_2d = prepare_slice_for_model(
                    volume[z_index],
                    mask_slice,
                    pad_value=pad_value,
                    image_size=image_size,
                    roi_crop_min_size=roi_crop_min_size,
                )
                images.append(image_2d)
                if mask_2d is not None:
                    masks.append(mask_2d)

            batch = torch.from_numpy(np.stack(images, axis=0)[:, None]).to(device=device, dtype=torch.float32)
            with torch.autocast(device_type=device.type, enabled=bool(use_amp and device.type == "cuda")):
                out = model(batch)
                if roi_enabled:
                    # Curia ROI strategy: masked patch tokens only (no CLS).
                    mask_batch = torch.from_numpy(np.stack(masks, axis=0)[:, None]).to(
                        device=device,
                        dtype=torch.float32,
                    )
                    slice_feat = masked_patch_average_2d(
                        out["patch_tokens"],
                        mask_batch,
                        image_size=image_size,
                        patch_size=patch_size,
                    )
                else:
                    # Curia non-ROI strategy: CLS token only.
                    slice_feat = out["cls_token"]

            all_feats.append(slice_feat.detach().float().cpu())

    volume_feature = torch.cat(all_feats, dim=0).mean(dim=0, keepdim=True)
    embedding = resize_embedding_dim(volume_feature, output_dim)
    feature = embedding.squeeze(0).numpy().astype(np.float32, copy=False)
    if not np.isfinite(feature).all():
        raise FloatingPointError(f"Non-finite feature values for case {ct_path}")
    return feature


def load_preprocessed_2d_volume(
    ct_path: str | Path,
    *,
    mask_path: str | Path | None,
    target_spacing: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray | None, float]:
    reference_image = load_resampled_lps_image(
        ct_path,
        target_spacing=target_spacing,
        is_mask=False,
        default_value=DEFAULT_BACKGROUND_HU,
    )
    volume_hu, _ = sitk_array_and_metadata(reference_image, is_mask=False)

    mask_array: np.ndarray | None = None
    if mask_path is not None:
        mask_array, _ = resample_mask_to_reference(mask_path, reference_image)
        mask_array = (mask_array > 0).astype(np.uint8, copy=False)
        if mask_array.shape != volume_hu.shape:
            raise ValueError(f"Mask shape {mask_array.shape} does not match CT shape {volume_hu.shape}")

    z_volume, z_stats = zscore_clipped_volume(
        volume_hu,
        clip_range=DEFAULT_CLIP_RANGE,
        background_hu=DEFAULT_BACKGROUND_HU,
    )
    return z_volume.astype(np.float32, copy=False), mask_array, float(z_stats.pad_value)


def prepare_slice_for_model(
    slice_2d: np.ndarray,
    mask_2d: np.ndarray | None,
    *,
    pad_value: float,
    image_size: int,
    roi_crop_min_size: int,
) -> tuple[np.ndarray, np.ndarray | None]:
    if mask_2d is not None:
        cropped_slice, cropped_mask = crop_around_mask(slice_2d, mask_2d, min_size=roi_crop_min_size)
        square_slice = center_pad_to_square(cropped_slice, fill_value=pad_value)
        square_mask = center_pad_to_square(cropped_mask, fill_value=0)
        image = resize_2d(square_slice, image_size, is_mask=False)
        mask = resize_2d(square_mask, image_size, is_mask=True)
        return image.astype(np.float32, copy=False), (mask > 0).astype(np.uint8, copy=False)

    square_slice = center_pad_to_square(slice_2d, fill_value=pad_value)
    image = resize_2d(square_slice, image_size, is_mask=False)
    return image.astype(np.float32, copy=False), None


def crop_around_mask(slice_2d: np.ndarray, mask_2d: np.ndarray, *, min_size: int) -> tuple[np.ndarray, np.ndarray]:
    image = np.asarray(slice_2d)
    mask = np.asarray(mask_2d)
    if image.ndim != 2 or mask.ndim != 2:
        raise ValueError(f"Expected 2D image/mask, got {image.shape} and {mask.shape}")
    if image.shape != mask.shape:
        raise ValueError(f"Image and mask slice shapes differ: {image.shape} vs {mask.shape}")

    coords = np.argwhere(mask > 0)
    if coords.size == 0:
        return image.copy(), mask.copy()

    y_min, x_min = coords.min(axis=0)
    y_max, x_max = coords.max(axis=0)
    bbox_h = int(y_max - y_min + 1)
    bbox_w = int(x_max - x_min + 1)
    center_y = int(round(float(coords[:, 0].mean())))
    center_x = int(round(float(coords[:, 1].mean())))
    crop_size = max(int(min_size), bbox_h, bbox_w, 1)

    height, width = image.shape
    crop_h = min(crop_size, height)
    crop_w = min(crop_size, width)
    y_start = clamp_int(center_y - crop_h // 2, 0, height - crop_h)
    x_start = clamp_int(center_x - crop_w // 2, 0, width - crop_w)
    y_end = y_start + crop_h
    x_end = x_start + crop_w
    return image[y_start:y_end, x_start:x_end].copy(), mask[y_start:y_end, x_start:x_end].copy()


def center_pad_to_square(array: np.ndarray, *, fill_value: float | int) -> np.ndarray:
    arr = np.asarray(array)
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2D array, got shape {arr.shape}")
    height, width = arr.shape
    side = max(int(height), int(width))
    pad_y = side - int(height)
    pad_x = side - int(width)
    before_y = pad_y // 2
    before_x = pad_x // 2
    padded = np.pad(
        arr,
        ((before_y, pad_y - before_y), (before_x, pad_x - before_x)),
        mode="constant",
        constant_values=fill_value,
    )
    return padded.astype(arr.dtype, copy=False)


def resize_2d(array: np.ndarray, output_size: int, *, is_mask: bool) -> np.ndarray:
    arr = np.asarray(array)
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2D array, got shape {arr.shape}")
    if arr.shape == (output_size, output_size):
        return arr.astype(np.uint8 if is_mask else np.float32, copy=False)

    tensor = torch.from_numpy(arr.astype(np.float32, copy=False))[None, None]
    if is_mask:
        resized = F.interpolate(tensor, size=(output_size, output_size), mode="nearest")
        return resized[0, 0].cpu().numpy().astype(np.uint8, copy=False)
    resized = F.interpolate(tensor, size=(output_size, output_size), mode="bilinear", align_corners=False)
    return resized[0, 0].cpu().numpy().astype(np.float32, copy=False)


def masked_patch_average_2d(
    patch_tokens: torch.Tensor,
    masks_2d: torch.Tensor,
    *,
    image_size: int,
    patch_size: int,
) -> torch.Tensor:
    if patch_tokens.ndim != 3:
        raise ValueError(f"Expected patch_tokens [B, N, C], got {tuple(patch_tokens.shape)}")
    if masks_2d.ndim != 4:
        raise ValueError(f"Expected masks [B, 1, H, W], got {tuple(masks_2d.shape)}")
    if patch_tokens.shape[0] != masks_2d.shape[0]:
        raise ValueError("Patch token and mask batch sizes differ")

    batch, token_count, channels = patch_tokens.shape
    grid = image_size // patch_size
    if grid * grid != token_count:
        side = int(math.sqrt(token_count))
        if side * side != token_count:
            raise ValueError(f"Cannot infer 2D patch grid from {token_count} tokens")
        grid = side

    token_map = patch_tokens.reshape(batch, grid, grid, channels)
    masks = (masks_2d > 0).to(dtype=patch_tokens.dtype)
    height, width = masks.shape[-2:]
    if height % grid == 0 and width % grid == 0:
        pooled = F.max_pool2d(masks, kernel_size=(height // grid, width // grid), stride=(height // grid, width // grid))
    else:
        pooled = F.interpolate(masks, size=(grid, grid), mode="nearest")

    weights = (pooled[:, 0] > 0).to(dtype=patch_tokens.dtype)
    weight_sums = weights.sum(dim=(1, 2))
    denom = weight_sums.clamp(min=1).unsqueeze(1)
    masked_mean = (token_map * weights[..., None]).sum(dim=(1, 2)) / denom
    empty = weight_sums <= 0
    if torch.any(empty):
        masked_mean[empty] = patch_tokens.mean(dim=1)[empty]
    return masked_mean


def select_slice_indices(depth: int, mask_volume: np.ndarray | None, num_slices: int) -> list[int]:
    if depth <= 0:
        return []
    if mask_volume is not None:
        flattened = mask_volume.reshape(mask_volume.shape[0], -1)
        indices = [int(z) for z in np.where(flattened.any(axis=1))[0]]
        if not indices:
            indices = list(range(depth))
    else:
        indices = list(range(depth))

    if num_slices > 0 and len(indices) > num_slices:
        positions = np.linspace(0, len(indices) - 1, num=num_slices)
        indices = [indices[int(round(pos))] for pos in positions]
    return indices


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
    filtered: list[Path] = []
    for path in paths:
        resolved = path.expanduser().resolve()
        if resolved == mask_root or mask_root in resolved.parents:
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


def clamp_int(value: int, low: int, high: int) -> int:
    return max(low, min(int(value), high))


if __name__ == "__main__":
    main()

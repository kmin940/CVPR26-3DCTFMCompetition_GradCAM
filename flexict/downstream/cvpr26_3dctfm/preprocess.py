"""Preprocessing for CVPR26 3D-CTFM Codabench feature extraction.

The extractor expects one LPS-oriented, resampled CT volume and an optional
binary ROI mask on the same voxel grid. Arrays are returned in SimpleITK's
``[Z, Y, X]`` order, which maps directly to the model input ``[D, H, W]``.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np


DEFAULT_TARGET_SPACING = (2.0, 2.0, 2.0)  # SimpleITK XYZ order.
DEFAULT_MAX_SHAPE = (96, 192, 192)  # Array ZYX order, before patch padding.
DEFAULT_CLIP_RANGE = (-1000.0, 1000.0)
DEFAULT_BACKGROUND_HU = -1000.0
DEFAULT_PATCH_SIZE = 8


@dataclass(frozen=True)
class ZScoreStats:
    mean: float
    std: float
    clip_min: float
    clip_max: float
    pad_value: float


@dataclass(frozen=True)
class PadInfo:
    original_shape: tuple[int, int, int]
    padded_shape: tuple[int, int, int]
    pad_before: tuple[int, int, int]
    pad_after: tuple[int, int, int]


@dataclass(frozen=True)
class CropInfo:
    original_shape: tuple[int, int, int]
    cropped_shape: tuple[int, int, int]
    start: tuple[int, int, int]
    end: tuple[int, int, int]
    max_shape: tuple[int, int, int] | None


@dataclass(frozen=True)
class PreparedVolume:
    image: np.ndarray
    mask: np.ndarray | None
    patch_grid: tuple[int, int, int]
    metadata: dict[str, Any]


def parse_float_triplet(value: str | tuple[float, float, float] | None) -> tuple[float, float, float]:
    """Parse comma/space separated spacing values in SimpleITK XYZ order."""

    if value is None:
        return DEFAULT_TARGET_SPACING
    if isinstance(value, tuple):
        if len(value) != 3:
            raise ValueError(f"Expected 3 spacing values, got {value}")
        return tuple(float(v) for v in value)

    parts = _split_triplet(value)
    if len(parts) != 3:
        raise ValueError(f"Expected --target-spacing as three values, got {value!r}")
    spacing = tuple(float(v) for v in parts)
    if any(v <= 0 for v in spacing):
        raise ValueError(f"Target spacing values must be positive, got {spacing}")
    return spacing


def parse_optional_int_triplet(value: str | tuple[int, int, int] | None) -> tuple[int, int, int] | None:
    """Parse comma/space separated ZYX shape, or return None for no crop cap."""

    if value is None:
        return DEFAULT_MAX_SHAPE
    if isinstance(value, tuple):
        if len(value) != 3:
            raise ValueError(f"Expected 3 shape values, got {value}")
        shape = tuple(int(v) for v in value)
    else:
        normalized = value.strip().lower()
        if normalized in {"", "0", "none", "off", "false", "no"}:
            return None
        parts = _split_triplet(value)
        if len(parts) != 3:
            raise ValueError(f"Expected --max-shape as three values or 'none', got {value!r}")
        shape = tuple(int(v) for v in parts)

    if any(v <= 0 for v in shape):
        raise ValueError(f"Max-shape values must be positive, got {shape}")
    return shape


def nifti_case_id(path: str | Path) -> str:
    """Return a stable case id by stripping .nii or .nii.gz."""

    name = Path(path).name
    if name.endswith(".nii.gz"):
        return name[:-7]
    if name.endswith(".nii"):
        return name[:-4]
    return Path(path).stem


def is_nifti_path(path: str | Path) -> bool:
    name = Path(path).name.lower()
    return name.endswith(".nii") or name.endswith(".nii.gz")


def iter_nifti_files(input_dir: str | Path) -> list[Path]:
    root = Path(input_dir).expanduser()
    if not root.exists():
        raise FileNotFoundError(f"Input directory does not exist: {root}")
    if root.is_file():
        if not is_nifti_path(root):
            raise ValueError(f"Input file is not a NIfTI image: {root}")
        return [root]
    return sorted(path for path in root.rglob("*") if path.is_file() and is_nifti_path(path))


def load_preprocessed_volume(
    ct_path: str | Path,
    *,
    mask_path: str | Path | None = None,
    target_spacing: tuple[float, float, float] = DEFAULT_TARGET_SPACING,
    max_shape: tuple[int, int, int] | None = DEFAULT_MAX_SHAPE,
    patch_size: int = DEFAULT_PATCH_SIZE,
    clip_range: tuple[float, float] = DEFAULT_CLIP_RANGE,
    background_hu: float = DEFAULT_BACKGROUND_HU,
) -> PreparedVolume:
    """Load, orient, resample, normalize, crop, and pad one CT volume."""

    if patch_size <= 0:
        raise ValueError(f"patch_size must be positive, got {patch_size}")

    reference_image = load_resampled_lps_image(
        ct_path,
        target_spacing=target_spacing,
        is_mask=False,
        default_value=background_hu,
    )
    volume_hu, ct_metadata = sitk_array_and_metadata(reference_image, is_mask=False)

    mask_array: np.ndarray | None = None
    mask_metadata: dict[str, Any] | None = None
    if mask_path is not None:
        mask_array, mask_metadata = resample_mask_to_reference(mask_path, reference_image)
        mask_array = (mask_array > 0).astype(np.uint8, copy=False)
        if mask_array.shape != volume_hu.shape:
            raise ValueError(f"Mask shape {mask_array.shape} does not match CT shape {volume_hu.shape}")

    z_volume, z_stats = zscore_clipped_volume(
        volume_hu,
        clip_range=clip_range,
        background_hu=background_hu,
    )
    cropped_volume, cropped_mask, crop_info = center_crop_to_max_shape(z_volume, mask_array, max_shape)
    padded_volume, pad_info = center_pad_to_multiple(cropped_volume, patch_size, fill_value=z_stats.pad_value)
    padded_mask: np.ndarray | None = None
    if cropped_mask is not None:
        padded_mask, _ = center_pad_to_multiple(cropped_mask, patch_size, fill_value=0)
        padded_mask = (padded_mask > 0).astype(np.uint8, copy=False)

    patch_grid = tuple(int(dim // patch_size) for dim in padded_volume.shape)
    metadata = {
        "ct_path": str(Path(ct_path)),
        "mask_path": str(Path(mask_path)) if mask_path is not None else None,
        "target_spacing_xyz": [float(v) for v in target_spacing],
        "clip_range": [float(v) for v in clip_range],
        "background_hu": float(background_hu),
        "ct_metadata": ct_metadata,
        "mask_metadata": mask_metadata,
        "zscore": asdict(z_stats),
        "crop": asdict(crop_info),
        "pad": asdict(pad_info),
        "patch_size": int(patch_size),
        "patch_grid_zyx": [int(v) for v in patch_grid],
    }
    return PreparedVolume(
        image=padded_volume.astype(np.float32, copy=False),
        mask=padded_mask,
        patch_grid=patch_grid,
        metadata=metadata,
    )


def load_resampled_lps_image(
    path: str | Path,
    *,
    target_spacing: tuple[float, float, float],
    is_mask: bool,
    default_value: float,
) -> Any:
    sitk = _import_sitk()
    image = sitk.ReadImage(str(Path(path).expanduser()))
    oriented = sitk.DICOMOrient(image, "LPS")
    original_spacing = tuple(float(v) for v in oriented.GetSpacing())
    original_size = tuple(int(v) for v in oriented.GetSize())
    new_size = tuple(
        max(1, int(round(size * spacing / float(target))))
        for size, spacing, target in zip(original_size, original_spacing, target_spacing)
    )

    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing(tuple(float(v) for v in target_spacing))
    resampler.SetSize(new_size)
    resampler.SetOutputDirection(oriented.GetDirection())
    resampler.SetOutputOrigin(oriented.GetOrigin())
    resampler.SetTransform(sitk.Transform())
    resampler.SetDefaultPixelValue(float(0.0 if is_mask else default_value))
    resampler.SetInterpolator(sitk.sitkNearestNeighbor if is_mask else sitk.sitkLinear)
    return resampler.Execute(oriented)


def resample_mask_to_reference(mask_path: str | Path, reference_image: Any) -> tuple[np.ndarray, dict[str, Any]]:
    sitk = _import_sitk()
    mask_image = sitk.DICOMOrient(sitk.ReadImage(str(Path(mask_path).expanduser())), "LPS")
    resampler = sitk.ResampleImageFilter()
    resampler.SetReferenceImage(reference_image)
    resampler.SetTransform(sitk.Transform())
    resampler.SetDefaultPixelValue(0.0)
    resampler.SetInterpolator(sitk.sitkNearestNeighbor)
    resampled = resampler.Execute(mask_image)
    return sitk_array_and_metadata(resampled, is_mask=True)


def sitk_array_and_metadata(image: Any, *, is_mask: bool) -> tuple[np.ndarray, dict[str, Any]]:
    sitk = _import_sitk()
    array = sitk.GetArrayFromImage(image)
    dtype = np.uint8 if is_mask else np.float32
    metadata = {
        "spacing_xyz": [float(v) for v in image.GetSpacing()],
        "size_xyz": [int(v) for v in image.GetSize()],
        "array_shape_zyx": [int(v) for v in array.shape],
        "direction": [float(v) for v in image.GetDirection()],
        "origin_xyz": [float(v) for v in image.GetOrigin()],
    }
    return array.astype(dtype, copy=False), metadata


def zscore_clipped_volume(
    volume_hu: np.ndarray,
    *,
    clip_range: tuple[float, float] = DEFAULT_CLIP_RANGE,
    background_hu: float = DEFAULT_BACKGROUND_HU,
    eps: float = 1e-6,
) -> tuple[np.ndarray, ZScoreStats]:
    clip_min, clip_max = float(clip_range[0]), float(clip_range[1])
    clipped = np.clip(np.asarray(volume_hu, dtype=np.float32), clip_min, clip_max)
    mean = float(clipped.mean())
    std = float(clipped.std())
    if std < eps:
        std = 1.0
    normalized = (clipped - mean) / std
    pad_value = (float(background_hu) - mean) / std
    stats = ZScoreStats(
        mean=mean,
        std=std,
        clip_min=clip_min,
        clip_max=clip_max,
        pad_value=float(pad_value),
    )
    return normalized.astype(np.float32, copy=False), stats


def center_crop_to_max_shape(
    volume: np.ndarray,
    mask: np.ndarray | None,
    max_shape: tuple[int, int, int] | None,
) -> tuple[np.ndarray, np.ndarray | None, CropInfo]:
    arr = np.asarray(volume)
    if arr.ndim != 3:
        raise ValueError(f"Expected volume in [Z, Y, X], got shape {arr.shape}")
    original_shape = tuple(int(v) for v in arr.shape)
    if max_shape is None or all(dim <= cap for dim, cap in zip(original_shape, max_shape)):
        info = CropInfo(
            original_shape=original_shape,
            cropped_shape=original_shape,
            start=(0, 0, 0),
            end=original_shape,
            max_shape=max_shape,
        )
        return arr, mask, info

    center = _crop_center_from_mask(mask, original_shape)
    starts: list[int] = []
    ends: list[int] = []
    for dim, cap, mid in zip(original_shape, max_shape, center):
        length = min(dim, int(cap))
        start = int(round(float(mid) - length / 2.0))
        start = max(0, min(start, dim - length))
        starts.append(start)
        ends.append(start + length)

    slices = tuple(slice(start, end) for start, end in zip(starts, ends))
    cropped = arr[slices]
    cropped_mask = None if mask is None else np.asarray(mask)[slices]
    cropped_shape = tuple(int(v) for v in cropped.shape)
    info = CropInfo(
        original_shape=original_shape,
        cropped_shape=cropped_shape,
        start=tuple(starts),
        end=tuple(ends),
        max_shape=max_shape,
    )
    return cropped, cropped_mask, info


def center_pad_to_multiple(
    array: np.ndarray,
    multiple: int,
    *,
    fill_value: float | int,
) -> tuple[np.ndarray, PadInfo]:
    arr = np.asarray(array)
    if arr.ndim != 3:
        raise ValueError(f"Expected array in [Z, Y, X], got shape {arr.shape}")
    if multiple <= 0:
        raise ValueError(f"multiple must be positive, got {multiple}")

    original_shape = tuple(int(v) for v in arr.shape)
    padded_shape = tuple(int(np.ceil(dim / multiple) * multiple) for dim in original_shape)
    pad_before = tuple(int((target - dim) // 2) for dim, target in zip(original_shape, padded_shape))
    pad_after = tuple(
        int(target - dim - before)
        for dim, target, before in zip(original_shape, padded_shape, pad_before)
    )
    padded = np.pad(
        arr,
        tuple((before, after) for before, after in zip(pad_before, pad_after)),
        mode="constant",
        constant_values=fill_value,
    )
    info = PadInfo(
        original_shape=original_shape,
        padded_shape=padded_shape,
        pad_before=pad_before,
        pad_after=pad_after,
    )
    return padded.astype(arr.dtype, copy=False), info


def _crop_center_from_mask(mask: np.ndarray | None, shape: tuple[int, int, int]) -> tuple[float, float, float]:
    if mask is not None:
        coords = np.argwhere(np.asarray(mask) > 0)
        if coords.size:
            low = coords.min(axis=0)
            high = coords.max(axis=0)
            return tuple(float(v) for v in (low + high) / 2.0)
    return tuple((dim - 1) / 2.0 for dim in shape)


def _split_triplet(value: str) -> list[str]:
    return [part for part in value.replace("x", ",").replace("X", ",").replace(";", ",").replace(" ", ",").split(",") if part]


def _import_sitk():
    try:
        import SimpleITK as sitk
    except ImportError as exc:  # pragma: no cover - depends on runtime image.
        raise RuntimeError("SimpleITK is required for NIfTI loading. Install requirements.txt or the Docker image.") from exc
    return sitk


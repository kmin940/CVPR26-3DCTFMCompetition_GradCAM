# ruff: noqa
from __future__ import annotations

from typing import TYPE_CHECKING, Sequence, Union

import torch
import torch.nn.functional as F
from raidium.rd.models.pillar0.windowing import batch_apply_windowing_vectorized

if TYPE_CHECKING:
    import numpy as np

Tensorable = Union[torch.Tensor, "np.ndarray"]


class PrepareVolume:
    """Convert raw volume to float tensor in (D, H, W) order.

    Handles squeeze of trivial leading dim, permute when depth_last, and depth flip.
    """

    def __init__(self, depth_last: bool = True, flip_depth: bool = True) -> None:
        self.depth_last = depth_last
        self.flip_depth = flip_depth

    def __call__(self, volume: Tensorable, **_kwargs: object) -> torch.Tensor:
        vol = torch.as_tensor(volume).float()
        if vol.ndim == 4 and vol.shape[0] == 1:
            vol = vol.squeeze(0)
        if vol.ndim != 3:
            raise ValueError(f"Expected a 3D volume, got shape {vol.shape}")
        if self.depth_last:
            vol = vol.permute(2, 0, 1).contiguous()
        if self.flip_depth:
            vol = torch.flip(vol, dims=[0])
        return vol


class Resample3D:
    """Resample a 3D tensor to match target spacing via trilinear interpolation."""

    def __init__(self, target_spacing: tuple[float, ...] = (1.0, 1.0, 1.0)) -> None:
        self.target_spacing = target_spacing

    def __call__(
        self, tensor: torch.Tensor, current_spacing: tuple[float, ...] | None = None, **_kwargs: object
    ) -> torch.Tensor:
        if current_spacing is None:
            raise ValueError("Resample3D requires current_spacing (from metadata)")
        tensor = tensor.unsqueeze(0).unsqueeze(0)
        original_shape = tensor.shape[2:]
        scaling_factors = [current_spacing[i] / self.target_spacing[i] for i in range(len(original_shape))]
        new_shape = [max(int(original_shape[i] * scaling_factors[i]), 1) for i in range(len(original_shape))]
        resized = F.interpolate(tensor, size=new_shape, mode="trilinear", align_corners=False)
        return resized.squeeze(0).squeeze(0)


class Crop3D:
    """Device-agnostic 3D crop.

    H and W are center-cropped, depth is random in training and centered in eval.
    Handles 3D (D, H, W), 4D (B, D, H, W) and 5D (B, C, D, H, W) tensors.
    """

    def __init__(
        self,
        target_shape: tuple[int, int, int] = (192, 192, 192),
        training: bool = True,
    ) -> None:
        self.target_shape = target_shape
        self.training = training

    def __call__(self, images: torch.Tensor, **_kwargs: object) -> torch.Tensor:
        orig_ndim = images.dim()
        if orig_ndim == 3:
            images = images.unsqueeze(0).unsqueeze(0)
        elif orig_ndim == 4:
            images = images.unsqueeze(1)

        _, _, d, h, w = images.shape
        td, th, tw = self.target_shape

        h_start = max((h - th) // 2, 0)
        w_start = max((w - tw) // 2, 0)

        if td >= d:
            d_start = 0
        elif self.training:
            d_start = int(torch.randint(0, max(d - td, 1) + 1, ()).item())
        else:
            d_start = (d - td) // 2

        cropped = images[
            :,
            :,
            d_start : d_start + min(td, d),
            h_start : h_start + min(th, h),
            w_start : w_start + min(tw, w),
        ]

        if orig_ndim == 3:
            cropped = cropped.squeeze(0).squeeze(0)
        elif orig_ndim == 4:
            cropped = cropped.squeeze(1)
        return cropped


class Pad3D:
    """Device-agnostic 3D center-pad to target shape.

    Handles 3D (D, H, W), 4D (B, D, H, W) and 5D (B, C, D, H, W) tensors.
    """

    def __init__(
        self,
        target_shape: tuple[int, int, int] = (192, 192, 192),
        padding_value: float = -1024.0,
    ) -> None:
        self.target_shape = target_shape
        self.padding_value = padding_value

    def __call__(self, images: torch.Tensor, **_kwargs: object) -> torch.Tensor:
        orig_ndim = images.dim()
        if orig_ndim == 3:
            images = images.unsqueeze(0).unsqueeze(0)
        elif orig_ndim == 4:
            images = images.unsqueeze(1)

        _, _, cd, ch, cw = images.shape
        td, th, tw = self.target_shape

        if cd < td or ch < th or cw < tw:
            diff_d = max(td - cd, 0)
            diff_h = max(th - ch, 0)
            diff_w = max(tw - cw, 0)
            images = F.pad(
                images,
                (
                    diff_w // 2,
                    diff_w - diff_w // 2,
                    diff_h // 2,
                    diff_h - diff_h // 2,
                    diff_d // 2,
                    diff_d - diff_d // 2,
                ),
                value=self.padding_value,
            )

        if orig_ndim == 3:
            images = images.squeeze(0).squeeze(0)
        elif orig_ndim == 4:
            images = images.squeeze(1)
        return images


class Rotation3D:
    """Device-agnostic random rotation using affine_grid + grid_sample.

    Supports rotation around Z-axis only (default) or all three axes.
    Operates in float32 for numerical stability, casts back to original dtype.
    Handles 3D (D, H, W), 4D (B, D, H, W) and 5D (B, C, D, H, W) tensors.
    """

    def __init__(
        self,
        degrees: float = 10.0,
        p: float = 0.5,
        training: bool = True,
        axes: str = "z",
    ) -> None:
        self.degrees = degrees
        self.p = p
        self.training = training
        self.axes = axes

    @staticmethod
    def _random_angle(degrees: float) -> float:
        return (torch.rand(1).item() * 2 - 1) * degrees

    @staticmethod
    def _rot_z(angle_rad: float, device: torch.device) -> torch.Tensor:
        c = float(torch.cos(torch.tensor(angle_rad)))
        s = float(torch.sin(torch.tensor(angle_rad)))
        return torch.tensor([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=torch.float32, device=device)

    @staticmethod
    def _rot_x(angle_rad: float, device: torch.device) -> torch.Tensor:
        c = float(torch.cos(torch.tensor(angle_rad)))
        s = float(torch.sin(torch.tensor(angle_rad)))
        return torch.tensor([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=torch.float32, device=device)

    @staticmethod
    def _rot_y(angle_rad: float, device: torch.device) -> torch.Tensor:
        c = float(torch.cos(torch.tensor(angle_rad)))
        s = float(torch.sin(torch.tensor(angle_rad)))
        return torch.tensor([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=torch.float32, device=device)

    def __call__(self, images: torch.Tensor, **_kwargs: object) -> torch.Tensor:
        if not self.training or torch.rand(1).item() > self.p:
            return images

        orig_ndim = images.dim()
        if orig_ndim == 3:
            images = images.unsqueeze(0).unsqueeze(0)
        elif orig_ndim == 4:
            images = images.unsqueeze(1)

        original_dtype = images.dtype
        images_f32 = images.float()
        b, c, d, h, w = images_f32.shape
        device = images_f32.device
        pi = 3.141592653589793

        angle_z = self._random_angle(self.degrees) * pi / 180.0
        rot_mat = self._rot_z(angle_z, device)

        if self.axes == "all":
            angle_x = self._random_angle(self.degrees) * pi / 180.0
            angle_y = self._random_angle(self.degrees) * pi / 180.0
            rot_mat = rot_mat @ self._rot_x(angle_x, device) @ self._rot_y(angle_y, device)

        affine = torch.zeros(b, 3, 4, dtype=torch.float32, device=device)
        affine[:, :3, :3] = rot_mat.unsqueeze(0)

        grid = F.affine_grid(affine, [b, c, d, h, w], align_corners=False)
        rotated = F.grid_sample(images_f32, grid, mode="bilinear", padding_mode="border", align_corners=False)
        rotated = rotated.to(dtype=original_dtype)

        if orig_ndim == 3:
            rotated = rotated.squeeze(0).squeeze(0)
        elif orig_ndim == 4:
            rotated = rotated.squeeze(1)
        return rotated


class RandomIntensityShift:
    """Random intensity scale and shift for Hounsfield unit augmentation.

    Applied before windowing on raw HU values.
    Handles 3D (D, H, W), 4D (B, D, H, W) and 5D (B, C, D, H, W) tensors.
    """

    def __init__(
        self,
        scale_range: tuple[float, float] = (0.95, 1.05),
        shift_range: tuple[float, float] = (-10.0, 10.0),
        p: float = 0.5,
        training: bool = True,
    ) -> None:
        self.scale_range = scale_range
        self.shift_range = shift_range
        self.p = p
        self.training = training

    def __call__(self, images: torch.Tensor, **_kwargs: object) -> torch.Tensor:
        if not self.training or torch.rand(1).item() > self.p:
            return images
        scale = torch.empty(1, device=images.device).uniform_(self.scale_range[0], self.scale_range[1]).item()
        shift = torch.empty(1, device=images.device).uniform_(self.shift_range[0], self.shift_range[1]).item()
        return images * scale + shift


class RandomCrop3D:
    """Random crop with jitter on all three axes.

    Unlike Crop3D which center-crops H/W, this applies a random offset on all axes
    during training for spatial diversity.
    Handles 3D (D, H, W), 4D (B, D, H, W) and 5D (B, C, D, H, W) tensors.
    """

    def __init__(
        self,
        target_shape: tuple[int, int, int] = (192, 192, 192),
        training: bool = True,
    ) -> None:
        self.target_shape = target_shape
        self.training = training

    def __call__(self, images: torch.Tensor, **_kwargs: object) -> torch.Tensor:
        orig_ndim = images.dim()
        if orig_ndim == 3:
            images = images.unsqueeze(0).unsqueeze(0)
        elif orig_ndim == 4:
            images = images.unsqueeze(1)

        _, _, d, h, w = images.shape
        td, th, tw = self.target_shape

        if self.training:
            d_start = int(torch.randint(0, max(d - td, 1) + 1, ()).item()) if d > td else 0
            h_start = int(torch.randint(0, max(h - th, 1) + 1, ()).item()) if h > th else 0
            w_start = int(torch.randint(0, max(w - tw, 1) + 1, ()).item()) if w > tw else 0
        else:
            d_start = max((d - td) // 2, 0)
            h_start = max((h - th) // 2, 0)
            w_start = max((w - tw) // 2, 0)

        cropped = images[
            :,
            :,
            d_start : d_start + min(td, d),
            h_start : h_start + min(th, h),
            w_start : w_start + min(tw, w),
        ]

        if orig_ndim == 3:
            cropped = cropped.squeeze(0).squeeze(0)
        elif orig_ndim == 4:
            cropped = cropped.squeeze(1)
        return cropped


class ApplyWindowing:
    """Vectorized CT windowing.

    Handles 3D (D, H, W), 4D (B, D, H, W) and 5D (B, C, D, H, W) input.
    The channel dimension is expanded by windowing (1 -> N windows).
    """

    def __init__(
        self,
        window_type: str | list[str] = "all",
        modality: str = "CT",
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.window_type = window_type
        self.modality = modality
        self.dtype = dtype

    def __call__(self, images: torch.Tensor, **_kwargs: object) -> torch.Tensor:
        orig_ndim = images.dim()
        if orig_ndim == 3:
            images = images.unsqueeze(0).unsqueeze(0)
        elif orig_ndim == 4:
            images = images.unsqueeze(1)

        result = batch_apply_windowing_vectorized(
            images,
            windows=self.window_type,
            modality=self.modality,
            torch_operating_dtype=self.dtype,
        )

        if orig_ndim == 3:
            result = result.squeeze(0)
        return result


def _reorder_hwd_to_dhw(t: tuple) -> tuple:
    """Reorder a (H, W, D) tuple to (D, H, W)."""
    return (t[2], t[0], t[1])


class AtlasTransform:
    def __init__(
        self,
        precomputed: bool = False,
        depth_last: bool = True,
        training: bool = True,
        cpu_transforms: Sequence | None = None,
        **_kwargs: object,
    ) -> None:
        self.precomputed = precomputed
        self.depth_last = depth_last

        if cpu_transforms:
            for t in cpu_transforms:
                if hasattr(t, "training"):
                    t.training = training
            self._cpu_transforms = list(cpu_transforms)
        else:
            self._cpu_transforms = []

    def __call__(self, volume: Tensorable, metadata: dict, **kwargs: object) -> torch.Tensor:
        if self.precomputed:
            vol: torch.Tensor | Tensorable = torch.as_tensor(volume).float()
            return vol

        vol = volume
        context: dict[str, object] = {}
        resolution = metadata.get("resolution") if metadata else None
        if resolution is not None:
            current_spacing = tuple(resolution)
            if self.depth_last:
                current_spacing = _reorder_hwd_to_dhw(current_spacing)
            context["current_spacing"] = current_spacing

        for t in self._cpu_transforms:
            vol = t(vol, **context)

        return vol

"""Pooling utilities for FlexiCT 3D Codabench embeddings."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def build_embedding(
    cls_tokens: torch.Tensor,
    patch_tokens: torch.Tensor,
    *,
    patch_grid: tuple[int, int, int],
    mask: np.ndarray | torch.Tensor | None = None,
    patch_size: int = 8,
    output_dim: int | None = 2048,
) -> torch.Tensor:
    """Return ``concat(cls, mean_patch)`` with optional ROI patch pooling.

    ``output_dim`` pads or truncates the model-native feature. The current
    checked-in FlexiCT-3D backbone emits 864-D tokens, so the native concat is
    1728-D; the challenge wrapper defaults to right-padding this to 2048-D.
    """

    if cls_tokens.ndim != 2:
        raise ValueError(f"Expected cls_tokens [B, C], got {tuple(cls_tokens.shape)}")
    if patch_tokens.ndim != 3:
        raise ValueError(f"Expected patch_tokens [B, N, C], got {tuple(patch_tokens.shape)}")
    if cls_tokens.shape[0] != patch_tokens.shape[0]:
        raise ValueError("CLS and patch token batch sizes differ")
    if cls_tokens.shape[0] != 1:
        raise ValueError("3D feature extraction currently supports batch_size=1")

    expected_tokens = int(patch_grid[0] * patch_grid[1] * patch_grid[2])
    if patch_tokens.shape[1] != expected_tokens:
        raise ValueError(
            f"Patch token count {patch_tokens.shape[1]} does not match patch grid {patch_grid}"
        )

    patch_mean = pool_patch_tokens(
        patch_tokens,
        patch_grid=patch_grid,
        mask=mask,
        patch_size=patch_size,
    )
    embedding = torch.cat([cls_tokens, patch_mean], dim=1)
    return resize_embedding_dim(embedding, output_dim)


def build_vlm_embedding(
    cls_tokens: torch.Tensor,
    patch_tokens: torch.Tensor,
    *,
    projection: torch.nn.Module,
    patch_grid: tuple[int, int, int],
    mask: np.ndarray | torch.Tensor | None = None,
    patch_size: int = 8,
    output_dim: int | None = 2048,
) -> torch.Tensor:
    """Return normalized FlexiCT-VLM image embedding from CLS and patch tokens.

    The VLM image tower projects ``concat(cls, mean_patch)`` to 1024-D. ROI masks
    replace the global patch mean with the masked patch mean before projection.
    """

    patch_mean = pool_patch_tokens(
        patch_tokens,
        patch_grid=patch_grid,
        mask=mask,
        patch_size=patch_size,
    )
    joint = torch.cat([cls_tokens, patch_mean], dim=1)
    embedding = F.normalize(projection(joint), dim=-1)
    return resize_embedding_dim(embedding, output_dim)


def resize_embedding_dim(embedding: torch.Tensor, output_dim: int | None) -> torch.Tensor:
    if output_dim is None or int(output_dim) <= 0:
        return embedding
    output_dim = int(output_dim)
    current_dim = int(embedding.shape[-1])
    if current_dim == output_dim:
        return embedding
    if current_dim > output_dim:
        return embedding[..., :output_dim]
    pad = embedding.new_zeros(*embedding.shape[:-1], output_dim - current_dim)
    return torch.cat([embedding, pad], dim=-1)


def pool_patch_tokens(
    patch_tokens: torch.Tensor,
    *,
    patch_grid: tuple[int, int, int],
    mask: np.ndarray | torch.Tensor | None,
    patch_size: int,
) -> torch.Tensor:
    global_mean = patch_tokens.mean(dim=1)
    patch_mask = mask_to_patch_grid_mask(
        mask,
        patch_grid=patch_grid,
        patch_size=patch_size,
        device=patch_tokens.device,
    )
    if patch_mask is None:
        return global_mean

    channels = patch_tokens.shape[-1]
    patch_volume = patch_tokens.reshape(1, patch_grid[0], patch_grid[1], patch_grid[2], channels)
    selected = patch_volume[0][patch_mask]
    if selected.numel() == 0:
        return global_mean
    return selected.mean(dim=0, keepdim=True)


def mask_to_patch_grid_mask(
    mask: np.ndarray | torch.Tensor | None,
    *,
    patch_grid: tuple[int, int, int],
    patch_size: int,
    device: torch.device,
) -> torch.Tensor | None:
    """Convert a voxel mask to a boolean [Dp, Hp, Wp] patch mask."""

    if mask is None:
        return None

    if isinstance(mask, torch.Tensor):
        mask_tensor = mask.detach().to(device=device, dtype=torch.float32)
    else:
        mask_array = np.asarray(mask)
        if mask_array.size == 0:
            return None
        mask_tensor = torch.as_tensor(mask_array, dtype=torch.float32, device=device)

    while mask_tensor.ndim > 3:
        mask_tensor = mask_tensor.squeeze(0)
    if mask_tensor.ndim != 3:
        raise ValueError(f"Expected ROI mask [D, H, W], got {tuple(mask_tensor.shape)}")
    if torch.count_nonzero(mask_tensor).item() == 0:
        return None

    mask_tensor = (mask_tensor > 0).to(dtype=torch.float32)[None, None]
    if all(int(size) == int(grid * patch_size) for size, grid in zip(mask_tensor.shape[-3:], patch_grid)):
        pooled = F.max_pool3d(mask_tensor, kernel_size=patch_size, stride=patch_size)
    else:
        pooled = F.interpolate(mask_tensor, size=patch_grid, mode="nearest")
    patch_mask = pooled[0, 0] > 0
    if torch.count_nonzero(patch_mask).item() == 0:
        return None
    return patch_mask

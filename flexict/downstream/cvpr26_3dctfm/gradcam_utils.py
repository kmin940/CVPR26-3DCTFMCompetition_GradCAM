"""Helpers for gradcam_LP.py (FlexiCT-VLM): probe, hooks, Grad-CAM, and the map on the input grid.

Nothing here changes the model's computation. ``gradcam_LP.py`` is the team's
``extract_features_lp.py`` with a small diff; everything Grad-CAM-specific that
is not the embedding itself lives here.

Geometry: FlexiCT's own ``load_preprocessed_volume`` records the resampled
image (LPS, input origin copied), the crop start and the pad. Token k sits at
the centre of its 8-voxel patch, ``k*8 + 3.5`` model voxels; that grid of
token centres is mapped to the input's voxel indices and each native voxel
takes its NEAREST token (0 and uncovered outside the crop; no edge clamping).
A voxel centre EXACTLY on a token boundary goes to the token on the HIGHER
input-index side (same rule in all three folders of this repository).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch

TIE_NUDGE = 1e-4  # input voxels; see native_token_indices


def load_probe(path: str, device: torch.device) -> dict:
    """A CVPR26 LP checkpoint: ``state_dict`` with ``clfs.<name>.weight [1, C]`` / ``.bias``."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = ckpt["state_dict"]
    weight = next(v for k, v in state.items() if k.endswith(".weight")).reshape(-1).float()
    bias = next(v for k, v in state.items() if k.endswith(".bias")).reshape(-1).float()
    norm = ckpt.get("norm", "raw")
    mean, std = ckpt.get("feat_mean"), ckpt.get("feat_std")
    if norm == "std" and (mean is None or std is None):
        raise ValueError(f"{path}: norm='std' but no feat_mean/feat_std in the checkpoint")
    as_t = lambda v: None if v is None else torch.as_tensor(v, dtype=torch.float32).reshape(-1).to(device)  # noqa: E731
    return {"weight": weight.to(device), "bias": bias.to(device), "norm": norm,
            "mean": as_t(mean), "std": as_t(std), "name": str(ckpt.get("head_name", ""))}

def probe_logit(probe: dict, embedding: torch.Tensor) -> torch.Tensor:
    """``w @ norm(x) + b``, differentiable. Normalisation as in LP training."""
    x = embedding.reshape(-1).float()
    norm = probe["norm"]
    if norm == "raw":
        pass
    elif norm == "l2":
        x = x / x.norm()
    elif norm == "std":
        x = (x - probe["mean"]) / probe["std"]
    elif norm == "ln":
        x = (x - x.mean()) / x.std(unbiased=False)
    else:
        raise ValueError(f"unknown probe norm {norm!r}")
    if x.numel() != probe["weight"].numel():
        raise ValueError(f"embedding is {x.numel()}-d, probe is {probe['weight'].numel()}-d")
    return probe["weight"] @ x + probe["bias"][0]


class Watch:
    """Forward hooks on ``{name: module}`` that keep each output and its gradient."""

    def __init__(self, modules: dict):
        self.modules = modules
        self.outputs: dict[str, torch.Tensor] = {}
        self.fires = {name: 0 for name in modules}
        self.handles = []

    def __enter__(self):
        if any(getattr(m, "grad_checkpointing", False) for m in self.modules.values()):
            raise RuntimeError("gradient checkpointing would fire hooks twice; disable it")
        for name, module in self.modules.items():
            self.handles.append(module.register_forward_hook(self._hook(name)))
        return self

    def _hook(self, name):
        def hook(_module, _inputs, output):
            self.fires[name] += 1
            output.retain_grad()
            self.outputs[name] = output
        return hook

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()

    def activations_and_grads(self) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        bad = {n: c for n, c in self.fires.items() if c != 1}
        if bad:
            raise RuntimeError(f"watched layers fired {bad} times; expected once each")
        return {n: (t.detach(), t.grad.detach()) for n, t in self.outputs.items()}


def grad_cam(a: torch.Tensor, g: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Grad-CAM over tokens: a, g [N, C] -> (ReLU map [N], signed map [N])."""
    signed = (a.float() @ g.float().mean(dim=0)).cpu().numpy().astype(np.float32)
    return np.maximum(signed, 0.0), signed


def patch_rows(name: str, t: torch.Tensor, n_prefix: int, n_patch: int) -> torch.Tensor:
    """[1, N_all, C] -> [N_patch, C]: drop CLS + storage tokens."""
    n = int(t.shape[1])
    if name == "final_out" and n == n_patch:  # untied norms: `norm` saw patch rows only
        return t[0]
    if n != n_patch + n_prefix:
        raise RuntimeError(f"{name}: {n} tokens, expected {n_prefix} prefix + {n_patch} patches")
    return t[0, n_prefix:]


def token_grid_geometry(meta: dict, patch: int):
    """Origin / spacing / direction (LPS, xyz) of the grid of token CENTRES.

    Model voxel m (zyx) is resampled voxel ``m - pad_before + crop_start``; token
    k covers model voxels ``k*patch .. k*patch + patch-1`` and sits at their
    centre ``k*patch + (patch-1)/2``. The resampled image's origin is the
    oriented input's origin (``preprocess.py:213``).
    """
    ct = meta["ct_metadata"]
    spacing = np.asarray(ct["spacing_xyz"], np.float64)
    origin = np.asarray(ct["origin_xyz"], np.float64)
    direction = np.asarray(ct["direction"], np.float64).reshape(3, 3)
    start_zyx = np.asarray(meta["crop"]["start"], np.float64) - np.asarray(meta["pad"]["pad_before"], np.float64)
    first_xyz = start_zyx[::-1] + (patch - 1) / 2.0  # resampled index of token (0,0,0)
    tok_origin = origin + direction @ (spacing * first_xyz)
    return tok_origin, spacing * patch, direction


def token_to_input_index(image: sitk.Image, tok_origin, tok_spacing, tok_direction) -> np.ndarray:
    """4x4 affine: token (i,j,k) -> continuous voxel index (i,j,k) of the input image."""
    in_dir = np.asarray(image.GetDirection(), np.float64).reshape(3, 3)
    in_sp = np.asarray(image.GetSpacing(), np.float64)
    in_org = np.asarray(image.GetOrigin(), np.float64)
    to_in = np.linalg.inv(in_dir @ np.diag(in_sp))
    affine = np.eye(4)
    affine[:3, :3] = to_in @ tok_direction @ np.diag(tok_spacing)
    affine[:3, 3] = to_in @ (tok_origin - in_org)
    return affine


def native_token_indices(affine_tok2in: np.ndarray, in_size_xyz, grid_zyx):
    """Per input axis, the nearest token index (or -1 = outside the field of view).

    DICOMOrient only permutes / flips axes, so the input -> token map is
    separable: each input axis drives exactly one token axis. Nearest is
    the rounded continuous token index ``(n - offset) / scale``; anything
    outside ``[0, n)`` is uncovered (no edge clamping).
    A native voxel centre lying EXACTLY on a token boundary (native and token
    spacings commensurate, e.g. 3 mm slices) is a tie. It goes to the token on the
    HIGHER input-index side: the input index is nudged by TIE_NUDGE (1e-4 voxel)
    before rounding, so this rule, not float noise, decides. Same rule in all three
    scripts of this repo.
    """
    lin, off = affine_tok2in[:3, :3], affine_tok2in[:3, 3]  # rows: input axes, cols: token axes
    grid_xyz = list(grid_zyx)[::-1]
    pairs = []
    for i in range(3):
        j = int(np.argmax(np.abs(lin[i])))
        others = np.delete(np.abs(lin[i]), j)
        if others.max() > 1e-6 * abs(lin[i, j]):
            raise RuntimeError("input and token grids are not axis-aligned; cannot map separably")
        n = np.arange(int(in_size_xyz[i]), dtype=np.float64)
        idx = np.floor((n + TIE_NUDGE - off[i]) / lin[i, j] + 0.5).astype(np.int64)
        idx[(idx < 0) | (idx >= grid_xyz[j])] = -1
        pairs.append((j, idx))
    return pairs


def push_to_native(values_zyx: np.ndarray, pairs) -> tuple[np.ndarray, np.ndarray]:
    """Token map [gz, gy, gx] -> input array [nz, ny, nx] (sitk order), plus coverage."""
    # input array axis a <-> input xyz axis 2-a; it maps to token xyz axis j, array axis 2-j.
    perm = [2 - pairs[2 - a][0] for a in range(3)]
    idx = [pairs[2 - a][1] for a in range(3)]
    if sorted(perm) != [0, 1, 2]:
        raise RuntimeError(f"input axes do not map one-to-one onto token axes: {perm}")
    vals = np.transpose(values_zyx, perm)
    safe = [np.where(i < 0, 0, i) for i in idx]
    out = vals[np.ix_(*safe)].astype(np.float32)
    covered = (idx[0] >= 0)[:, None, None] & (idx[1] >= 0)[None, :, None] & (idx[2] >= 0)[None, None, :]
    out[~covered] = 0.0
    return out, covered


def write_like(array: np.ndarray, reference: sitk.Image, path: Path) -> None:
    img = sitk.GetImageFromArray(array)
    img.CopyInformation(reference)
    sitk.WriteImage(img, str(path), useCompression=True)


def save_outputs(out_dir, case, input_path, metadata, grid, patch, cams: dict, logit: float) -> float:
    """Write <case>_gradcam.npz, <case>_gradcam_<layer>.nii.gz, <case>_coverage.nii.gz."""
    out_dir = Path(out_dir)
    native = sitk.ReadImage(str(input_path))
    tok_origin, tok_spacing, tok_dir = token_grid_geometry(metadata, patch)
    tok2in = token_to_input_index(native, tok_origin, tok_spacing, tok_dir)
    pairs = native_token_indices(tok2in, native.GetSize(), grid)
    covered = None
    for name, (cam, _) in cams.items():
        peak = float(cam.max())
        vol, covered = push_to_native(cam / peak if peak > 0 else cam, pairs)
        write_like(vol, native, out_dir / f"{case}_gradcam_{name}.nii.gz")
    write_like(covered.astype(np.uint8), native, out_dir / f"{case}_coverage.nii.gz")
    npz = {f"gradcam_{n}": c for n, (c, _) in cams.items()}
    npz.update({f"gradcam_signed_{n}": s for n, (_, s) in cams.items()})
    npz.update(
        layers=np.array(list(cams)), logit=np.float64(logit), prob=np.float64(1 / (1 + np.exp(-logit))),
        token_grid_zyx=np.array(grid), token_origin_lps=tok_origin, token_spacing_xyz=tok_spacing,
        token_direction=tok_dir.reshape(-1), token_to_input_ijk=tok2in, input_size_xyz=np.array(native.GetSize()),
        preprocess_json=np.array(json.dumps(
            {k: metadata[k] for k in ("zscore", "crop", "pad", "target_spacing_xyz", "patch_grid_zyx")})),
    )
    np.savez_compressed(out_dir / f"{case}_gradcam.npz", **npz)
    return float(covered.mean())

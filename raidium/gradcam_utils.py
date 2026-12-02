"""Helpers for gradcam_LP.py (Raidium / Magritte): probe, watched layers, Grad-CAM,
and the map on the input grid.

Nothing here changes the model's computation. ``gradcam_LP.py`` is the team's
``extract_feat_LP.py`` with a small diff; everything Grad-CAM-specific that is
not the embedding itself lives here.

Layers (``--layers``; default ``s0.final``)
-------------------------------------------
The backbone keeps three token streams: scale 0 (32^3 tokens, 6 team voxels =
~9 mm), scale 1 (8^3) and scale 2 (2^3). Scale 0 only lives through stage 0
(2 blocks), scale 1 through stages 0-1, scale 2 through all three stages.

``s0.final`` (alias ``x0_final``)
    Scale-0 tokens after stage 0's last block, captured when that block's
    bottom-up cross-attention reads them (``out_scales[0]`` when
    ``_aggregate_one2one_xattn(S=1)`` is called, ``multimodal_msa.py:486-488``).
    Its gradient is the total derivative: through the scale-0 readout AND
    through x1 -> stages 1-2 -> the scale-1/2 readouts.
``s<k>.out``
    Scale k's final token tensor, the one the readout pools.
``s<k>.in.stage<j>.block<i>``
    Output of ``norm1_q`` of the ``CrossWindowBlock`` handling scale k inside
    stage j's block i (for k > j it fires twice per forward; the last fire is kept).
``s1.stage0_end``, ``s2.stage0_end``
    Scales 1 and 2 as stage 0 hands them to stage 1 (identity ``x * 1.0`` on
    the block's returned list).

Coarse-scale maps are replicated (nearest) onto the 32^3 scale-0 grid.

Geometry
--------
Token k (team axis t) is placed at the centre of its 6-voxel block of the 192^3
cube, ``6k + 2.5``; cube -> resampled index adds the crop start (read off the
team's own Crop3D/Pad3D/RandomCrop3D by pushing an index ramp through them);
resampled -> input voxel inverts ``F.interpolate``'s ``align_corners=False``
rule, ``n = (u + 0.5) * N / M - 0.5``; then the axis permutation/flips of
``PrepareVolume`` and of the RAS reorientation are undone. Native maps take each
voxel's NEAREST token; voxels outside the 192^3 field of view are 0 and
uncovered. A voxel centre EXACTLY on a token boundary goes to the token on the
HIGHER input-index side (same rule in all three folders of this repository).
"""

from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
import torch

PROBE_NORMS = ("raw", "l2", "std", "ln")
EVAL_STAGES = ("PrepareVolume", "Resample3D", "Crop3D", "Pad3D", "RandomCrop3D",
               "Rotation3D", "RandomIntensityShift", "ApplyWindowing")
DEFAULT_LAYER = "s0.final"
ALIASES = {"x0_final": "s0.final"}
TIE_NUDGE = 1e-4  # input voxels; see nearest_token_index


def load_probe(path: str, device: torch.device) -> dict:
    """``{'state_dict': {'clfs.<name>.weight': [1, C], '.bias': [1]}, 'norm': ...}``."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    weight = next(v for k, v in state.items() if k.endswith(".weight")).reshape(-1).float()
    bias = float(next(v for k, v in state.items() if k.endswith(".bias")).reshape(-1)[0])
    norm = ckpt.get("norm", "raw") if isinstance(ckpt, dict) else "raw"
    if norm not in PROBE_NORMS:
        raise ValueError(f"unknown probe norm {norm!r}")
    mean, std = (ckpt.get("feat_mean"), ckpt.get("feat_std")) if isinstance(ckpt, dict) else (None, None)
    if norm == "std" and (mean is None or std is None):
        raise ValueError("probe norm='std' but the checkpoint has no feat_mean/feat_std")
    as_t = lambda v: None if v is None else torch.as_tensor(v, dtype=torch.float32).reshape(-1).to(device)  # noqa: E731
    return {"weight": weight.to(device), "bias": bias, "norm": norm,
            "mean": as_t(mean), "std": as_t(std), "path": path}


def probe_logit(probe: dict, embedding: torch.Tensor) -> torch.Tensor:
    x = embedding.reshape(-1).float()
    if x.numel() != probe["weight"].numel():
        raise ValueError(f"embedding is {x.numel()}-d, probe expects {probe['weight'].numel()}-d "
                         f"(wrong recipe? see --disease / --recipe)")
    norm = probe["norm"]
    if norm == "l2":
        x = x / x.norm()
    elif norm == "std":
        x = (x - probe["mean"]) / probe["std"]
    elif norm == "ln":
        x = (x - x.mean()) / x.std(unbiased=False)
    return probe["weight"] @ x + probe["bias"]


def measure_crop_start(crop_stages, team_shape, target, pad_value) -> list[int]:
    """Push an index ramp through Crop3D/Pad3D/RandomCrop3D; return the resampled
    index of cube position 0 per team axis (negative = starts inside the pad)."""
    starts = []
    for t in range(3):
        shape = [224, 224, 224]
        shape[t] = team_shape[t]
        view = [1, 1, 1]
        view[t] = team_shape[t]
        ramp = torch.arange(team_shape[t], dtype=torch.float32).reshape(view).expand(*shape).contiguous()
        out = ramp
        for stage in crop_stages:
            out = stage(out)
        line = out.movedim(t, 0)[:, 0, 0].numpy().astype(np.float64)
        assert line.shape[0] == target[t]
        kept = np.flatnonzero(line != pad_value)
        first = int(kept[0])
        run = line[kept[0]:kept[-1] + 1]
        if not np.array_equal(run, run[0] + np.arange(run.size)):
            raise AssertionError(f"crop chain did not keep a contiguous run on team axis {t}")
        starts.append(int(run[0]) - first)
    return starts


def slice_with_pad(array, starts, target, pad_value) -> np.ndarray:
    out = np.full(target, pad_value, np.float32)
    src, dst = [], []
    for a in range(3):
        lo, hi = max(starts[a], 0), min(starts[a] + target[a], array.shape[a])
        src.append(slice(lo, hi))
        dst.append(slice(lo - starts[a], hi - starts[a]))
    out[tuple(dst)] = array[tuple(src)]
    return out


def file_axis_map(affine: np.ndarray) -> list[tuple[int, bool]]:
    """For each INPUT-file axis i: (team axis, reversed?).

    load_volume_ras reorients with nib.io_orientation (file axis i -> RAS axis
    ornt[i,0], flipped if ornt[i,1] == -1); PrepareVolume(depth_last=True,
    flip_depth=True) then permutes RAS (H, W, D) -> team (D, H, W) and reverses
    team axis 0 (atlas_transform.py:26-36).
    """
    ornt = nib.io_orientation(affine)
    ras_to_team = {0: 1, 1: 2, 2: 0}
    out = []
    for i in range(3):
        ras_axis, ras_flip = int(ornt[i, 0]), bool(ornt[i, 1] < 0)
        team_axis = ras_to_team[ras_axis]
        out.append((team_axis, ras_flip ^ (team_axis == 0)))
    return out


def token_to_voxel(prep: dict, axis_map, grid: tuple[int, int, int], pool: int) -> np.ndarray:
    """4x4: file-ordered token index -> input voxel index (centres, float)."""
    m = np.eye(4)
    for i, (t, rev) in enumerate(axis_map):
        n_len, m_len, s = prep["prepared_shape"][t], prep["resampled_shape"][t], prep["crop_start"][t]
        r = n_len / m_len                      # input voxels per resampled voxel
        # team: n = r * (pool*k + (pool-1)/2 + s + 0.5) - 0.5
        offset = r * ((pool - 1) / 2.0 + s + 0.5) - 0.5
        if rev:                                # f = N-1-n, k_team = G-1-k_file
            offset = (n_len - 1) - (offset + r * pool * (grid[t] - 1))
        m[i, i] = r * pool
        m[i, 3] = offset
    return m


def team_grid_to_file(values: np.ndarray, axis_map) -> np.ndarray:
    """[Gd, Gh, Gw] team-order grid -> grid in input-file axis order."""
    out = np.transpose(values, [t for t, _ in axis_map])
    flips = [i for i, (_, rev) in enumerate(axis_map) if rev]
    return np.ascontiguousarray(np.flip(out, axis=flips) if flips else out)


def nearest_token_index(t2v: np.ndarray, shape, grid_file) -> list[np.ndarray]:
    """Per file axis, the nearest token index (-1 = outside the field of view).

    A native voxel centre lying EXACTLY on a token boundary (native and token
    spacings commensurate, e.g. 3 mm slices) is a tie. It goes to the token on the
    HIGHER input-index side: the input index is nudged by TIE_NUDGE (1e-4 voxel)
    before rounding, so this rule, not float noise, decides. Same rule in all three
    scripts of this repo.
    """
    idx = []
    for i in range(3):
        f = np.arange(shape[i], dtype=np.float64) + TIE_NUDGE
        k = np.floor((f - t2v[i, 3]) / t2v[i, i] + 0.5).astype(np.int64)
        k[(k < 0) | (k >= grid_file[i])] = -1
        idx.append(k)
    return idx


def push_to_native(grid_file: np.ndarray, idx) -> np.ndarray:
    safe = [np.where(k < 0, 0, k) for k in idx]
    vol = grid_file[np.ix_(*safe)].astype(np.float32)
    covered = (idx[0] >= 0)[:, None, None] & (idx[1] >= 0)[None, :, None] & (idx[2] >= 0)[None, None, :]
    vol[~covered] = 0.0
    return vol


def model_to_grid(flat: torch.Tensor, grid_size, window_dims) -> torch.Tensor:
    """[N, C] in the model's (window-major) token order -> [Gd, Gh, Gw, C].

    The inverse of the flattening that extract_feat_LP.mask_pooled_global undoes
    with view(gd, md, gh, mh, gw, mw).permute(0, 2, 4, 1, 3, 5) (:274-277).
    """
    gd, gh, gw = grid_size
    md, mh, mw = window_dims
    c = flat.shape[-1]
    return flat.reshape(gd, gh, gw, md, mh, mw, c).permute(0, 3, 1, 4, 2, 5, 6).reshape(
        gd * md, gh * mh, gw * mw, c)


class Capture:
    """Keeps watched tensors alive with retain_grad (last fire wins)."""

    def __init__(self):
        self.tensors: dict[str, torch.Tensor] = {}
        self.scale: dict[str, int] = {}
        self.fires: dict[str, int] = {}
        self.handles = []

    def keep(self, name: str, tensor: torch.Tensor) -> None:
        self.fires[name] = self.fires.get(name, 0) + 1
        if tensor.requires_grad:
            tensor.retain_grad()
            self.tensors[name] = tensor


def available_layers(vision) -> list[str]:
    stages = list(vision.atlas_models)
    names = []
    for k in range(len(stages)):
        for j in range(k + 1):
            names += [f"s{k}.in.stage{j}.block{i}" for i in range(len(stages[j].blocks))]
        names.append(f"s{k}.out")
    return names + ["s0.final", "s1.stage0_end", "s2.stage0_end"]


def install(vision, layers: list[str], cap: Capture) -> None:
    stages = list(vision.atlas_models)
    last0 = stages[0].blocks[-1]
    for name in layers:
        if name.startswith("s") and ".in.stage" in name:
            k = int(name[1]); j = int(name.split("stage")[1].split(".")[0]); i = int(name.split("block")[1])
            module = stages[j].blocks[i].blocks[k - j].norm1_q
            cap.scale[name] = k
            cap.handles.append(module.register_forward_hook(
                lambda _m, _i, out, n=name: cap.keep(n, out)))
        elif name.endswith(".out"):
            cap.scale[name] = int(name[1])                 # captured from patch_tokens in forward
        elif name == "s0.final":
            cap.scale[name] = 0
            original = last0._aggregate_one2one_xattn

            def wrapped(S, out_scales, multiscale_layout=None, _orig=original):
                if S == 1:                                  # multimodal_msa.py:486-488
                    cap.keep("s0.final", out_scales[0])
                return _orig(S, out_scales, multiscale_layout)
            last0._aggregate_one2one_xattn = wrapped
        elif name in ("s1.stage0_end", "s2.stage0_end"):
            cap.scale[name] = int(name[1])

            def hook(_m, _i, out, n=name):
                out = list(out)
                k = int(n[1])
                out[k] = out[k] * 1.0          # identity, bit-exact in fp32: a fresh tensor
                cap.keep(n, out[k])            # whose grad is d logit / d(stage-1 input)
                return out
            cap.handles.append(last0.register_forward_hook(hook))
        else:
            raise ValueError(f"unknown layer {name!r}")


def resolve_layers(vision, spec: str) -> list[str]:
    names = available_layers(vision)
    layers = names if spec == "all" else [ALIASES.get(s.strip(), s.strip()) for s in spec.split(",") if s.strip()]
    unknown = sorted(set(layers) - set(names))
    if unknown:
        raise SystemExit(f"unknown layer(s) {unknown}; available: {names}")
    return layers


def geometry(vol_hwd, spacing_hwd, transform, team_output) -> dict:
    """Re-run the team's eval chain stage by stage (to read off the resampled
    shape and crop start) and check it reproduces ``team_output`` exactly."""
    from raidium.rd.models.pillar0.atlas_transform import _reorder_hwd_to_dhw

    stages = list(transform._cpu_transforms)
    names = tuple(type(s).__name__ for s in stages)
    if names != EVAL_STAGES:
        raise RuntimeError(f"eval chain is {names}, expected {EVAL_STAGES}")
    if any(getattr(s, "training", False) for s in stages):
        raise RuntimeError("an eval-chain stage is in training mode")
    context = {"current_spacing": _reorder_hwd_to_dhw(tuple(spacing_hwd))}
    out = vol_hwd
    for i, stage in enumerate(stages):
        out = stage(out, **context)
        if i == 0:
            prepared = out                      # team (d, h, w), pre-resample
        if i == 1:
            resampled = out                     # team (d, h, w) at 1.5 mm
        if i == 4:
            cube_hu = out                       # 192^3 HU cube
    if not torch.equal(out, team_output):
        raise AssertionError("stage-by-stage chain != the team's AtlasTransform output")
    resampled_shape = tuple(int(v) for v in resampled.shape)
    crop_target = tuple(int(v) for v in stages[4].target_shape)
    pad_value = float(stages[3].padding_value)
    starts = measure_crop_start(stages[2:5], resampled_shape, crop_target, pad_value)
    if not np.array_equal(slice_with_pad(resampled.numpy(), starts, crop_target, pad_value), cube_hu.numpy()):
        raise AssertionError("recorded crop start does not reproduce the team's 192^3 cube")
    return {"prepared": prepared, "prepared_shape": tuple(int(v) for v in prepared.shape),
            "resampled_shape": resampled_shape, "crop_start": starts, "crop_target": crop_target}


def grad_cams(cap: Capture, layers, layout) -> list[tuple[np.ndarray, np.ndarray]]:
    """Grad-CAM per layer on its own token grid, replicated onto the 32^3 grid
    (team d, h, w order). Returns [(ReLU map, signed map)]."""
    grids = [tuple(g * w for g, w in zip(*entry)) for entry in layout]
    out = []
    for name in layers:
        k = cap.scale[name]
        t = cap.tensors[name]
        a = t.detach().float().reshape(-1, t.shape[-1])
        g = t.grad.detach().float().reshape(a.shape)
        if a.shape[0] != int(np.prod(grids[k])):
            raise AssertionError(f"{name}: {a.shape[0]} tokens, expected {np.prod(grids[k])}")
        raw = (a @ g.mean(dim=0)).cpu()                            # [N_k], signed
        grid = model_to_grid(raw[:, None], *layout[k])[..., 0]     # team (d, h, w)
        for axis, f in enumerate(gz // gk for gz, gk in zip(grids[0], grids[k])):
            grid = grid.repeat_interleave(f, dim=axis)
        grid = grid.numpy().astype(np.float32)
        out.append((np.maximum(grid, 0), grid))
    return out


def save_outputs(out_dir, case, input_path, geom, layout, layers, cams, cap, logit, embedding) -> float:
    """Write <case>_gradcam.npz, <case>_gradcam_<layer>.nii.gz and <case>_coverage.nii.gz."""
    out_dir = Path(out_dir)
    img = nib.load(input_path)
    axis_map = file_axis_map(img.affine)
    # The axis map must turn PrepareVolume's output back into the file's own array exactly.
    if not np.array_equal(team_grid_to_file(geom["prepared"].numpy(), axis_map),
                          np.asarray(img.get_fdata(dtype=np.float32))):
        raise AssertionError("team <-> input-file axis map does not reproduce the input array")
    grid0 = tuple(g * w for g, w in zip(*layout[0]))
    pool = geom["crop_target"][0] // grid0[0]
    if any(c // g != pool for c, g in zip(geom["crop_target"], grid0)):
        raise RuntimeError(f"scale-0 grid {grid0} does not tile the crop {geom['crop_target']}")
    relu = [team_grid_to_file(c, axis_map) for c, _ in cams]
    signed = [team_grid_to_file(s, axis_map) for _, s in cams]
    shape = img.shape[:3]
    grid_file = tuple(grid0[t] for t, _ in axis_map)
    t2v = token_to_voxel(geom, axis_map, grid0, pool)
    idx = nearest_token_index(t2v, shape, grid_file)
    np.savez_compressed(
        out_dir / f"{case}_gradcam.npz",
        layers=np.array(layers), layer_scale=np.array([cap.scale[n] for n in layers]),
        gradcam=np.stack(relu), gradcam_signed=np.stack(signed),
        logit=float(logit), prob=1.0 / (1.0 + np.exp(-float(logit))), embedding=embedding,
        token_grid_shape=np.array(grid_file), token_to_voxel=t2v, token_affine=img.affine @ t2v,
        input_shape=np.array(shape), input_affine=img.affine,
        team_axis_of_file_axis=np.array([t for t, _ in axis_map]),
        team_axis_reversed=np.array([r for _, r in axis_map]),
        resampled_shape_team_dhw=np.array(geom["resampled_shape"]),
        crop_start_team_dhw=np.array(geom["crop_start"]),
    )

    def save(volume, path):
        out = nib.Nifti1Image(volume, img.affine)
        out.set_qform(img.affine, code=int(img.header["qform_code"]) or 1)
        out.set_sform(img.affine, code=int(img.header["sform_code"]) or 1)
        nib.save(out, str(path))

    save(push_to_native(np.ones(grid_file, np.float32), idx).astype(np.uint8), out_dir / f"{case}_coverage.nii.gz")
    for name, cam in zip(layers, relu):
        peak = float(cam.max())
        save(push_to_native(cam / peak if peak > 0 else cam, idx), out_dir / f"{case}_gradcam_{name}.nii.gz")
        if peak <= 0:
            print(f"  {name}: flat after ReLU")
    return float(np.prod([float((i >= 0).mean()) for i in idx]))


def check_fires(cap: Capture, layers) -> None:
    """Each watched tensor must have been seen the expected number of times in one forward."""
    for name in layers:
        want = 2 if ".in.stage" in name and int(name[1]) > int(name.split("stage")[1][0]) else 1
        if cap.fires.get(name, 0) != want:
            raise AssertionError(f"{name} fired {cap.fires.get(name, 0)} times, expected {want}")

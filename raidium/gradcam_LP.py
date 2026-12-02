#!/usr/bin/env python3
"""Magritte LP feature extraction — competition submission entrypoint.

GRAD-CAM VERSION: this file is extract_feat_LP.py with the minimal changes
needed to back-propagate the linear-probe logit (``diff extract_feat_LP.py
gradcam_LP.py``). The embedding is computed by the unchanged code path; the
probe, watched layers, Grad-CAM formula and native-grid mapping are in
gradcam_utils.py. Mask-dependent recipes (cls_roi / cls_bbox*) are not
supported. Outputs per case: <case>.h5 (y_hat, as before), <case>_gradcam.npz,
<case>_gradcam_<layer>.nii.gz and <case>_coverage.nii.gz.

Outputs one .h5 per volume in OUTPUT_DIR with a single key 'y_hat' containing
the recipe's feature vector.

The recipe used is per-disease (from magritte_disease_to_recipe.json):
  - DISEASE env var (or --disease arg) selects the recipe.
  - If MASKS_DIR is provided but DISEASE is not, the disease name is inferred
    from the basename of MASKS_DIR.
  - If neither is provided, the universal best single recipe is used:
    'queries_slot_47 + queries_pooled' (lungs slot — only meaningful for chest
    tasks; for non-chest, pass DISEASE explicitly).

Recipe components:
  cls                  : multi-scale max-pool concat (vanilla forward) — 576d
  queries_pooled       : mean over 200 organ-query cross-attentions × 3 scales — 576d
  queries_slot         : selected organ slot × 3 scales — 576d
  cls_roi              : mask-aware CLS (max-pool tokens overlapping mask) — 576d
  cls_bbox10/20        : volume cropped to mask 3D bbox + 10/20% padding,
                          resized to 192³, reforward CLS — 576d

Mask handling: when a recipe uses cls_roi or cls_bbox*, MASKS_DIR must contain
one mask per input case (same filename). Otherwise the volume's CLS is used as
a fallback for that component.
"""

from __future__ import annotations

import argparse
import json
import os
import warnings
from pathlib import Path
from typing import Optional

import h5py
import nibabel as nib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig, ListConfig, OmegaConf

# Vendored pillar0 + hub utils
from raidium.rd.models.pillar0 import (
    ApplyWindowing,
    AtlasTransform,
    Crop3D,
    MultiModalAtlas,
    Pad3D,
    PrepareVolume,
    RandomCrop3D,
    RandomIntensityShift,
    Resample3D,
    Rotation3D,
)
from raidium.rd.models.pillar0.multimodal_atlas import MultiModalAtlasConfig
from tqdm import tqdm

import gradcam_utils as G  # GRAD-CAM

warnings.filterwarnings("ignore")

DEFAULT_SLOT = 47  # lungs — fallback when no disease info; relevant for COVID/LUNA only

# Defaults when DISEASE is not provided (the official runner doesn't pass it).
# Chosen based on our LP ablations on val:
#  - Without mask: 12-component "kitchen-sink-lite" (cls + queries_pooled + 10 organ slots).
#    LP head picks the right slot per disease at training time. Mean over 4 non-ROI
#    AMOS = 0.7589; over COVID = 0.9844; over LUNA = 0.7050.
#  - With mask: lean cls + queries_pooled + cls_roi (1728d). Mean over 11 ROI = 0.7412.
DEFAULT_RECIPE_NO_MASK = (
    "cls+queries_pooled+queries_slot_2+queries_slot_4+queries_slot_20+queries_slot_29"
    "+queries_slot_44+queries_slot_46+queries_slot_47+queries_slot_48+queries_slot_60+queries_slot_84"
)
DEFAULT_RECIPE_WITH_MASK = "cls+queries_pooled+cls_roi"
# Universal slots used by the no-mask default recipe (organs covered by AMOS+COVID+LUNA).
DEFAULT_SLOTS = (2, 4, 20, 29, 44, 46, 47, 48, 60, 84)


# ---------------------------------------------------------------------------
# I/O — exact mirror of the development extractor
# ---------------------------------------------------------------------------


def load_volume_ras(nii_path: str) -> tuple[np.ndarray, tuple[float, float, float]]:
    nii = nib.load(nii_path)
    nii_ras = nii.as_reoriented(nib.io_orientation(nii.affine))
    # as_reoriented can return an array with negative strides (axis flips) which
    # torch.as_tensor refuses; force a contiguous copy.
    arr = np.ascontiguousarray(nii_ras.get_fdata(dtype=np.float32))
    return arr, tuple(float(x) for x in np.abs(nii_ras.header.get_zooms()[:3]))


def load_mask_ras(path: str) -> np.ndarray:
    nii = nib.load(path)
    arr = nii.as_reoriented(nib.io_orientation(nii.affine)).get_fdata(dtype=np.float32)
    return np.ascontiguousarray(arr)


# ---------------------------------------------------------------------------
# Model + organ-query reconstruction
# ---------------------------------------------------------------------------


class OrganQueryAttn(nn.Module):
    def __init__(self, num_queries: int, dim: int, num_heads: int = 1) -> None:
        super().__init__()
        self.queries = nn.Parameter(torch.zeros(num_queries, dim))
        self.ln_q = nn.LayerNorm(dim)
        self.ln_kv = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(dim, num_heads=num_heads, batch_first=True)

    def forward(self, patch_tokens_BND: torch.Tensor) -> torch.Tensor:
        bsz = patch_tokens_BND.shape[0]
        q = self.ln_q(self.queries).unsqueeze(0).expand(bsz, -1, -1)
        kv = self.ln_kv(patch_tokens_BND)
        out, _ = self.cross_attn(q, kv, kv, need_weights=False)
        return out


def split_state_dict(state_dict: dict) -> tuple[dict, dict]:
    vision_state: dict = {}
    queries_state: dict = {}
    if any(k.startswith("vision_model.vision_model.") for k in state_dict):
        prefix = "vision_model.vision_model."
    elif any(k.startswith("vision_model_wrapper.vision_model.") for k in state_dict):
        prefix = "vision_model_wrapper.vision_model."
    else:
        prefix = "vision_model."
    for k, v in state_dict.items():
        if k.startswith(prefix):
            vision_state[k[len(prefix) :]] = v
        elif "organ_query_attn_scales" in k:
            queries_state[k] = v
    return vision_state, queries_state


def build_organ_query_modules(
    queries_state: dict, num_scales: int = 3, num_queries: int = 200, dim: int = 192, num_heads: int = 1
) -> Optional[nn.ModuleList]:
    if not queries_state:
        return None
    modules = nn.ModuleList(
        [OrganQueryAttn(num_queries=num_queries, dim=dim, num_heads=num_heads) for _ in range(num_scales)]
    )
    for scale_idx in range(num_scales):
        sub = {}
        prefix = f"objectives.1.organ_query_attn_scales.{scale_idx}."
        for k, v in queries_state.items():
            if k.startswith(prefix):
                sub[k[len(prefix) :]] = v
        if not sub:
            return None
        modules[scale_idx].load_state_dict(sub, strict=True)
    return modules


def build_vision_model_from_config(config: DictConfig) -> MultiModalAtlas:
    vision_cfg = OmegaConf.to_container(config.model_module.vision_model, resolve=False)
    inner = vision_cfg["config"]
    inner.pop("_target_", None)
    inner.pop("_convert_", None)
    return MultiModalAtlas(MultiModalAtlasConfig(**inner))


def resolve_checkpoint_paths(model_path: str) -> tuple[Path, Path]:
    p = Path(model_path)
    if p.is_file() and p.suffix == ".ckpt":
        cfg = p.parent.parent / "config.yaml"
        if not cfg.exists():
            cfg = p.parent / "config.yaml"
        return cfg, p
    if p.is_dir():
        cfg = p / "config.yaml"
        # Look for ckpt directly in the dir (production layout) or in eval/ subdir (dev layout)
        ckpts = sorted(p.glob("*.ckpt"))
        if not ckpts and (p / "eval").is_dir():
            ckpts = sorted((p / "eval").glob("*.ckpt"))
        if not ckpts:
            raise FileNotFoundError(f"No .ckpt found under {p}")
        return cfg, ckpts[-1]
    raise FileNotFoundError(f"Cannot resolve model path: {model_path}")


# ---------------------------------------------------------------------------
# Transforms (build from the saved training config)
# ---------------------------------------------------------------------------


_TRANSFORM_CLS = {
    "PrepareVolume": PrepareVolume,
    "Resample3D": Resample3D,
    "Crop3D": Crop3D,
    "Pad3D": Pad3D,
    "RandomCrop3D": RandomCrop3D,
    "Rotation3D": Rotation3D,
    "RandomIntensityShift": RandomIntensityShift,
    "ApplyWindowing": ApplyWindowing,
}


def _instantiate_transform(t_cfg: dict, training: bool = False) -> object:
    target = t_cfg["_target_"].split(".")[-1]
    kwargs = {k: v for k, v in t_cfg.items() if k != "_target_"}
    kwargs = (
        OmegaConf.to_container(OmegaConf.create(kwargs), resolve=False)
        if isinstance(kwargs, (DictConfig, dict))
        else kwargs
    )
    kwargs = {k: (tuple(v) if isinstance(v, (list, ListConfig)) else v) for k, v in kwargs.items()}
    if target in {"RandomCrop3D", "Rotation3D", "RandomIntensityShift", "Crop3D"}:
        kwargs["training"] = training
    return _TRANSFORM_CLS[target](**kwargs)


def build_eval_transform(config: DictConfig) -> AtlasTransform:
    img_cfg = config.data_module.image_transform
    cpu = list(img_cfg.get("cpu_transforms", []) or [])
    gpu = list(OmegaConf.select(config, "model_module.gpu_transforms", default=[]) or [])
    instantiated = [_instantiate_transform(t, training=False) for t in (cpu + gpu)]
    return AtlasTransform(precomputed=False, depth_last=True, training=False, cpu_transforms=instantiated)


def build_mask_transform(config: DictConfig) -> AtlasTransform:
    img_cfg = config.data_module.image_transform
    cpu = list(img_cfg.get("cpu_transforms", []) or [])
    gpu = list(OmegaConf.select(config, "model_module.gpu_transforms", default=[]) or [])
    skip = {"ApplyWindowing", "RandomIntensityShift", "Rotation3D"}
    instantiated = [
        _instantiate_transform(t, training=False) for t in (cpu + gpu) if t["_target_"].split(".")[-1] not in skip
    ]
    return AtlasTransform(precomputed=False, depth_last=True, training=False, cpu_transforms=instantiated)


# ---------------------------------------------------------------------------
# Feature extraction primitives
# ---------------------------------------------------------------------------


# GRAD-CAM: @torch.no_grad() removed so the logit can be back-propagated
def forward_global(model: MultiModalAtlas, vol_BCDHW: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
    return model(vol_BCDHW, with_patch_tokens=True)


# GRAD-CAM: @torch.no_grad() removed so the logit can be back-propagated
def organ_pooled(
    organ_modules: nn.ModuleList, patch_tokens: list[torch.Tensor], slot_index: Optional[int]
) -> torch.Tensor:
    pooled = []
    for scale_idx, tokens in enumerate(patch_tokens):
        if scale_idx >= len(organ_modules):
            break
        out = organ_modules[scale_idx](tokens)
        pooled.append(out.mean(dim=1) if slot_index is None else out[:, slot_index, :])
    return torch.cat(pooled, dim=1)


def layout_per_scale(
    model: MultiModalAtlas, modality: str = "abdomen_ct"
) -> list[tuple[tuple[int, int, int], tuple[int, int, int]]]:
    layout = model._multiscale_layout_cache[modality]
    return [(tuple(int(x) for x in e["grid_size"]), tuple(int(x) for x in e["window_dims"])) for e in layout]


@torch.no_grad()
def mask_pooled_global(
    patch_tokens: list[torch.Tensor],
    layout: list[tuple[tuple[int, int, int], tuple[int, int, int]]],
    mask_DHW: torch.Tensor,
) -> torch.Tensor:
    pooled = []
    mask_BDHW = mask_DHW.unsqueeze(0).unsqueeze(0).float()
    for tokens, ((gd, gh, gw), (md, mh, mw)) in zip(patch_tokens, layout):
        Df, Hf, Wf = gd * md, gh * mh, gw * mw
        m = F.adaptive_max_pool3d(mask_BDHW, output_size=(Df, Hf, Wf)).squeeze(0).squeeze(0)
        m = m.view(gd, md, gh, mh, gw, mw).permute(0, 2, 4, 1, 3, 5).contiguous()
        m_flat = m.flatten().to(tokens.device).bool()
        if m_flat.shape[0] != tokens.shape[1]:
            raise RuntimeError(f"Mask token count {m_flat.shape[0]} != tokens {tokens.shape[1]}")
        sel = tokens[:, m_flat, :] if m_flat.any() else tokens
        pooled.append(sel.max(dim=1).values)
    return torch.cat(pooled, dim=1)


def bbox_crop_resize(
    vol_hwd: np.ndarray, mask_hwd: np.ndarray, padding_frac: float, target_size: int = 192
) -> Optional[torch.Tensor]:
    nz = np.where(mask_hwd > 0)
    if len(nz[0]) == 0:
        return None
    h_min, h_max = int(nz[0].min()), int(nz[0].max())
    w_min, w_max = int(nz[1].min()), int(nz[1].max())
    d_min, d_max = int(nz[2].min()), int(nz[2].max())
    H, W, D = vol_hwd.shape
    h_pad = int(round((h_max - h_min + 1) * padding_frac))
    w_pad = int(round((w_max - w_min + 1) * padding_frac))
    d_pad = int(round((d_max - d_min + 1) * padding_frac))
    h_lo, h_hi = max(0, h_min - h_pad), min(H, h_max + 1 + h_pad)
    w_lo, w_hi = max(0, w_min - w_pad), min(W, w_max + 1 + w_pad)
    d_lo, d_hi = max(0, d_min - d_pad), min(D, d_max + 1 + d_pad)
    crop = vol_hwd[h_lo:h_hi, w_lo:w_hi, d_lo:d_hi]
    t = torch.from_numpy(crop).float().unsqueeze(0).unsqueeze(0)
    return F.interpolate(t, size=(target_size,) * 3, mode="trilinear", align_corners=False).squeeze(0).squeeze(0)


# ---------------------------------------------------------------------------
# Recipe orchestration
# ---------------------------------------------------------------------------


def parse_recipe(spec: str) -> list[str]:
    return [c.strip() for c in spec.split("+") if c.strip()]


def recipe_uses_mask(recipe_components: list[str]) -> bool:
    return any(c == "cls_roi" or c.startswith("cls_bbox") for c in recipe_components)


def disease_from_masks_dir(masks_dir: Optional[str]) -> Optional[str]:
    if not masks_dir:
        return None
    return Path(masks_dir).name or None


def main() -> None:
    parser = argparse.ArgumentParser(description="Magritte feature extraction (competition submission)")
    parser.add_argument(
        "-i", "--input", dest="imgs_path", type=str, default=os.environ.get("INPUT_DIR", "/workspace/inputs")
    )
    parser.add_argument(
        "-o", "--output", dest="dest", type=str, default=os.environ.get("OUTPUT_DIR", "/workspace/outputs")
    )
    parser.add_argument("--masks_path", type=str, default=os.environ.get("MASKS_DIR") or None)
    parser.add_argument("--disease", type=str, default=os.environ.get("DISEASE") or None)
    parser.add_argument("--model_path", type=str, default=os.environ.get("MODEL_PATH", "/opt/app/model"))
    parser.add_argument("--num_classes", type=int, default=int(os.environ.get("NUM_CLASSES", "2")))
    parser.add_argument("--batch_size", type=int, default=int(os.environ.get("BATCH_SIZE", "1")))
    parser.add_argument(
        "--recipe_map", type=str, default=str(Path(__file__).parent / "magritte_disease_to_recipe.json")
    )
    parser.add_argument(
        "--recipe_override",
        type=str,
        default=os.environ.get("RECIPE_OVERRIDE") or None,
        help="Manually specify recipe spec, bypassing the lookup. Use with --slot.",
    )
    parser.add_argument(
        "--slot_override",
        type=int,
        default=None,
        help="Manually specify organ-query slot index when using --recipe_override.",
    )
    parser.add_argument(
        "--bbox_padding_override",
        type=float,
        default=None,
        help="Manually specify bbox padding fraction when using --recipe_override.",
    )
    # GRAD-CAM: the linear probe whose logit is explained, and the layers to watch
    parser.add_argument("--probe", type=str, default=os.environ.get("PROBE"), required=not os.environ.get("PROBE"))
    parser.add_argument("--layers", type=str, default=os.environ.get("LAYERS", G.DEFAULT_LAYER),
                        help="comma-separated, or 'all'; default s0.final (see gradcam_utils.py)")
    args = parser.parse_args()

    # Resolve disease and recipe
    recipe_map = json.loads(Path(args.recipe_map).read_text())
    disease = args.disease or disease_from_masks_dir(args.masks_path)
    # The official competition runner sets MASKS_DIR=/workspace/inputs/fg_masks (no disease
    # subdir), so disease auto-detection from path returns 'fg_masks' — treat that as no info.
    if disease == "fg_masks":
        disease = None
    if args.recipe_override:
        recipe_spec = args.recipe_override
        slot = args.slot_override if args.slot_override is not None else DEFAULT_SLOT
        bbox_padding = args.bbox_padding_override if args.bbox_padding_override is not None else 0.10
    elif disease and disease in recipe_map and isinstance(recipe_map[disease], dict):
        entry = recipe_map[disease]
        recipe_spec = entry["recipe"]
        slot = int(entry.get("slot", DEFAULT_SLOT))
        bbox_padding = float(entry.get("bbox_padding", 0.10))
    else:
        # No DISEASE info: pick a robust universal recipe based on mask presence.
        # The LP head trained per-disease will weight the right components.
        recipe_spec = DEFAULT_RECIPE_WITH_MASK if args.masks_path else DEFAULT_RECIPE_NO_MASK
        slot = DEFAULT_SLOT  # unused since the default recipes don't use single-slot queries
        bbox_padding = 0.10
        if disease:
            print(f"WARNING: disease '{disease}' not in recipe map; using default " f"'{recipe_spec}'")
    components = parse_recipe(recipe_spec)
    print(f"Disease: {disease or '(unspecified)'}  Recipe: {recipe_spec}  Slot: {slot}  BBox-pad: {bbox_padding:.2f}")
    print(f"Components: {components}")

    # Load model
    config_path, ckpt_path = resolve_checkpoint_paths(args.model_path)
    print(f"Loading config from {config_path}")
    print(f"Loading ckpt   from {ckpt_path}")
    config = OmegaConf.load(config_path)
    state = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    vision_state, queries_state = split_state_dict(state)

    model = build_vision_model_from_config(config)
    res = model.load_state_dict(vision_state, strict=False)
    if res.missing_keys or res.unexpected_keys:
        print(f"  vision-model missing={len(res.missing_keys)} unexpected={len(res.unexpected_keys)}")

    organ_modules = None
    if any(c == "queries_pooled" or c == "queries_slot" or c.startswith("queries_slot_") for c in components):
        organ_modules = build_organ_query_modules(queries_state)
        if organ_modules is None:
            raise RuntimeError("Recipe needs organ queries but checkpoint has none.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval().to(device)
    if organ_modules is not None:
        organ_modules.eval().to(device)

    # GRAD-CAM: frozen model, probe, watched layers
    for p in list(model.parameters()) + (list(organ_modules.parameters()) if organ_modules is not None else []):
        p.requires_grad_(False)
    probe = G.load_probe(args.probe, device)
    layers = G.resolve_layers(model, args.layers)
    cap = G.Capture()
    G.install(model, layers, cap)
    print(f"Grad-CAM layers: {layers}")

    transform = build_eval_transform(config)
    mask_transform = build_mask_transform(config)
    bbox_prepare = PrepareVolume(depth_last=True, flip_depth=True)
    bbox_windowing = ApplyWindowing()
    layout = layout_per_scale(model, modality="abdomen_ct")

    needs_mask = recipe_uses_mask(components)
    if needs_mask:  # GRAD-CAM
        raise NotImplementedError(f"recipe '{recipe_spec}' needs a mask (cls_roi / cls_bbox*); not supported")
    if needs_mask and not args.masks_path:
        print(
            f"WARNING: recipe '{recipe_spec}' uses mask features (cls_roi/cls_bbox*) but --masks_path is not set. "
            f"Mask-dependent components will fall back to global cls."
        )

    os.makedirs(args.dest, exist_ok=True)
    supported = (".nii.gz", ".nii", ".nrrd", ".mha")
    imgs = sorted(f for f in os.listdir(args.imgs_path) if any(f.endswith(e) for e in supported))
    if args.masks_path and needs_mask:
        missing = [f for f in imgs if not os.path.exists(os.path.join(args.masks_path, f))]
        if missing:
            raise FileNotFoundError(
                f"--masks_path provided but {len(missing)} input(s) lack a corresponding mask. First: {missing[0]}"
            )
    print(f"Found {len(imgs)} images. Output -> {args.dest}")

    for img_file in tqdm(imgs, desc="Magritte"):
        img_id = img_file[: -len(".nii.gz")] if img_file.endswith(".nii.gz") else os.path.splitext(img_file)[0]
        vol_hwd, spacing_hwd = load_volume_ras(os.path.join(args.imgs_path, img_file))

        # Volume forward (always; needed for cls / queries / cls_roi)
        vol_dhw = transform(vol_hwd, metadata={"resolution": spacing_hwd})
        vol_BCDHW = (vol_dhw.unsqueeze(0) if vol_dhw.dim() == 4 else vol_dhw).to(device).float()
        vol_BCDHW.requires_grad_(True)  # GRAD-CAM: the input is the only autograd leaf
        geom = G.geometry(vol_hwd, spacing_hwd, transform, vol_dhw)  # GRAD-CAM: crop start etc.
        cap.tensors.clear(); cap.fires.clear()  # GRAD-CAM
        global_feat, patch_tokens = forward_global(model, vol_BCDHW)
        for name in layers:  # GRAD-CAM: s<k>.out = the pooled token tensors
            if name.endswith(".out"):
                cap.keep(name, patch_tokens[int(name[1])])

        # Mask processing (needed only for cls_roi / cls_bbox*)
        mask_DHW: Optional[torch.Tensor] = None
        m_ras: Optional[np.ndarray] = None
        if needs_mask and args.masks_path:
            m_ras = load_mask_ras(os.path.join(args.masks_path, img_file))
            mt_out = mask_transform(m_ras, metadata={"resolution": spacing_hwd})
            if mt_out.dim() == 4:
                mt_out = mt_out.squeeze(0)
            m_t = (mt_out > 0).to(torch.uint8)
            if m_t.any():
                mask_DHW = m_t.float().to(device)

        # Build the recipe feature
        feats: list[torch.Tensor] = []
        for comp in components:
            if comp == "cls":
                feats.append(global_feat)
            elif comp == "queries_pooled":
                feats.append(organ_pooled(organ_modules, patch_tokens, slot_index=None))
            elif comp == "queries_slot":
                feats.append(organ_pooled(organ_modules, patch_tokens, slot_index=slot))
            elif comp.startswith("queries_slot_"):
                idx = int(comp[len("queries_slot_") :])
                feats.append(organ_pooled(organ_modules, patch_tokens, slot_index=idx))
            elif comp == "cls_roi":
                if mask_DHW is None:
                    feats.append(global_feat)  # fallback
                else:
                    feats.append(mask_pooled_global(patch_tokens, layout, mask_DHW))
            elif comp.startswith("cls_bbox"):
                pct = int(comp.replace("cls_bbox", ""))
                if m_ras is None:
                    feats.append(global_feat)
                else:
                    pf = pct / 100.0 if pct != int(round(bbox_padding * 100)) else bbox_padding
                    bbox_vol = bbox_crop_resize(vol_hwd, m_ras, padding_frac=pf, target_size=192)
                    if bbox_vol is None:
                        feats.append(global_feat)
                    else:
                        v_dhw = bbox_prepare(bbox_vol)
                        v_w = bbox_windowing(v_dhw)
                        v_BCDHW = (v_w.unsqueeze(0) if v_w.dim() == 4 else v_w).to(device).float()
                        bbox_feat, _ = forward_global(model, v_BCDHW)
                        feats.append(bbox_feat)
            else:
                raise ValueError(f"Unknown recipe component: {comp!r}")

        embedding = torch.cat(feats, dim=1).squeeze(0)  # GRAD-CAM: .cpu().float().numpy() moved below
        # GRAD-CAM: logit of the probe on this embedding, backward, Grad-CAM per layer
        logit = G.probe_logit(probe, embedding)
        logit.backward()
        G.check_fires(cap, layers)
        embedding = embedding.detach().cpu().float().numpy()
        cams = G.grad_cams(cap, layers, layout)
        coverage = G.save_outputs(args.dest, img_id, os.path.join(args.imgs_path, img_file), geom, layout,
                                  layers, cams, cap, logit.item(), embedding)
        print(f"{img_id}: logit={logit.item():.6f} layers={layers} coverage={coverage:.4f}")
        with h5py.File(os.path.join(args.dest, f"{img_id}.h5"), "w") as hf:
            hf.create_dataset("y_hat", data=embedding)

    print(f"Done. Processed {len(imgs)} volumes -> {args.dest}")


if __name__ == "__main__":
    main()

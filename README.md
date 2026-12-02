# CVPR26 3D CT Foundation Model Competition: Grad-CAM of the linear probes

This repository holds the Grad-CAM code behind the heat-map figures of our
analysis of the CVPR26 3D CT foundation-model competition. Each model folder is
**that team's own code tree**, as submitted, with the Grad-CAM scripts added
**beside the team's `extract_feat_LP`**. Nothing else in the tree is changed.
Docker is not needed: each script runs in the Python environment of that
team's submission.

| folder | source of the code tree | Grad-CAM files are in | default layer (figure column) | token grid |
|---|---|---|---|---|
| [`colipri/`](colipri/) | git submodule: [kmin940/colipri_CVPR26CTFM](https://github.com/kmin940/colipri_CVPR26CTFM), branch `gradcam` (COLIPRI, `colipri_lp`) | [`colipri/documentation/COLIPRI_CVPR26CTFM/`](colipri/documentation/COLIPRI_CVPR26CTFM/) | `final_out` ("COLIPRI out") | 24³ tokens, 16 mm, of a 2 mm 192³ crop |
| [`raidium/`](raidium/) | the submission image's `/opt/app` (Raidium / Magritte, `raidium_alldata_lp`) | [`raidium/`](raidium/) | `s0.final` ("Raidium x0_final") | 32³ scale-0 tokens of a 192³ crop |
| [`flexict/`](flexict/) | the submission image's `/workspace/FlexiCT` (FlexiCT-VLM, `flexict_alldata_lp`) | [`flexict/downstream/cvpr26_3dctfm/`](flexict/downstream/cvpr26_3dctfm/) | `block15` ("FlexiCT in") | usually 12×24×24 tokens, 16 mm |

Model weights are not included (the image's `model/*.ckpt` and
`checkpoints/*.pth`, and COLIPRI's LFS `model.safetensors`).

`colipri/` is a git submodule, so clone with `--recursive`:

```bash
git clone --recursive https://github.com/kmin940/CVPR26-3DCTFMCompetition_GradCAM
# already cloned without it:  git submodule update --init
```

In each of those directories the Grad-CAM addition is:

| file | what it is |
|---|---|
| `gradcam_LP.py` | your `extract_feat_LP.py` (FlexiCT: `extract_features_lp.py`) with a small Grad-CAM diff, about 50 lines, each marked `# GRAD-CAM`. Preprocessing, model loading, pooling and the embedding are your unchanged code |
| `gradcam_LP.sh` | your `extract_feat_LP.sh`, with `PROBE` / `LAYERS` added and `gradcam_LP.py` called (3 to 6 lines) |
| `gradcam_utils.py` | the probe, the hooks, the Grad-CAM formula and the mapping back to the input grid. None of it changes the model's computation |
| `GRADCAM.md` | five bullets: what is explained, which layer, the Grad-CAM step, the mapping back onto the input, and how to run it. Each bullet links to the lines of code it describes |

So a team can review its Grad-CAM by reading two diffs, against files it
already knows:

```bash
cd colipri/documentation/COLIPRI_CVPR26CTFM     # or raidium/, or flexict/downstream/cvpr26_3dctfm/
diff extract_feat_LP.py gradcam_LP.py           # FlexiCT: diff extract_features_lp.py gradcam_LP.py
diff extract_feat_LP.sh gradcam_LP.sh
```

Every other layer of the model is available through `--layers` (e.g.
`block15,final_out` for COLIPRI and FlexiCT gives both "in" and "out").

**To the model authors:** please check in particular the layer we chose, the
pooling and precision, and where each token is placed on your input. Each
`GRADCAM.md` links to the code for these. Corrections are very welcome, as an
issue or a pull request.

## What is explained

None of these encoders has a classification head. The challenge scored each
one through a **linear probe** trained on its frozen, pooled feature vector. So
every map here explains the probe's logit for one target:

```
x      = the team's own preprocessing of the CT                 (their code)
emb    = the team's own pooled feature, exactly as submitted    (their code)
logit  = w · norm(emb) + b                                      (the trained probe)
```

The model parameters are frozen and the input volume is the only autograd
leaf. One `logit.backward()` is run. For a watched layer with patch-token
activations `A` [N tokens, C channels] and gradients `g = ∂logit/∂A`:

```
CAM = ReLU( A · mean_n(g) )          (Selvaraju et al., Grad-CAM)
```

Prefix tokens (CLS and registers) are left out of the map. The signed map from
before the ReLU is saved too, so a blank map can be told apart from a bug.

Preprocessing, model loading and pooling are the team's own code: the extractor in
its own code tree, plus the team's installed packages (`colipri`, the vendored
`raidium` package, the FlexiCT repo). Model weights are not included. The only
other dependencies are `torch`, `numpy`, and `nibabel` or `SimpleITK`, whichever
the team's extractor already uses.

### Layer names

- **`blockK`** (COLIPRI, FlexiCT) is the output of `blocks[K].norm1`, the
  LayerNorm'd **input** of block K. This is the usual ViT Grad-CAM site.
  `block15` is therefore the input of the last block. Our figures label it
  "in".
- **`final_out`** (COLIPRI, FlexiCT) is the output of the encoder's final norm
  (`eva.norm` in COLIPRI, `vision_model.norm` in FlexiCT). This is the token
  tensor the submission actually pools, i.e. the **output** of the last layer.
  Our figures label it "out".
- **`s0.final`** (Raidium; alias `x0_final`, the figure's name) is the scale-0 token tensor after the last scale-0
  block. Its gradient covers the scale-0 readout and the path through the
  coarser scales. See [`raidium/GRADCAM.md`](raidium/GRADCAM.md).

## Usage

Run `gradcam_LP.sh` from the directory it sits in (beside `extract_feat_LP.sh`), in that team's Python environment.
It takes the same environment variables as `extract_feat_LP.sh` (`INPUT_DIR`,
`OUTPUT_DIR`, the model or checkpoint path, ...), plus `PROBE` and an optional
`LAYERS`:

```bash
PROBE=/probes/best_val_loss_XXX.pth INPUT_DIR=/data/cts OUTPUT_DIR=./out sh gradcam_LP.sh
```

`gradcam_LP.py` takes the extractor's own flags, plus `--probe` and `--layers`.
`y_hat` is still written as `<case>.h5`. See each `GRADCAM.md` for the exact command.

The probe checkpoint is a PyTorch dict with
`state_dict = {'clfs.<name>.weight': [1, C], 'clfs.<name>.bias': [1]}` and a
`norm` field (`raw`, `l2`, `std` or `ln`). This is the format the challenge's
linear-probe code writes. **Probe weights and CT data are not included here.**

### Outputs

The output folder gets the following files. Array names inside the `.npz`
differ slightly between models; see `save_outputs` in each `gradcam_utils.py`.

| file | content |
|---|---|
| `<case>_gradcam.npz` | per layer: the token-grid map after the ReLU (not normalised) and the signed map before it; also `logit`, `prob`, the token-grid shape and the token → input-voxel mapping |
| `<case>_gradcam_<layer>.nii.gz` | the map on the **input's own grid and affine**, nearest token (no interpolation), divided by the map's 3-D maximum, and 0 outside the model's field of view |
| `<case>_coverage.nii.gz` | 1 where the input voxel was seen by the model, i.e. inside its crop |

The native-grid maps are nearest-neighbour on purpose. A token cell is the
resolution limit of the explanation, and smoothing across it would draw
detail the model never computed. Voxels outside the model's crop are left
uncovered and are never filled from the nearest edge token.

**Token-boundary ties.** When the native spacing and the token size are
commensurate (e.g. 3 mm slices), some voxel centres lie exactly on the
boundary between two tokens. All three scripts use one rule: such a voxel goes
to the token on the higher input-index side. In practice the input index is
nudged by 1e-4 voxel before rounding, so the rule decides and float noise does
not.

## Verification

We ran each code tree on its own (mounted read-only), in the team's own Python
environment (the one its `extract_feat_LP` was verified in). The test
scan was from the CT-RATE hidden test set, with the cardiomegaly probe, and we
compared each script with the dumps our internal (non-public) pipeline drew
the manuscript figure from. The figure columns are Raidium x0_final, COLIPRI
out and FlexiCT in:

| model (layer) | logit | token-grid map peak | native-grid map | coverage |
|---|---|---|---|---|
| Raidium (`s0.final`) | identical (5.369486) | rel. diff 5e-7 | ≤ 1e-6 everywhere | identical |
| COLIPRI (`final_out`) | identical (5.126339) | identical | ≤ 8e-6, except 1 tie slice | identical |
| FlexiCT (`block15`) | identical (4.408771) | identical | identical, except 2 tie slices | identical |

The table holds for this repository's layout: each script was run from its
place beside the team's `extract_feat_LP`, in the team's code tree mounted
read-only, and the figure redrawn from these outputs matches the manuscript
panels (token grids identical to ≤ 1.1e-6 of the peak).

"Tie slices" are axial slices whose centres lie exactly on a token boundary
(token coordinates 12.5 for COLIPRI; 3.5 and 8.5 for FlexiCT). There, the
scripts follow the tie rule above and take the next token, while our internal
pipeline's choice came from float rounding. Each slice is a one-token shift on
that slice alone.

An earlier check, on an autoPET scan with a lymphoma probe, covered every
layer of each model. The token-grid maps agreed to ≤ 1e-5 (Raidium), ≤ 2e-6
(COLIPRI) and ≤ 0.06 % from block 7 onwards (FlexiCT) of each map's peak.

FlexiCT is not bit-reproducible run to run on GPU, because its RoPE tables
are bf16. Two runs of the same script differ by up to about 5 % of the peak at
`block0` and about 0.7 % at `block1`, and by ≤ 0.01 % from block 8 onwards.
Read FlexiCT's early-block maps as noisy.

Not verified yet: the ROI and mask modes (`--masks_path` / `--masks-dir`), probe
normalisations other than `raw`, and CPU execution.

## Caveats on reading the maps

- **Pooling makes gradients sparse.** COLIPRI's feature is a channel-wise
  max over tokens, and part of Raidium's is too. So `∂logit/∂A` is non-zero on
  at most C tokens at the last layer, and the token-mean channel weight is a
  heuristic there.
- **Grad-CAM's channel weight averages the gradient over all tokens.** That
  assumes channels are spatially stationary, which is weaker for a ViT than for
  a CNN.
- **Precision.** The Grad-CAM pass runs in fp32 for all three models. FlexiCT's
  submission ran under fp16 autocast, so its Grad-CAM logit differs slightly
  from the submitted feature's logit. The script reports both.

## License

Each folder keeps its authors' license:

- `colipri/`: MIT ([`colipri/LICENSE`](https://github.com/kmin940/colipri_CVPR26CTFM/blob/gradcam/LICENSE)).
- `flexict/`: MIT ([`flexict/LICENSE`](flexict/LICENSE)).
- `raidium/` (Jolia): **Research-Only RAIL-M** ([`raidium/LICENSE.md`](raidium/LICENSE.md)), as
  published with Jolia at <https://huggingface.co/raidium/Jolia>. Use of this folder, including
  our Grad-CAM files in it, is for academic or research purposes only and is subject to the
  use-based restrictions in Attachment A of that license, which apply to anyone who receives it.
  Our changes are in the added files `gradcam_LP.py`, `gradcam_LP.sh`, `gradcam_utils.py` and
  `GRADCAM.md`; every other file in `raidium/` is unmodified.

Not for clinical use.

## References

The three models, as cited by their authors:

- **COLIPRI** ([`colipri/`](colipri/)): T. Wald, I. E. Hamamci, Y. Gao, et al.
  *Comprehensive language-image pre-training for 3D medical image understanding.*
  arXiv:2510.15042, 2026. <https://arxiv.org/abs/2510.15042>.
  Weights: <https://huggingface.co/microsoft/colipri>. Code: <https://github.com/kmin940/colipri_CVPR26CTFM>.
- **Jolia** (Raidium; [`raidium/`](raidium/)): J. Khlaut, C. Corbière, B. Callard, et al.
  *Jolia: Concept-Level Vision-Language Alignment for 3D CT Contrastive Learning.*
  arXiv:2606.24570, 2026. <https://arxiv.org/abs/2606.24570>.
  Weights: <https://huggingface.co/raidium/Jolia> (Research-Only RAIL-M license).
- **FlexiCT** ([`flexict/`](flexict/)): Y. Li, Y. Gao, H. Dong, et al.
  *Universal CT Representations from Anatomy to Disease Phenotype through Agglomerative Pretraining.*
  arXiv:2605.21906, 2026. <https://arxiv.org/abs/2605.21906>.
  Weights: <https://huggingface.co/ricklisz123/FlexiCT>.

Grad-CAM: R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh, D. Batra.
*Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.* ICCV 2017.

```bibtex
@misc{wald2026_colipri,
  title={Comprehensive language-image pre-training for 3D medical image understanding},
  author={Tassilo Wald and Ibrahim Ethem Hamamci and Yuan Gao and Sam Bond-Taylor and Harshita Sharma and Maximilian Ilse and Cynthia Lo and Olesya Melnichenko and Anton Schwaighofer and Noel C. F. Codella and Maria Teodora Wetscherek and Klaus H. Maier-Hein and Panagiotis Korfiatis and Valentina Salvatelli and Javier Alvarez-Valle and P{\'e}rez-Garc{\'i}a},
  year={2026},
  eprint={2510.15042},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2510.15042},
}

@misc{khlaut2026jolia,
  title={Jolia: Concept-Level Vision-Language Alignment for 3D CT Contrastive Learning},
  author={Julien Khlaut and Charles Corbi{\`e}re and Baptiste Callard and Amaury Prat and Leo Butsanets and Antoine Saporta and Th{\'e}o Danielou and Leo Machado and Korentin Le Floch and Tom Boeken and Pierre Manceron and Corentin Dancette},
  year={2026},
  eprint={2606.24570},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2606.24570},
}

@article{li2026universal,
  title={Universal CT Representations from Anatomy to Disease Phenotype through Agglomerative Pretraining},
  author={Li, Yuheng and Gao, Yuan and Dong, Haoyu and Lai, Yuxiang and Wang, Shansong and Safari, Mojtaba and Baciak, James E and Yang, Xiaofeng},
  journal={arXiv preprint arXiv:2605.21906},
  year={2026}
}

@inproceedings{selvaraju2017gradcam,
  title={Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization},
  author={Selvaraju, Ramprasaath R. and Cogswell, Michael and Das, Abhishek and Vedantam, Ramakrishna and Parikh, Devi and Batra, Dhruv},
  booktitle={Proceedings of the IEEE International Conference on Computer Vision (ICCV)},
  year={2017}
}
```

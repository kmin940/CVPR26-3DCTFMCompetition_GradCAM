# FlexiCT-VLM: Grad-CAM of the challenge linear probe

Every change is marked `# GRAD-CAM`. gradcam_LP.py adapted from extract_features_lp.py.

- **Logit:** the logit `w · emb + b` of the linear probe, applied at [L239-L241](gradcam_LP.py#L239-L241). Only `--model flexict-vlm` is supported, because that is the submitted model.
- **Layer:** `block15` is `vision_model.blocks[15].norm1`, the input of the last block ("FlexiCT in"). The CLS and register tokens are dropped from the map. See [L152-L165](gradcam_LP.py#L152-L165) and [`patch_rows`](gradcam_utils.py#L101).
  - `norm1` is an `nn.LayerNorm` in a pre-norm block, so `A` is LN of the residual stream after block 14, and it only feeds block 15's attention. It is defined at [block.py L43](../../flexi_ct/layers/block.py#L43) and applied at [L193](../../flexi_ct/layers/block.py#L193), the eval path.
- **Grad-CAM:** the input is the only autograd leaf.  The script runs one `logit.backward()`, and the map is `ReLU(A · mean_tokens(dlogit/dA))`. See [L212-L252](gradcam_LP.py#L212-L252) and [`grad_cam`](gradcam_utils.py#L95).


# Raidium / Magritte: Grad-CAM of the challenge linear probe

Every change is marked `# GRAD-CAM`. gradcam_LP.py adapted from extract_features_lp.py.

- **Logit:** the logit `w · emb + b` of the linear probe, computed on your unchanged recipe embedding ([L526-L529](gradcam_LP.py#L526-L529)). With no `DISEASE` set, that is `DEFAULT_RECIPE_NO_MASK`, 6912-d ([L81](gradcam_LP.py#L81)). 
- **Layer:** `s0.final` (alias `x0_final`) is the 32³ scale-0 token tensor after stage 0's last block. Its gradient covers the scale-0 readout and the path through scales 1 and 2. `--layers all` lists the others. See [`DEFAULT_LAYER`](gradcam_utils.py#L55), [`install`](gradcam_utils.py#L232) and [L429-L436](gradcam_LP.py#L429-L436).
- **Grad-CAM:** the 11-channel input is the only autograd leaf, and the script runs one `logit.backward()`. The map is `ReLU(A · mean_tokens(dlogit/dA))`. See [L471-L477](gradcam_LP.py#L471-L477) and [`grad_cams`](gradcam_utils.py#L309).

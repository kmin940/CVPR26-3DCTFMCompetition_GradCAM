FROM pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/workspace/FlexiCT \
    INPUT_DIR=/workspace/inputs \
    OUTPUT_DIR=/workspace/outputs

WORKDIR /workspace/FlexiCT

RUN python -m pip install --upgrade pip && \
    python -m pip install --no-cache-dir \
      numpy==2.3.2 \
      SimpleITK==2.5.2 \
      h5py==3.14.0 \
      tqdm==4.67.1

COPY flexi_ct ./flexi_ct
COPY downstream/__init__.py ./downstream/__init__.py
COPY downstream/cvpr26_3dctfm ./downstream/cvpr26_3dctfm
COPY LICENSE readme.md ./

RUN chmod +x /workspace/FlexiCT/downstream/cvpr26_3dctfm/extract_feat_LP.sh

ENTRYPOINT ["bash", "/workspace/FlexiCT/downstream/cvpr26_3dctfm/extract_feat_LP.sh"]


# TLX image for Muse Spark Open on MI350X / MI355X: the SGLang ROCm nightly of 2026-12-03 with
# (1) Triton replaced by the TLX build of facebookexperimental/triton and (2) SGLang at this branch.
# Build from the repository root:
#   docker build -f benchmark/muse_fbtriton_tlx/Dockerfile -t muse-fbtriton-tlx .
ARG BASE=docker.io/lmsysorg/sglang-rocm@sha256:2648b731edd8c2228d4eb636b251fb0dd1fb0124ef817e37f5a9377966cbec58
FROM ${BASE}
# main of 2026-12-10: includes tlx.ops.tpmoe_mxfp4, mm_all_reduce_norm_residual_norm and muse_decode_monokernel
ARG TRITON_REF=6f4f919e0ea018c2f351f4009095ca3cc73d2d8f
RUN pip uninstall -y triton triton-rocm pytorch-triton-rocm; \
    pip install setuptools wheel "cmake>=3.20,<4.0" "ninja>=1.11.1" nanobind==2.10.2 lit pybind11
RUN git clone https://github.com/facebookexperimental/triton.git /opt/triton && \
    git -C /opt/triton checkout ${TRITON_REF} && cd /opt/triton && \
    TRITON_WHEEL_NAME=fbtriton TRITON_BUILD_PROTON=OFF MAX_JOBS=64 \
    pip wheel . --no-build-isolation --no-deps -w /opt/wheels && \
    pip install --no-deps /opt/wheels/fbtriton-*.whl
# This branch's SGLang replaces the image's copy (the image's commit is this branch's base).
COPY python /sgl-workspace/sglang/python
RUN python3 -c 'import torch, triton, triton.tlx.ops, sglang.srt.rocm_muse_spark.tlx_ops as t; print(triton.__version__, t.tlx_ops() is not None)'

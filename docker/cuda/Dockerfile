# Build from the repository root:
# docker build --target dev -f docker/cuda/Dockerfile -t megatron-lm-fl:cuda-dev .
# docker build --target test -f docker/cuda/Dockerfile -t megatron-lm-fl:cuda-test .
ARG BUILD_BASE_IMAGE=harbor.baai.ac.cn/flagos-dev/transformer-engine-fl:v2.17.0-cuda-ci-20261201

# ---------------- base stage ----------------
# Keep the runtime's Torch, CUDA, TransformerEngine and Triton installations.
FROM ${BUILD_BASE_IMAGE} AS base

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

ARG PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
ARG TORCH_CUDA_ARCH_LIST=8.0
ARG MAX_JOBS=48
ARG APEX_REF=4db540366dd9e3c1545825550685f630e3efbe01

# Megatron runtime dependencies added on top of the TE-FL image.
# Preserve the runtime's import paths while giving /opt/triton precedence.
# mamba-ssm must not resolve its dependencies again: that pulled CUDA 12
# CUTLASS libraries into the CUDA 13 runtime during the initial investigation.
RUN export PYTHONPATH="/opt/triton${PYTHONPATH:+:${PYTHONPATH}}" \
 && python3 -m pip install --no-cache-dir \
      omegaconf==2.4.0 wrapt==2.5.2 fastapi==0.165.1 flash-linear-attention==0.5.2 \
 && python3 -m pip install --no-cache-dir --no-build-isolation flash-attn==2.8.3.post2 \
 && python3 -m pip install --no-cache-dir nvidia-cutlass-dsl-libs-cu13==4.9.0 \
 && python3 -m pip install --no-cache-dir --no-build-isolation causal-conv1d==1.7.0 \
 && python3 -m pip install --no-cache-dir --no-deps --no-build-isolation mamba-ssm==2.3.2.post1

# Apex supplies gradient accumulation fusion and local-spec FusedLayerNorm.
# Use the upstream build checks unchanged. BUILD_BASE_IMAGE must provide a
# CUDA compiler compatible with its Torch build; do not bypass version checks.
RUN export PYTHONPATH="/opt/triton${PYTHONPATH:+:${PYTHONPATH}}" \
 && python3 -m pip install --no-cache-dir --no-deps --no-build-isolation \
      --config-settings "--build-option=--cpp_ext" \
      --config-settings "--build-option=--cuda_ext" \
      "git+https://github.com/NVIDIA/apex.git@${APEX_REF}"

RUN python3 -c 'import torch; import fused_weight_gradient_mlp_cuda' \
 && python3 -c 'from apex.normalization.fused_layer_norm import FusedLayerNormAffineFunction' \
 && python3 -c 'import omegaconf, wrapt, fastapi; import fla' \
 && python3 -c 'import flash_attn, causal_conv1d, mamba_ssm'

# ---------------- dev stage ----------------
# CI and development tools belong here, not in the shared runtime layer.
FROM base AS dev

ARG PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple

RUN export PYTHONPATH="/opt/triton${PYTHONPATH:+:${PYTHONPATH}}" \
 && python3 -m pip install --no-cache-dir \
      pytest pytest-mock pytest-xdist pytest-cov pytest-timeout pytest-json-report \
      coverage ruff pre-commit

WORKDIR /workspace

# ---------------- test stage ----------------
# Minimal runtime for smoke/SVT execution, without the dev-stage tools.
FROM base AS test

WORKDIR /workspace

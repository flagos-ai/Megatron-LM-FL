#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/set_env_common.sh"

# Keep CUDA CI aligned with NVIDIA Transformer Engine semantics. TE-FL defaults
# to FlagOS-first dispatch, so set the preference explicitly instead of relying
# on the container's inherited environment.
ci_export_env TE_FL_PREFER vendor

validate_cuda_capacity() {
  local device_count
  device_count=$(python3 -c \
    "import torch; print(torch.cuda.device_count() if torch.cuda.is_available() else 0)")
  ci_validate_device_capacity "$device_count"
}

# Both source dependencies share the 30-minute setup budget. Bound the Git
# transfers separately from pip so a stalled fetch can retry on a clean tree.
install_cuda_git_dependency() {
  local repo="$1" ref="$2"
  shift 2
  local attempt download_root
  # Do not set http.proxy here: an empty value (NVRX_GIT_PROXY is unset in
  # CI) overrides the HTTPS_PROXY/HTTP_PROXY the runner exports. Let git use
  # the proxy from the environment.
  local -a git_args=(-c http.version=HTTP/1.1)
  if ! command -v timeout >/dev/null 2>&1; then
    echo "::error::GNU timeout is required to download $repo" >&2
    return 1
  fi

  for attempt in 1 2 3; do
    download_root=$(mktemp -d /tmp/megatron-cuda-dep.XXXXXX)
    echo "Downloading $repo@$ref: attempt $attempt/3"
    if timeout --kill-after=10s 120s git "${git_args[@]}" clone \
        --depth 1 --single-branch --branch "$ref" \
        "https://github.com/$repo.git" "$download_root/source"; then
      python3 -m pip install --no-cache-dir "$@" "$download_root/source" || return $?
      return 0
    fi
    if [ "$attempt" -lt 3 ]; then
      sleep 10
    fi
  done

  echo "::error::$repo@$ref download failed after 3 attempts" >&2
  return 1
}

install_nvrx() {
  # Poetry writes pyproject.toml during metadata generation. Use a private
  # editable copy when the runner supplies a read-only checkout.
  if [ -d /opt/nvrx-cache/nvidia-resiliency-ext/.git ]; then
    local cached
    cached=$(mktemp -d /tmp/megatron-nvrx.XXXXXX)
    cp -a /opt/nvrx-cache/nvidia-resiliency-ext "$cached/source"
    python3 -m pip install -e "$cached/source" --no-cache-dir
    return $?
  fi

  install_cuda_git_dependency NVIDIA/nvidia-resiliency-ext v0.6.0-main -e
}

setup_unit_environment() {
  # Deterministic unit tests must configure cuBLAS before any Python process
  # can initialize a cuBLAS handle. Export through GITHUB_ENV for the pytest step.
  ci_export_env CUBLAS_WORKSPACE_CONFIG :4096:8

  ci_activate_python_environment
  ci_export_env NCCL_MAX_NCHANNELS 1
  ci_export_env NCCL_NVLS_ENABLE 0
  ci_ensure_curl

  local test_dependencies=(
    mock
    pytest-mock
    coverage
    pytest-asyncio
    anyio
    wandb
    openai
    httpx
    nltk
    msgpack
  )
  python3 -m pip install torch boto3 "${test_dependencies[@]}" --no-cache-dir

  install_nvrx
  python3 -m pip install protobuf==6.33.1
  install_cuda_git_dependency NVIDIA-NeMo/Emerging-Optimizers v0.2.0

  ci_install_project
  python3 -c \
    "from megatron.core.dist_checkpointing.strategies.torch import get_async_strategy; get_async_strategy('nvrx'); print('NVRx async checkpoint import passed')"
  validate_cuda_capacity
}

setup_build_environment() {
  ci_activate_python_environment
  ci_install_project
  validate_cuda_capacity
}

ci_require_env CI_TEST_SUITE
case "$CI_TEST_SUITE" in
  unit_group)
    ;;
  unit)
    setup_unit_environment
    ;;
  functional)
    ci_setup_functional_environment
    install_nvrx
    validate_cuda_capacity
    ;;
  build)
    setup_build_environment
    ;;
  *)
    echo "::error::Unsupported CI_TEST_SUITE: $CI_TEST_SUITE"
    exit 1
    ;;
esac

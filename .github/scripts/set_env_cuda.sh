#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/set_env_common.sh"

# Keep CUDA CI aligned with NVIDIA Transformer Engine semantics. TE-FL defaults
# to FlagOS-first dispatch, so set the preference explicitly instead of relying
# on the container's inherited environment.
ci_export_env TE_FL_PREFER vendor

# Expose the image's torch-matched Triton metadata to pip without changing
# the runtime's preferred backend or downloading a second Triton package.
if [[ -d /opt/triton && ":${PYTHONPATH:-}:" != *:/opt/triton:* ]]; then
  ci_export_env PYTHONPATH "${PYTHONPATH:+${PYTHONPATH}:}/opt/triton"
fi

# The TE-FL image provides the CUDA toolchain but not Megatron's training
# dependencies. Use the cp312 wheel built for torch 2.13 / cu130.
install_cuda_dependencies() {
  local flash_attn_url="https://resource.flagos.net/repository/flagos-pypi-nvidia/packages/flash-attn/2.8.3.post1+fl.cu130.torch213/flash_attn-2.8.3.post1+fl.cu130.torch213-cp312-cp312-linux_x86_64.whl#sha256=bd23bbf12e66f06413387430588d33e5be404903a5b8deb151cb36104987825d"
  # The functional path prepends /usr/local/bin (uv compatibility shim) to
  # PATH, which can resolve a different python3 than the activated /flagos
  # interpreter. Pin CI_PYTHON_BIN and allow pip past the PEP 668
  # externally-managed marker, the same way the upstream CI handles
  # uv-managed interpreters.
  PIP_BREAK_SYSTEM_PACKAGES=1 "${CI_PYTHON_BIN:-python3}" -m pip install --no-cache-dir \
    "protobuf>=6.33.1" omegaconf tiktoken sentencepiece accelerate wrapt fastapi \
    "$flash_attn_url"
}

validate_cuda_capacity() {
  local device_count
  # The functional path prepends /usr/local/bin (uv shim) to PATH; pin the
  # activated interpreter so torch resolves from the /flagos venv.
  device_count=$("${CI_PYTHON_BIN:-python3}" -c \
    "import torch; print(torch.cuda.device_count() if torch.cuda.is_available() else 0)")
  ci_validate_device_capacity "$device_count"
}

nvrx_proxy_configured() {
  [[ -n "${NVRX_GIT_PROXY:-}" ]] ||
    [[ -n "${HTTPS_PROXY:-}${HTTP_PROXY:-}${ALL_PROXY:-}${https_proxy:-}${http_proxy:-}${all_proxy:-}" ]]
}

# NVRX_GIT_PROXY is an explicit CI override. Pass it through the environment
# instead of argv so proxy credentials never appear in logs or process lists.
nvrx_clone_source() {
  local destination="$1"
  local proxy="${NVRX_GIT_PROXY:-}"
  local -a clone_cmd=(
    git -c http.version=HTTP/1.1 clone
    --depth 1 --single-branch --branch v0.6.0-main
    https://github.com/NVIDIA/nvidia-resiliency-ext.git "$destination"
  )
  if [[ -n "$proxy" ]]; then
    HTTPS_PROXY="$proxy" HTTP_PROXY="$proxy" ALL_PROXY="$proxy" \
    https_proxy="$proxy" http_proxy="$proxy" all_proxy="$proxy" \
      timeout --kill-after=10s 120s "${clone_cmd[@]}"
  else
    timeout --kill-after=10s 120s "${clone_cmd[@]}"
  fi
}

nvrx_clone_source_direct() {
  local destination="$1"
  (
    unset HTTPS_PROXY HTTP_PROXY ALL_PROXY https_proxy http_proxy all_proxy
    timeout --kill-after=10s 120s \
      git -c http.version=HTTP/1.1 -c http.proxy= clone \
        --depth 1 --single-branch --branch v0.6.0-main \
        https://github.com/NVIDIA/nvidia-resiliency-ext.git "$destination"
  )
}

# Bounded fallback for networks where git-over-HTTPS cannot complete. The
# archive is the same official v0.6.0-main tag; the bypass restores the exact
# version poetry-dynamic-versioning derives from that tag (0.6.0) without .git.
nvrx_download_source_archive() {
  local destination="$1"
  local proxy="${NVRX_GIT_PROXY:-}"
  local url="https://github.com/NVIDIA/nvidia-resiliency-ext/archive/refs/tags/v0.6.0-main.tar.gz"
  if command -v curl >/dev/null 2>&1; then
    local -a curl_args=(
      --fail --location --silent --show-error
      --proto =https --proto-redir =https
      --connect-timeout 20 --max-time 150
      --output "$destination" "$url"
    )
    if [[ -n "$proxy" ]]; then
      HTTPS_PROXY="$proxy" HTTP_PROXY="$proxy" ALL_PROXY="$proxy" \
      https_proxy="$proxy" http_proxy="$proxy" all_proxy="$proxy" \
        timeout --kill-after=10s 180s curl "${curl_args[@]}"
    else
      timeout --kill-after=10s 180s curl "${curl_args[@]}"
    fi
    return $?
  fi
  if command -v wget >/dev/null 2>&1; then
    local -a wget_args=(
      --tries=1 --timeout=150 --quiet --output-document="$destination" "$url"
    )
    if [[ -n "$proxy" ]]; then
      HTTPS_PROXY="$proxy" HTTP_PROXY="$proxy" ALL_PROXY="$proxy" \
      https_proxy="$proxy" http_proxy="$proxy" all_proxy="$proxy" \
        timeout --kill-after=10s 180s wget "${wget_args[@]}"
    else
      timeout --kill-after=10s 180s wget "${wget_args[@]}"
    fi
    return $?
  fi
  echo "::warning::curl and wget are unavailable for the NVRx source archive fallback" >&2
  return 1
}

install_nvrx() {
  local attempt
  local download_root
  # Test seam for isolating the optional image cache mount.
  local cache_dir="${NVRX_CACHE_DIR:-/opt/nvrx-cache/nvidia-resiliency-ext}"
  # NVRx searches CUDA_PATH for cupti.h and the unversioned linker name.
  # The CUDA 13 wheels provide only libcupti.so.13. Keep the linker alias
  # private to this build and leave the image's CUDA installation intact.
  # Pin the interpreter: the functional path prepends /usr/local/bin (uv
  # compatibility shim) to PATH, so a bare python3 may resolve elsewhere.
  local nvrx_python="${CI_PYTHON_BIN:-python3}"
  local cu13
  cu13="$("$nvrx_python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')/nvidia/cu13"
  echo "nvrx cu13 detection: $nvrx_python -> $cu13"
  if [[ -f "$cu13/include/cupti.h" && -f "$cu13/lib/libcupti.so.13" ]]; then
    local -x CUDA_PATH
    CUDA_PATH=$(mktemp -d /tmp/megatron-cupti.XXXXXX)
    ln -s "$cu13"/include/* "$CUDA_PATH/"
    ln -s "$cu13/lib/libcupti.so.13" "$CUDA_PATH/libcupti.so"
    # The cupti headers pull in crt/host_defines.h through device_types.h,
    # but the cu13 package ships no crt tree. Complete the private CUDA_PATH
    # from the runtime-header source the image provides (the TE-FL dev stage
    # installs the matching CUDA toolkit; some stacks expose the pip
    # cuda_runtime package instead), still without touching the image.
    local crt_src
    for crt_src in /usr/local/cuda*/include "$cu13/../cuda_runtime/include"; do
      if [[ -f "$crt_src/crt/host_defines.h" ]]; then
        ln -s "$crt_src/crt" "$CUDA_PATH/crt"
        echo "nvrx CUDA_PATH crt source: $crt_src"
        break
      fi
    done
  else
    echo "nvrx cu13 guard skipped: no cupti.h/libcupti.so.13 under $cu13"
  fi

  # Prefer a mounted host cache; github access is flaky from the CI network.
  if [ -d "$cache_dir/.git" ]; then
    # poetry-dynamic-versioning writes pyproject.toml during metadata
    # generation, so the read-only cache must be copied before installing.
    # --no-deps: nvrx's logsage pin (numpy<=2.0.2) downgrades the image's
    # numpy 2.5.5 and breaks torch's binary compatibility chain
    # (ModuleNotFoundError: No module named 'torch' observed 2026-12-16);
    # the runtime image already provides nvrx's real dependencies (torch,
    # mcp via functional setup), so skip logsage/langchain extras entirely.
    local cached=/tmp/nvrx-from-cache
    rm -rf "$cached"
    cp -a "$cache_dir" "$cached"
    PIP_BREAK_SYSTEM_PACKAGES=1 "${CI_PYTHON_BIN:-python3}" -m pip install -e "$cached" --no-cache-dir --no-deps
    return $?
  fi

  if ! command -v timeout >/dev/null 2>&1; then
    echo "::error::GNU timeout is required for the NVRx download" >&2
    return 1
  fi

  # Respect the runner's proxy environment by default. NVRX_GIT_PROXY remains
  # an explicit override; when any proxy is in effect, the last clone attempt
  # retries directly before the bounded source-archive fallback.
  local direct_final_attempt=false
  if nvrx_proxy_configured; then
    direct_final_attempt=true
  fi

  for attempt in 1 2 3; do
    # A fresh directory prevents a partial clone from breaking subsequent attempts.
    download_root=$(mktemp -d /tmp/megatron-nvrx.XXXXXX)
    if [ "$direct_final_attempt" = true ] && [ "$attempt" -eq 3 ]; then
      echo "Downloading NVRx: attempt $attempt/3 (direct)"
      if nvrx_clone_source_direct "$download_root/source"; then
        PIP_BREAK_SYSTEM_PACKAGES=1 "${CI_PYTHON_BIN:-python3}" -m pip install -e "$download_root/source" --no-cache-dir || return $?
        return 0
      fi
    else
      echo "Downloading NVRx: attempt $attempt/3"
      if nvrx_clone_source "$download_root/source"; then
        PIP_BREAK_SYSTEM_PACKAGES=1 "${CI_PYTHON_BIN:-python3}" -m pip install -e "$download_root/source" --no-cache-dir || return $?
        return 0
      fi
    fi

    if [ "$attempt" -lt 3 ]; then
      sleep 10
    fi
  done

  download_root=$(mktemp -d /tmp/megatron-nvrx.XXXXXX)
  echo "NVRx git clone failed; trying the bounded v0.6.0-main source archive fallback"
  if nvrx_download_source_archive "$download_root/source.tar.gz"; then
    mkdir -p "$download_root/source"
    if tar -xzf "$download_root/source.tar.gz" -C "$download_root/source" --strip-components=1 \
      && [ -f "$download_root/source/pyproject.toml" ]; then
      POETRY_DYNAMIC_VERSIONING_BYPASS=0.6.0 \
        PIP_BREAK_SYSTEM_PACKAGES=1 "${CI_PYTHON_BIN:-python3}" -m pip install -e "$download_root/source" --no-cache-dir || return $?
      return 0
    fi
    echo "::warning::Downloaded NVRx source archive could not be extracted" >&2
  fi

  echo "::error::NVRx download failed after 3 clone attempts and source archive fallback" >&2
  return 1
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
    pytest==8.3.5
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
  python3 -m pip install boto3 "${test_dependencies[@]}" --no-cache-dir

  install_nvrx
  install_cuda_dependencies
  python3 -m pip install \
    git+https://github.com/NVIDIA-NeMo/Emerging-Optimizers.git@v0.2.0 \
    --no-cache-dir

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
    # Keep uv run --no-sync on the image's /flagos interpreter.
    ci_install_uv_compatibility_shim true
    install_cuda_dependencies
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

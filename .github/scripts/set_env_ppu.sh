#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/set_env_common.sh"

configure_ppu_runtime() {
  ci_export_env CUDA_VISIBLE_DEVICES 0,1,2,3,4,5,6,7
  ci_export_env CUDA_DEVICE_MAX_CONNECTIONS 1
  ci_export_env OMP_NUM_THREADS 1
  ci_export_env NCCL_DEBUG WARN
  ci_export_env NCCL_MAX_NCHANNELS 1
  ci_export_env NCCL_NVLS_ENABLE 0
  # The manual tests use the vendor NCCL/PCCL interface, not the FlagCX plugin.
  ci_export_env DISTRIBUTED_BACKEND nccl

  # The snapshot pins TE, but prepare owns its version now. Keep vendor pins.
  if [ "${PIP_CONSTRAINT:-}" = /opt/megatron-ppu-ci/constraints.txt ]; then
    sed -i '/^[[:space:]]*transformer-engine==/d' "$PIP_CONSTRAINT"
  fi
}

validate_ppu_capacity() {
  "$CI_PYTHON_BIN" -c \
    'import torch; assert torch.cuda.is_available(); print(f"Torch: {torch.__version__}")'
  local device_count
  device_count=$("$CI_PYTHON_BIN" -c 'import torch; print(torch.cuda.device_count())' |
    awk '/^[0-9]+$/ { count = $0 } END { print count }')
  ci_validate_device_capacity "$device_count"
}

setup_unit_environment() {
  ci_activate_python_environment
  configure_ppu_runtime
  validate_ppu_capacity

  PYTHONPATH="$CI_PROJECT_ROOT:${PYTHONPATH:-}" \
    "$CI_PYTHON_BIN" "$SCRIPT_DIR/prepare_unit_tokenizers.py" ppu
  # Install only the checked-out Megatron source. Never resolve the vendor stack here.
  ci_install_project
}

setup_functional_environment() {
  configure_ppu_runtime
  ci_setup_functional_environment
  ci_install_local_tokenizer_dependencies
  ci_validate_qwen_assets /home/gitlab-runner/data /home/gitlab-runner/tokenizers
  validate_ppu_capacity
}

setup_build_environment() {
  ci_activate_python_environment
  configure_ppu_runtime
  validate_ppu_capacity
  ci_install_project
}

prepare_ppu_gpt2_cache() {
  # The GPT2BPETokenizer wrapper loads "gpt2" even with local vocab/merges.
  # Prefer the runner cache. Otherwise use the official GPT-2 files offline.
  local cache_root=/home/gitlab-runner/tokenizers/hf-cache
  ci_export_env HF_HUB_CACHE "$cache_root"
  ci_export_env HF_HUB_OFFLINE 1
  ci_export_env TRANSFORMERS_OFFLINE 1

  "$CI_PYTHON_BIN" - <<'PY'
import shutil
from pathlib import Path

from transformers import AutoTokenizer


def prepare_local_gpt2():
    # Transformers resolves a relative model name from the job working directory.
    local = Path("gpt2")
    if local.is_symlink() or local.is_mount():
        raise RuntimeError(f"Refusing to write GPT-2 fallback through mount or symlink: {local}")
    if local.exists() and not local.is_dir():
        raise RuntimeError(f"GPT-2 fallback path is not a directory: {local}")
    fixtures = Path("/opt/data/tokenizers/megatron")
    files = (
        (fixtures / "gpt2-vocab.json", local / "vocab.json"),
        (fixtures / "gpt2-merges.txt", local / "merges.txt"),
    )
    for source, destination in files:
        if not source.is_file() or source.stat().st_size == 0:
            raise RuntimeError(f"Missing GPT-2 tokenizer fixture: {source}")
        if destination.is_symlink() or destination.is_mount():
            raise RuntimeError(
                f"Refusing to write GPT-2 fallback through mount or symlink: {destination}"
            )
        if destination.exists() and destination.is_dir():
            raise RuntimeError(f"GPT-2 fallback file path is a directory: {destination}")
    config = local / "config.json"
    if config.is_symlink() or config.is_mount():
        raise RuntimeError(f"Refusing to write GPT-2 fallback through mount or symlink: {config}")
    if config.exists() and config.is_dir():
        raise RuntimeError(f"GPT-2 fallback config path is a directory: {config}")
    local.mkdir(exist_ok=True)
    for source, destination in files:
        shutil.copyfile(source, destination)
    config.write_text('{"model_type":"gpt2"}')


try:
    tokenizer = AutoTokenizer.from_pretrained("gpt2", local_files_only=True)
except OSError:
    prepare_local_gpt2()
    tokenizer = AutoTokenizer.from_pretrained("gpt2", local_files_only=True)
if tokenizer.vocab_size != 50257:
    raise ValueError(f"Unexpected GPT-2 vocab size: {tokenizer.vocab_size}")
print(f"PPU GPT-2 offline cache passed; vocab={tokenizer.vocab_size}")
PY
}

ci_require_env CI_TEST_SUITE
ci_require_env CI_NPROC_PER_NODE
if ! [[ "$CI_NPROC_PER_NODE" =~ ^[1-9][0-9]*$ ]]; then
  echo "::error::CI_NPROC_PER_NODE must be a positive integer" >&2
  exit 1
fi

case "$CI_TEST_SUITE" in
  unit_group)
    if [ "${CI_TEST_GROUP:-}" = data ]; then
      prepare_ppu_gpt2_cache
    fi
    ;;
  unit)
    setup_unit_environment
    ;;
  functional)
    setup_functional_environment
    ;;
  build)
    setup_build_environment
    ;;
  *)
    echo "::error::Unsupported CI_TEST_SUITE: $CI_TEST_SUITE"
    exit 1
    ;;
esac

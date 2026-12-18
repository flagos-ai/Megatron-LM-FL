#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/set_env_common.sh"

# The vendor stack uses Python 3.10. Run from the checkout and build only
# the dataset extension for that interpreter. The editable package needs 3.12.
ci_install_project() {
  local suffix
  suffix=$("$CI_PYTHON_BIN" -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')
  make -C "$CI_PROJECT_ROOT/megatron/core/datasets" LIBEXT="$suffix"
  ci_export_env PYTHONPATH "$CI_PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
}

activate_kunlunxin_python_environment() {
  # The KunLunXin CI image installs conda under /root/miniconda, not
  # /opt/conda, so the common ci_activate_python_environment() guard
  # never fires. Activate the PyTorch/XPU environment directly.
  source /root/miniconda/etc/profile.d/conda.sh
  conda activate python310_torch29_cuda
  export PATH="$CONDA_PREFIX/bin:$PATH"
  hash -r
  local python_bin="$CONDA_PREFIX/bin/python3"
  if [ ! -x "$python_bin" ]; then
    python_bin="$CONDA_PREFIX/bin/python"
  fi
  if [ ! -x "$python_bin" ]; then
    echo "::error::KunLunXin Python interpreter not found under $CONDA_PREFIX" >&2
    exit 1
  fi
  ci_export_env CI_PYTHON_BIN "$python_bin"
  ci_export_env PATH "$PATH"
  echo "Python: $CI_PYTHON_BIN ($($CI_PYTHON_BIN --version 2>&1))"
}

# Override the common activation helper so every shared entry point picks up
# the XPU environment. ci_setup_functional_environment() calls
# ci_activate_python_environment() internally; without this override the
# functional suite would silently fall through to the system interpreter,
# where torch and torch_xmlir are not importable.
ci_activate_python_environment() {
  activate_kunlunxin_python_environment
}

ci_install_uv_compatibility_shim() {
  # The common shim skips installation if a real `uv` is already present
  # in PATH. On the vendor runner the image ships a real uv that manages
  # its own virtual environment — it will resolve to the base conda Python
  # (/root/miniconda/bin/python3, no torch/numpy) rather than the activated
  # XPU environment. Override unconditionally so every `uv run python ...`
  # call in _run_training.sh reaches the correct interpreter.
  local python_bin="${CI_PYTHON_BIN:-$(command -v python3)}"

  local shim_dir=/tmp/kunlunxin-ci-bin
  mkdir -p "$shim_dir"

  cat > "$shim_dir/uv" <<UVEOF
#!/usr/bin/env bash
set -euo pipefail

if [ "\${1:-}" != "run" ]; then
  echo "KunLunXin CI uv shim only supports 'uv run': \$*" >&2
  exit 1
fi

shift
if [ "\${1:-}" = "--no-sync" ]; then
  shift
fi

if [ "\${1:-}" = "python" ]; then
  shift
  exec "$python_bin" "\$@"
fi
if [ "\${1:-}" = "pytest" ]; then
  shift
  exec "$python_bin" -m pytest "\$@"
fi

exec "\$@"
UVEOF
  chmod 0755 "$shim_dir/uv"

  export PATH="$shim_dir:$PATH"
  if [ -n "${GITHUB_PATH:-}" ]; then
    printf '%s\n' "$shim_dir" >> "$GITHUB_PATH"
  fi
  ci_export_env PATH "$PATH"
  uv run --no-sync python -c "import sys; print('KunLunXin functional Python:', sys.executable)"
}

install_kunlunxin_python_config_shim() {
  # megatron/core/datasets/Makefile takes its include flags from
  # `python3 -m pybind11 --includes` but derives the module suffix from
  # `python3-config --extension-suffix`. The activated XPU environment ships
  # no python3-config, so PATH falls through to the conda base interpreter
  # (Python 3.13) and stamps a cpython-313 suffix onto a module compiled
  # against Python 3.10 headers. The 3.10 training process cannot import it
  # and compile_helpers() reports "Failed to compile the C++ dataset helper
  # functions". Shim python3-config onto the active interpreter so both
  # Makefile lines agree on one Python.
  local python_bin="${CI_PYTHON_BIN:-$(command -v python3)}"

  local shim_dir=/tmp/kunlunxin-ci-bin
  mkdir -p "$shim_dir"

  cat > "$shim_dir/python3-config" <<PYCFGEOF
#!/usr/bin/env bash
set -euo pipefail

case "\${1:-}" in
  --extension-suffix)
    exec "$python_bin" -c \
      "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))"
    ;;
  --includes|--cflags)
    exec "$python_bin" -c \
      "import sysconfig; print('-I' + sysconfig.get_paths()['include'])"
    ;;
  --prefix)
    exec "$python_bin" -c "import sys; print(sys.prefix)"
    ;;
  *)
    echo "KunLunXin CI python3-config shim only supports --extension-suffix, --includes, --cflags, --prefix: \$*" >&2
    exit 1
    ;;
esac
PYCFGEOF
  chmod 0755 "$shim_dir/python3-config"

  export PATH="$shim_dir:$PATH"
  if [ -n "${GITHUB_PATH:-}" ]; then
    printf '%s\n' "$shim_dir" >> "$GITHUB_PATH"
  fi
  ci_export_env PATH "$PATH"
  echo "KunLunXin python3-config extension suffix: $(python3-config --extension-suffix)"
}

install_kunlunxin_functional_dependencies() {
  local pip_index_args=(
    --index-url https://pypi.org/simple
    --timeout 300
    --retries 10
    --no-cache-dir
  )

  # --tensorboard-dir needs SummaryWriter, and the regular pipeline reads the
  # emitted event files back through get_test_results_from_tensorboard_logs.py.
  # Install the frontend package only so torch, numpy, and protobuf pinned by
  # the XPU image stay untouched.
  python3 -m pip install "tensorboard==2.17.1" --no-deps "${pip_index_args[@]}"
  python3 -c \
    "from torch.utils.tensorboard import SummaryWriter; print('KunLunXin functional dependencies validated')"
}

configure_kunlunxin_runtime() {
  # KunLunXin P800 uses XMLIR to expose XPU as a CUDA-compatible device.
  # FlagCx is the collective communication library (KunLunXin's equivalent
  # of NCCL). TE_FL_SKIP_CUDA prevents NVIDIA CUDA backend probing; KunLunXin
  # intentionally uses its own vendor implementation in CI.
  ci_export_env XPU 1
  # DISTRIBUTED_BACKEND is NOT exported: XMLIR's mock_torch intercepts NCCL
  # calls at the C++ layer and redirects them to FlagCX, but PyTorch sees
  # backend='nccl' at the Python layer. This allows PyTorch's Gloo helper
  # process group logic to work correctly. Explicitly setting backend=flagcx
  # causes gather()/gather_object() failures because FlagCX does not fully
  # implement these operations yet (backend_flagcx.cpp:1035 error).
  # ci_export_env DISTRIBUTED_BACKEND flagcx
  ci_export_env TE_FL_SKIP_CUDA 1
  ci_export_env KLX_USE_AUTOTUNE 0
  # Use the validated KunLunXin vendor path. The long-sequence benchmark
  # remains disabled because this backend has high startup cost for that case.
  ci_export_env TE_FL_PREFER vendor
}

validate_kunlunxin_capacity() {
  local device_count
  device_count=$(python3 -c \
    "import torch; print(torch.cuda.device_count() if torch.cuda.is_available() else 0)")
  ci_validate_device_capacity "$device_count"
}

setup_unit_environment() {
  activate_kunlunxin_python_environment
  ci_install_project
  configure_kunlunxin_runtime
  validate_kunlunxin_capacity
}

setup_build_environment() {
  activate_kunlunxin_python_environment
  ci_install_project
  configure_kunlunxin_runtime
  validate_kunlunxin_capacity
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
    ci_validate_qwen_assets /home/gitlab-runner/data /home/gitlab-runner/tokenizers
    install_kunlunxin_python_config_shim
    install_kunlunxin_functional_dependencies
    configure_kunlunxin_runtime
    validate_kunlunxin_capacity
    ;;
  build)
    setup_build_environment
    ;;
  *)
    echo "::error::Unsupported CI_TEST_SUITE: $CI_TEST_SUITE"
    exit 1
    ;;
esac

#!/usr/bin/env bash

# Shared, platform-neutral helpers for CI environment setup scripts.
set -euo pipefail

CI_SETUP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CI_PROJECT_ROOT="$(cd "$CI_SETUP_DIR/../.." && pwd)"

ci_require_env() {
  local name="$1"
  if [ -z "${!name:-}" ]; then
    echo "::error::Required environment variable is empty: $name"
    exit 1
  fi
}

ci_export_env() {
  local name="$1"
  local value="$2"

  export "$name=$value"
  if [ -n "${GITHUB_ENV:-}" ]; then
    printf '%s=%s\n' "$name" "$value" >> "$GITHUB_ENV"
  fi
}

ci_apply_env_json() {
  local environment_json="$1"
  local python_bin="${CI_PYTHON_BIN:-python3}"
  local entries
  local name
  local value

  if ! entries=$("$python_bin" - "$environment_json" <<'PY'
import json
import re
import sys

values = json.loads(sys.argv[1])
if not isinstance(values, dict) or not values:
    raise SystemExit("environment must be a non-empty JSON object")
for key, value in values.items():
    if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
        raise SystemExit(f"invalid environment variable name: {key!r}")
    if not isinstance(value, (str, int, float, bool)):
        raise SystemExit(f"environment value must be scalar: {key}")
    text = str(value)
    if any(character in text for character in ("\n", "\r", "\t")):
        raise SystemExit(f"environment value contains unsupported control characters: {key}")
    print(f"__CI_ENV__\t{key}\t{text}")
PY
  ); then
    echo "::error::Invalid environment JSON" >&2
    return 1
  fi

  while IFS=$'\t' read -r record_type name value; do
    if [ "$record_type" != "__CI_ENV__" ]; then
      [ -z "$record_type" ] || printf '%s\n' "$record_type" >&2
      continue
    fi
    [ -n "$name" ] || continue
    ci_export_env "$name" "$value"
  done <<< "$entries"
}

ci_activate_python_environment() {
  if [ -f /opt/conda/etc/profile.d/conda.sh ]; then
    source /opt/conda/etc/profile.d/conda.sh
    conda activate base
  fi

  local python_bin
  python_bin=$(command -v python3)
  ci_export_env PATH "$PATH"
  ci_export_env CI_PYTHON_BIN "$python_bin"
  echo "Python: $python_bin ($($python_bin --version 2>&1))"
}

ci_ensure_curl() {
  if command -v curl >/dev/null 2>&1; then
    command -v curl
    return
  fi

  apt-get update -qq
  apt-get install -y --no-install-recommends curl
}

ci_install_yq() {
  local status=0
  if command -v yq >/dev/null 2>&1; then
    echo "Using existing yq: $(command -v yq)"
    if yq --version; then
      return 0
    else
      status=$?
      echo "::error::Existing yq failed to report its version (exit code $status)" >&2
      return "$status"
    fi
  fi

  local architecture
  case "$(uname -m)" in
    x86_64|amd64) architecture=amd64 ;;
    aarch64|arm64) architecture=arm64 ;;
    *)
      echo "::error::Unsupported architecture for yq: $(uname -m)"
      return 1
      ;;
  esac

  # Avoid relying on apt mirrors to bootstrap a downloader on Ascend.
  local -a download
  if command -v wget >/dev/null 2>&1; then
    download=(wget --tries=2 --timeout=60 -qO -)
  elif command -v curl >/dev/null 2>&1; then
    download=(curl -fsSL --retry 1 --connect-timeout 30 --max-time 80)
  else
    download=("${CI_PYTHON_BIN:-python3}" -c '
import shutil
import sys
import urllib.request

with urllib.request.urlopen(sys.argv[1], timeout=60) as response:
    shutil.copyfileobj(response, sys.stdout.buffer)
')
  fi

  local url="https://github.com/mikefarah/yq/releases/download/v4.45.1/yq_linux_${architecture}"
  local tmp
  tmp=$(mktemp) || return 1
  echo "Installing yq v4.45.1 for ${architecture} with ${download[0]}"
  if timeout --kill-after=10s 180s "${download[@]}" "$url" > "$tmp" &&
    test -s "$tmp" && install -m 0755 "$tmp" /usr/local/bin/yq; then
    rm -f "$tmp"
  else
    status=$?
    rm -f "$tmp"
    echo "::error::Failed to install yq v4.45.1 for ${architecture} (exit code $status)" >&2
    return "$status"
  fi

  if yq --version; then
    return 0
  else
    status=$?
    echo "::error::Installed yq failed to report its version (exit code $status)" >&2
    return "$status"
  fi
}

ci_install_envsubst() {
  local status=0
  if command -v envsubst >/dev/null 2>&1; then
    echo "Using existing envsubst: $(command -v envsubst)"
    return 0
  fi

  echo "Installing envsubst with apt-get"
  if timeout --kill-after=10s 120s bash -c \
    'apt-get update -qq && apt-get install -y --no-install-recommends gettext-base'; then
    echo "Installed envsubst with apt-get"
    return 0
  else
    status=$?
    echo "::warning::Failed to install gettext-base with apt-get (exit code $status); trying conda fallback" >&2
  fi

  local conda_bin
  if conda_bin=$(type -P conda 2>/dev/null); then
    # conda may also be a shell function, which timeout cannot execute.
    echo "Installing envsubst with conda"
    if timeout --kill-after=10s 180s "$conda_bin" install -y -q gettext; then
      echo "Installed envsubst with conda"
      return 0
    else
      status=$?
      echo "::warning::Failed to install gettext with conda (exit code $status); using Python fallback" >&2
    fi
  else
    echo "conda executable is unavailable; using Python fallback"
  fi

  echo "Installing Python fallback for envsubst"
  cat > /usr/local/bin/envsubst <<'ENVEOF'
#!/usr/bin/env python3
import os
import re
import sys

text = sys.stdin.read()
print(
    re.sub(
        r"\$\{([^}]+)\}|\$([A-Za-z_][A-Za-z_0-9]*)",
        lambda match: os.environ.get(
            match.group(1) or match.group(2), match.group(0)
        ),
        text,
    ),
    end="",
)
ENVEOF
  chmod 0755 /usr/local/bin/envsubst
}

ci_install_runtime_packages() {
  local python_bin="${CI_PYTHON_BIN:-$(command -v python3)}"
  local packages_json="${CI_RUNTIME_PIP_PACKAGES_JSON:-[]}"
  local install_args_json="${CI_RUNTIME_PIP_INSTALL_ARGS_JSON:-[]}"
  local parsed
  local kind
  local value
  local -a packages=()
  local -a install_args=()

  if ! parsed=$("$python_bin" - "$packages_json" "$install_args_json" <<'PY'
import json
import sys

packages = json.loads(sys.argv[1])
install_args = json.loads(sys.argv[2])
def valid_value(item):
    return isinstance(item, str) and item and not any(
        character in item for character in ("\n", "\r", "\t")
    )

if not isinstance(packages, list) or not all(valid_value(item) for item in packages):
    raise SystemExit("runtime pip packages must be a JSON string array")
if not isinstance(install_args, list) or not all(valid_value(item) for item in install_args):
    raise SystemExit("runtime pip install args must be a JSON string array")

for item in packages:
    print(f"__CI_RUNTIME_PIP__\tpackage\t{item}")
for item in install_args:
    print(f"__CI_RUNTIME_PIP__\targ\t{item}")
PY
  ); then
    echo "::error::Invalid runtime pip package configuration" >&2
    return 1
  fi

  # Filter out only lines that start with our marker to avoid pollution from
  # vendor Python startup messages (e.g., torch_gcu auto-injection warnings).
  local filtered_lines
  filtered_lines=$(grep '^__CI_RUNTIME_PIP__' <<< "$parsed" || true)

  while IFS=$'\t' read -r record_type kind value; do
    case "$record_type" in
      __CI_RUNTIME_PIP__)
        case "$kind" in
          package) packages+=("$value") ;;
          arg)
            if [[ "${1:-}" == --respect-requires-python && "$value" == --ignore-requires-python ]]; then
              continue
            fi
            install_args+=("$value")
            ;;
          *) echo "::error::Invalid runtime pip package record: $kind" >&2; return 1 ;;
        esac
        ;;
      '') ;;
      *)
        # Should never reach here after grep filtering
        echo "::warning::Unexpected line in runtime pip config: $record_type" >&2
        ;;
    esac
  done <<< "$filtered_lines"

  if [ "${#packages[@]}" -eq 0 ]; then
    echo "Configured runtime pip packages: none"
    return 0
  fi

  # Image-provided triton packages are vendor-specific and complete.
  # flag-gems does not depend on or provide triton, so there is no conflict.
  # Do not uninstall image triton.

  echo "Installing configured runtime pip packages: ${packages[*]}"
  "$python_bin" -m pip install --no-cache-dir "${install_args[@]}" "${packages[@]}"
}

ci_install_uv_compatibility_shim() {
  local force_shim="${1:-false}"

  if [ "$force_shim" != "true" ] && command -v uv >/dev/null 2>&1; then
    # Some vendor images ship a compatibility shim at the uv path. Treat an
    # executable that cannot answer --version as unusable and replace it below.
    if uv --version >/dev/null 2>&1; then
      uv --version
      return
    fi
    echo "uv executable is unavailable; installing the CI compatibility shim"
  fi

  local python_bin="${CI_PYTHON_BIN:-$(command -v python3)}"
  local shim_dir=/usr/local/bin
  cat > "$shim_dir/uv" <<UVEOF
#!/usr/bin/env bash
set -euo pipefail
if [ "\${1:-}" = "--version" ]; then
  echo "uv 0.0.0-ci-shim"
  exit 0
fi
if [ "\${1:-}" = "run" ]; then
  shift
  if [ "\${1:-}" = "--no-sync" ]; then
    shift
  fi
  if [ "\${1:-}" = "python" ]; then
    shift
    exec "$python_bin" "\$@"
  fi
  if [ "\${1:-}" = "pytest" ] && ! command -v pytest >/dev/null 2>&1; then
    shift
    exec "$python_bin" -m pytest "\$@"
  fi
  exec "\$@"
fi
echo "uv shim: unsupported command: \$*" >&2
exit 1
UVEOF
  chmod 0755 "$shim_dir/uv"

  # Vendor images may put their own (incomplete) uv earlier in PATH.  Make
  # the compatibility shim the command that this shell and later CI steps use.
  if [ "${PATH%%:*}" != "$shim_dir" ]; then
    ci_export_env PATH "$shim_dir:$PATH"
  fi
  hash -r 2>/dev/null || true
}

ci_setup_functional_environment() {
  ci_activate_python_environment

  # Dataset build helpers call python3 directly.
  local python_bin="${CI_PYTHON_BIN:-$(command -v python3)}"
  if [ "$python_bin" != "/usr/bin/python3" ] && \
     [ "$python_bin" != "/usr/local/bin/python3" ]; then
    ln -sf "$python_bin" /usr/local/bin/python3
  fi

  "$python_bin" -c "import torch; print('Torch:', torch.__version__)"
  ci_install_yq
  ci_install_envsubst
  ci_install_uv_compatibility_shim
  "$python_bin" -m pip install pybind11 --no-cache-dir
  ci_install_project "$@"
}

ci_install_local_tokenizer_dependencies() {
  # Transformers >= 4.47 validates mounted local tokenizer paths as Hub repo
  # ids. Keep the functional images on the version that accepts local paths.
  local python_bin="${CI_PYTHON_BIN:-$(command -v python3)}"
  "$python_bin" -m pip install \
    "transformers<4.47.0" \
    "huggingface_hub<0.27.0" \
    --no-cache-dir --quiet
}

ci_validate_qwen_assets() {
  local data_root="${1:-/home/gitlab-runner/data}"
  local tokenizer_root="${2:-/home/gitlab-runner/tokenizers}"
  local data_prefix="$data_root/pile_wikipedia_demo/pile_wikipedia_demo"
  local tokenizer_path="$tokenizer_root/qwentokenizer"
  local -a required_paths=(
    "${data_prefix}.bin"
    "${data_prefix}.idx"
    "$tokenizer_path/tokenizer_config.json"
    "$tokenizer_path/tokenization_qwen.py"
    "$tokenizer_path/qwen.tiktoken"
  )
  local -a missing_paths=()
  local path

  for path in "${required_paths[@]}"; do
    if [ ! -f "$path" ]; then
      missing_paths+=("$path")
    fi
  done

  if [ "${#missing_paths[@]}" -ne 0 ]; then
    echo "::error::Functional assets are missing inside the container"
    for path in "${missing_paths[@]}"; do
      echo "  missing: $path"
    done
    return 1
  fi

  echo "Functional assets validated"
  echo "  dataset: $data_prefix"
  echo "  tokenizer: $tokenizer_path"
}

ci_validate_device_capacity() {
  local available="$1"

  ci_require_env CI_NPROC_PER_NODE
  if ! [[ "$available" =~ ^[1-9][0-9]*$ ]]; then
    echo "::error::Invalid device count: '$available'"
    exit 1
  fi
  if [ "$available" -lt "$CI_NPROC_PER_NODE" ]; then
    echo "::error::Configured for $CI_NPROC_PER_NODE processes, but only $available devices are available"
    exit 1
  fi

  echo "Available devices: $available; distributed processes: $CI_NPROC_PER_NODE"
}

ci_install_project() {
  cd "$CI_PROJECT_ROOT"
  "${CI_PYTHON_BIN:-$(command -v python3)}" -m pip install -e . --no-deps --no-build-isolation --no-cache-dir "$@"
}

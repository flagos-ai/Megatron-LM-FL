#!/usr/bin/env bash
set -euo pipefail

TEST_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/nvrx-script-test.XXXXXX")"
trap 'rm -rf "$TEST_ROOT"' EXIT

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
FAKE_BIN="$TEST_ROOT/bin"
mkdir -p "$FAKE_BIN"

cat > "$FAKE_BIN/python-fake" <<'PYEOF'
#!/usr/bin/env bash
set -euo pipefail
if [ "${1:-}" = "-c" ]; then
  printf '%s\n' "${FAKE_PYTHON_SYSCONFIG_DIR:?}"
  exit 0
fi
if [ "${1:-}" = "-m" ] && [ "${2:-}" = "pip" ]; then
  line="BYPASS=${POETRY_DYNAMIC_VERSIONING_BYPASS:-}|BREAK=${PIP_BREAK_SYSTEM_PACKAGES:-}|ARGS="
  for argument in "$@"; do
    line="${line}[${argument}]"
  done
  printf '%s\n' "$line" >> "${FAKE_LOG:?}/pip.log"
  exit 0
fi
exit 1
PYEOF

cat > "$FAKE_BIN/mktemp" <<'MKEOF'
#!/usr/bin/env bash
set -euo pipefail
count_file="${FAKE_LOG:?}/mktemp.count"
count=0
if [ -f "$count_file" ]; then
  count=$(<"$count_file")
fi
count=$((count + 1))
printf '%s\n' "$count" > "$count_file"
line="ARGS="
for argument in "$@"; do
  line="${line}[${argument}]"
done
printf '%s\n' "$line" >> "$FAKE_LOG/mktemp.log"
root="${FAKE_WORK_ROOT:?}/call-${count}"
mkdir -p "$root"
printf '%s\n' "$root"
MKEOF

cat > "$FAKE_BIN/timeout" <<'TIMEOUTEOF'
#!/usr/bin/env bash
set -euo pipefail
line="ARGS="
for argument in "$@"; do
  line="${line}[${argument}]"
done
printf '%s\n' "$line" >> "${FAKE_LOG:?}/timeout.log"
while [ "${1:-}" != "" ] && [[ "${1:-}" == --* ]]; do
  shift
done
if [ "$#" -gt 0 ]; then
  shift
fi
exec "$@"
TIMEOUTEOF

cat > "$FAKE_BIN/sleep" <<'SLEEPEOF'
#!/usr/bin/env bash
exit 0
SLEEPEOF

cat > "$FAKE_BIN/git" <<'GITEOF'
#!/usr/bin/env bash
set -euo pipefail
count_file="${FAKE_LOG:?}/git.count"
count=0
if [ -f "$count_file" ]; then
  count=$(<"$count_file")
fi
count=$((count + 1))
printf '%s\n' "$count" > "$count_file"
line="CALL=${count}|PROXY=${HTTPS_PROXY:-}|${HTTP_PROXY:-}|${ALL_PROXY:-}|${https_proxy:-}|${http_proxy:-}|${all_proxy:-}|ARGS="
for argument in "$@"; do
  line="${line}[${argument}]"
done
printf '%s\n' "$line" >> "$FAKE_LOG/git.log"
if [ "${FAKE_GIT_MODE:-fail}" = "success" ]; then
  destination=""
  for argument in "$@"; do
    destination="$argument"
  done
  mkdir -p "$destination"
  printf '[tool.poetry]\nname = "nvidia-resiliency-ext"\n' > "$destination/pyproject.toml"
  exit 0
fi
exit 1
GITEOF

cat > "$FAKE_BIN/curl" <<'CURLEOF'
#!/usr/bin/env bash
set -euo pipefail
line="PROXY=${HTTPS_PROXY:-}|${HTTP_PROXY:-}|${ALL_PROXY:-}|${https_proxy:-}|${http_proxy:-}|${all_proxy:-}|ARGS="
for argument in "$@"; do
  line="${line}[${argument}]"
done
printf '%s\n' "$line" >> "${FAKE_LOG:?}/curl.log"
if [ "${FAKE_CURL_MODE:-fail}" != "success" ]; then
  exit 22
fi
destination=""
previous=""
for argument in "$@"; do
  if [ "$previous" = "--output" ] || [ "$previous" = "-o" ]; then
    destination="$argument"
  fi
  previous="$argument"
done
if [ -z "$destination" ]; then
  exit 2
fi
cp "${FAKE_ARCHIVE:?}" "$destination"
CURLEOF

chmod +x "$FAKE_BIN"/*

mkdir -p "$TEST_ROOT/archive/nvidia-resiliency-ext-0.6.0-main"
printf '[tool.poetry]\nname = "nvidia-resiliency-ext"\n' \
  > "$TEST_ROOT/archive/nvidia-resiliency-ext-0.6.0-main/pyproject.toml"
tar -czf "$TEST_ROOT/nvrx-v0.6.0-main.tar.gz" \
  -C "$TEST_ROOT/archive" nvidia-resiliency-ext-0.6.0-main
rm -rf "$TEST_ROOT/archive"
export FAKE_ARCHIVE="$TEST_ROOT/nvrx-v0.6.0-main.tar.gz"

unset GITHUB_ENV GITHUB_PATH
export CI_TEST_SUITE=unit_group
export PATH="$FAKE_BIN:$PATH"
source "$REPO_ROOT/.github/scripts/set_env_cuda.sh"

fail() {
  echo "FAIL: $*" >&2
  exit 1
}

assert_contains() {
  local haystack="$1" needle="$2" context="$3"
  case "$haystack" in
    *"$needle"*) ;;
    *) fail "$context: expected to find [$needle] in [$haystack]" ;;
  esac
}

assert_not_contains() {
  local haystack="$1" needle="$2" context="$3"
  case "$haystack" in
    *"$needle"*) fail "$context: did not expect [$needle] in [$haystack]" ;;
  esac
}

reset_case() {
  local name="$1"
  CASE_ROOT="$TEST_ROOT/cases/$name"
  mkdir -p "$CASE_ROOT/log" "$CASE_ROOT/work"
  export FAKE_LOG="$CASE_ROOT/log"
  export FAKE_WORK_ROOT="$CASE_ROOT/work"
  export NVRX_CACHE_DIR="$CASE_ROOT/no-cache"
  export CI_PYTHON_BIN="$FAKE_BIN/python-fake"
  export FAKE_PYTHON_SYSCONFIG_DIR="$CASE_ROOT/sysconfig"
  unset GITHUB_ENV GITHUB_PATH
}

run_install() {
  set +e
  LAST_OUTPUT=$(install_nvrx 2>&1)
  LAST_STATUS=$?
  set -e
}

line_count() {
  local file="$1"
  if [ ! -f "$file" ]; then
    printf '0\n'
    return
  fi
  grep -c '' "$file"
}

# Download succeeds on the first attempt and respects the runner proxy env.
reset_case "success"
unset NVRX_GIT_PROXY HTTP_PROXY ALL_PROXY https_proxy http_proxy all_proxy
export HTTPS_PROXY="http://env-proxy.invalid:3128"
export FAKE_GIT_MODE=success
export FAKE_CURL_MODE=fail
run_install
[ "$LAST_STATUS" -eq 0 ] || fail "success: expected status 0, got $LAST_STATUS: $LAST_OUTPUT"
[ "$(line_count "$FAKE_LOG/git.log")" -eq 1 ] || fail "success: expected 1 git call"
git_log=$(<"$FAKE_LOG/git.log")
assert_contains "$git_log" "PROXY=http://env-proxy.invalid:3128|||||" "success"
assert_not_contains "$git_log" "[http.proxy=]" "success"
[ "$(line_count "$FAKE_LOG/pip.log")" -eq 1 ] || fail "success: expected 1 pip call"
pip_log=$(<"$FAKE_LOG/pip.log")
assert_contains "$pip_log" "BYPASS=|BREAK=1|" "success"
assert_contains "$pip_log" "[--no-cache-dir]" "success"
assert_contains "$pip_log" "[-e]" "success"
assert_not_contains "$pip_log" "[--no-deps]" "success clone install semantics"
[ ! -e "$FAKE_LOG/curl.log" ] || fail "success: archive fallback should not run"
timeout_log=$(<"$FAKE_LOG/timeout.log")
assert_contains "$timeout_log" "[120s]" "success"

# Explicit proxy is honored without leaking credentials; direct retry then
# official source archive fallback complete the install.
reset_case "fallback"
unset HTTP_PROXY ALL_PROXY https_proxy http_proxy all_proxy
export HTTPS_PROXY="http://ambient-proxy.invalid:3128"
export NVRX_GIT_PROXY="http://user:secret@proxy.example:8080"
export FAKE_GIT_MODE=fail
export FAKE_CURL_MODE=success
run_install
[ "$LAST_STATUS" -eq 0 ] || fail "fallback: expected status 0, got $LAST_STATUS: $LAST_OUTPUT"
[ "$(line_count "$FAKE_LOG/git.log")" -eq 3 ] || fail "fallback: expected 3 git calls"
explicit_proxy="http://user:secret@proxy.example:8080"
explicit_env="PROXY=${explicit_proxy}|${explicit_proxy}|${explicit_proxy}|${explicit_proxy}|${explicit_proxy}|${explicit_proxy}|ARGS="
for attempt in 1 2; do
  attempt_log=$(sed -n "${attempt}p" "$FAKE_LOG/git.log")
  assert_contains "$attempt_log" "$explicit_env" "fallback attempt $attempt"
  assert_not_contains "$attempt_log" "ambient-proxy.invalid" "fallback attempt $attempt"
  assert_not_contains "$attempt_log" "[http.proxy=]" "fallback attempt $attempt"
done
direct_log=$(sed -n '3p' "$FAKE_LOG/git.log")
assert_contains "$direct_log" "PROXY=||||||ARGS=" "fallback direct retry"
assert_contains "$direct_log" "[http.proxy=]" "fallback direct retry"
[ "$(line_count "$FAKE_LOG/curl.log")" -eq 1 ] || fail "fallback: expected 1 curl call"
curl_log=$(<"$FAKE_LOG/curl.log")
assert_contains "$curl_log" "$explicit_env" "fallback archive proxy"
assert_contains "$curl_log" "[https://github.com/NVIDIA/nvidia-resiliency-ext/archive/refs/tags/v0.6.0-main.tar.gz]" "fallback archive URL"
assert_contains "$curl_log" "[--max-time][150]" "fallback archive max time"
assert_contains "$curl_log" "[--connect-timeout][20]" "fallback archive connect timeout"
[ "$(line_count "$FAKE_LOG/pip.log")" -eq 1 ] || fail "fallback: expected 1 pip call"
pip_log=$(<"$FAKE_LOG/pip.log")
assert_contains "$pip_log" "BYPASS=0.6.0|BREAK=1|" "fallback dynamic version bypass"
assert_contains "$pip_log" "[${FAKE_WORK_ROOT}/call-4/source]" "fallback extracted source"
assert_contains "$pip_log" "[--no-cache-dir]" "fallback pip"
assert_not_contains "$LAST_OUTPUT" "secret" "fallback output"
assert_not_contains "$LAST_OUTPUT" "proxy.example" "fallback output"
timeout_log=$(<"$FAKE_LOG/timeout.log")
assert_contains "$timeout_log" "[180s]" "fallback archive timeout"

# Clone and archive failures fail closed without invoking pip.
reset_case "failure"
unset NVRX_GIT_PROXY HTTP_PROXY ALL_PROXY https_proxy http_proxy all_proxy
export HTTPS_PROXY="http://env-proxy.invalid:3128"
export FAKE_GIT_MODE=fail
export FAKE_CURL_MODE=fail
run_install
[ "$LAST_STATUS" -eq 1 ] || fail "failure: expected status 1, got $LAST_STATUS"
[ "$(line_count "$FAKE_LOG/git.log")" -eq 3 ] || fail "failure: expected 3 git calls"
for attempt in 1 2; do
  attempt_log=$(sed -n "${attempt}p" "$FAKE_LOG/git.log")
  assert_contains "$attempt_log" "PROXY=http://env-proxy.invalid:3128|||||" "failure attempt $attempt"
  assert_not_contains "$attempt_log" "[http.proxy=]" "failure attempt $attempt"
done
direct_log=$(sed -n '3p' "$FAKE_LOG/git.log")
assert_contains "$direct_log" "PROXY=||||||ARGS=" "failure direct retry"
assert_contains "$direct_log" "[http.proxy=]" "failure direct retry"
[ "$(line_count "$FAKE_LOG/curl.log")" -eq 1 ] || fail "failure: expected 1 curl call"
curl_log=$(<"$FAKE_LOG/curl.log")
assert_contains "$curl_log" "PROXY=http://env-proxy.invalid:3128|||||" "failure archive proxy"
[ ! -e "$FAKE_LOG/pip.log" ] || fail "failure: pip must not run"
assert_contains "$LAST_OUTPUT" "::error::NVRx download failed" "failure gate"

echo "PASS: set_env_cuda.sh NVRx download scenarios"

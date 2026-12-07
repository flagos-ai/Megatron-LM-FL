"""Relax two build-time CUDA version guards so apex compiles against the
TE-FL image's nvcc 13.3 while torch is cu130 (a minor-version mismatch).

1. apex's setup.py version check (the "Pytorch binaries were compiled with
   Cuda 13.0" RuntimeError).
2. torch's cpp_extension._check_cuda_version (same complaint, torch side).

Both edits affect extension compilation checks, including later extension builds.
Applied before `pip install /tmp/apex` (see the Dockerfile).
"""
import ast
import pathlib
import re

APEX_SETUP = "/tmp/apex/setup.py"
GUARD_MSG = "does not match the version used to compile"

# --- 1) apex setup.py: early-return the guard function --------------------
src = pathlib.Path(APEX_SETUP).read_text()
tree = ast.parse(src)
target = None
for node in ast.walk(tree):
    if isinstance(node, ast.FunctionDef):
        for sub in ast.walk(node):
            if isinstance(sub, ast.Constant) and isinstance(sub.value, str) and GUARD_MSG in sub.value:
                target = node
                break
    if target:
        break
assert target, "apex setup.py guard function not found"
first = target.body[0]
lines = src.splitlines(True)
indent = " " * first.col_offset
lines.insert(first.lineno - 1, indent + "return  # nvcc 13.3 vs torch cu130 (build-time guard relax)\n")
pathlib.Path(APEX_SETUP).write_text("".join(lines))
print("apex setup.py guard relaxed in function:", target.name)

# --- 2) torch cpp_extension: early-return _check_cuda_version -------------
import torch.utils.cpp_extension as ce  # noqa: E402

p = pathlib.Path(ce.__file__)
src = p.read_text()
if "BUILD_GUARD_RELAX" in src:
    print("torch cpp_extension already relaxed")
else:
    m = re.search(r"(def _check_cuda_version\([^)]*\)(?:\s*->\s*[^:\n]+)?:\n)", src)
    assert m, "torch _check_cuda_version not found"
    src = src[: m.end()] + "    return  # BUILD_GUARD_RELAX: nvcc 13.3 vs torch cu130\n" + src[m.end() :]
    p.write_text(src)
    print("torch cpp_extension _check_cuda_version relaxed")

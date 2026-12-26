"""Prepare unit fixtures in a container-local directory on runners with partial mounts."""

import hashlib
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

from tests.test_utils.python_scripts.download_unit_tests_dataset import _download_asset

URL = "https://github.com/NVIDIA/Megatron-LM/releases/download/v2.5/tokenizers.zip"
SHA256 = "e58ed690b48958e31e3b1453a9bccb592cf4bb7a3b3ac3938da13dd52d694f9c"
REQUIRED = (
    "tiktoken/tiktoken.vocab.json",
    "tiktoken/tokenizer_metadata.json",
    "megatron/gpt2-vocab.json",
    "megatron/gpt2-merges.txt",
)


def _missing_or_empty(root, required):
    return [
        name
        for name in required
        if not (root / name).is_file() or (root / name).stat().st_size == 0
    ]


def _check_target(target, required):
    if target.is_symlink() or target.is_mount():
        raise RuntimeError(f"Expected a container-local tokenizer directory at {target}")
    if target.exists() and not target.is_dir():
        raise RuntimeError(f"Expected a container-local tokenizer directory at {target}")
    for name in required:
        current = target
        for part in Path(name).parts:
            current = current / part
            if current.is_symlink() or current.is_mount():
                raise RuntimeError(f"Refusing to write through mount or symlink: {current}")
            if current.exists() and current != target / name and not current.is_dir():
                raise RuntimeError(f"Expected a directory at {current}")
            if current == target / name and current.exists() and current.is_dir():
                raise RuntimeError(f"Expected a file at {current}")


def _install(fixtures, target, required):
    missing = _missing_or_empty(fixtures, required)
    if missing:
        raise RuntimeError(f"Tokenizer fixtures missing required files: {', '.join(missing)}")
    _check_target(target, required)
    target.mkdir(parents=True, exist_ok=True)
    for name in required:
        destination = target / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(fixtures / name, destination)
    missing = _missing_or_empty(target, required)
    if missing:
        raise RuntimeError(f"Installed tokenizer fixtures missing files: {', '.join(missing)}")


def prepare(source, target, required):
    """Use complete runner fixtures first. Never extract into a host mount."""
    _check_target(target, required)
    if not _missing_or_empty(target, required):
        print(f"Reusing existing unit tokenizer fixtures in {target}", flush=True)
        return

    if _missing_or_empty(source, required):
        print(f"Unit tokenizer fixtures incomplete in {source}. Fetching {URL}", flush=True)
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory) / "tokenizers.zip"
            # Bounded connect/read timeouts and one retry are handled by the helper.
            _download_asset(URL, archive)
            if hashlib.sha256(archive.read_bytes()).hexdigest() != SHA256:
                raise RuntimeError("Unexpected Megatron v2.5 tokenizers.zip checksum")
            with zipfile.ZipFile(archive) as bundle:
                bundle.extractall(directory)
            _install(Path(directory) / "tokenizers", target, required)
        return

    _install(source, target, required)


if __name__ == "__main__":
    requirements = {"ppu": REQUIRED}
    prepare(
        Path("/home/gitlab-runner/tokenizers"),
        Path("/opt/data/tokenizers"),
        requirements[sys.argv[1]],
    )

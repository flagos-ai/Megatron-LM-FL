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


def prepare(source, target, required):
    """Use complete runner fixtures first. Never extract into a host mount."""
    if target.is_mount() or target.is_symlink():
        raise RuntimeError(f"Expected a container-local tokenizer directory at {target}")
    target.mkdir(parents=True, exist_ok=True)
    if all((source / name).is_file() and (source / name).stat().st_size for name in required):
        for folder in {name.split("/")[0] for name in required}:
            shutil.copytree(source / folder, target / folder, dirs_exist_ok=True)
        return

    print(f"Unit tokenizer fixtures incomplete in {source}. Fetching {URL}", flush=True)
    with tempfile.TemporaryDirectory() as directory:
        archive = Path(directory) / "tokenizers.zip"
        _download_asset(URL, archive)
        if hashlib.sha256(archive.read_bytes()).hexdigest() != SHA256:
            raise RuntimeError("Unexpected Megatron v2.5 tokenizers.zip checksum")
        with zipfile.ZipFile(archive) as bundle:
            bundle.extractall(directory)
        shutil.copytree(Path(directory) / "tokenizers", target, dirs_exist_ok=True)


ILUVATAR_REQUIRED = REQUIRED + (
    "huggingface/config.json",
    "huggingface/tokenizer_config.json",
    "huggingface/tokenizer.json",
    "huggingface/tokenizer_metadata.json",
    "sentencepiece/tokenizer.model",
    "sentencepiece/tokenizer_metadata.json",
    "multimodal/tokenizer.json",
    "multimodal/tokenizer_config.json",
    "megatron/bert-vocab.txt",
)


if __name__ == "__main__":
    requirements = {"ppu": REQUIRED, "iluvatar": ILUVATAR_REQUIRED}
    prepare(
        Path("/home/gitlab-runner/tokenizers"),
        Path("/opt/data/tokenizers"),
        requirements[sys.argv[1]],
    )

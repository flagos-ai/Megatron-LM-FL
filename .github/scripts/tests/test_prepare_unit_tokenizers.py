import hashlib
import importlib.util
import io
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SPEC = importlib.util.spec_from_file_location(
    "prepare_unit_tokenizers", ROOT / ".github/scripts/prepare_unit_tokenizers.py"
)
TOKENIZERS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(TOKENIZERS)


def write_required(root, content):
    for name in TOKENIZERS.REQUIRED:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"{content}:{name}")


def build_zip(entries):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as bundle:
        for name, content in entries.items():
            bundle.writestr(f"tokenizers/{name}", content)
    return stream.getvalue()


class PrepareUnitTokenizersTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source = self.root / "source"
        self.target = self.root / "target"
        self.source.mkdir()

    def test_prepare_uses_complete_source_and_preserves_existing_paths(self):
        write_required(self.source, "source")
        extra_source = self.source / "megatron/extra.txt"
        extra_source.write_text("extra")
        existing = self.target / "megatron/bert-vocab.txt"
        existing.parent.mkdir(parents=True)
        existing.write_text("existing")
        stale = self.target / TOKENIZERS.REQUIRED[0]
        stale.parent.mkdir(parents=True, exist_ok=True)
        stale.write_text("stale")

        with mock.patch.object(TOKENIZERS, "_download_asset", side_effect=AssertionError):
            TOKENIZERS.prepare(self.source, self.target, TOKENIZERS.REQUIRED)
            TOKENIZERS.prepare(self.source, self.target, TOKENIZERS.REQUIRED)

        for name in TOKENIZERS.REQUIRED:
            self.assertEqual((self.target / name).read_text(), f"source:{name}")
        self.assertEqual(existing.read_text(), "existing")

    def test_prepare_reuses_complete_target_on_repeated_run(self):
        write_required(self.target, "existing")
        with mock.patch.object(TOKENIZERS, "_download_asset", side_effect=AssertionError):
            TOKENIZERS.prepare(self.source, self.target, TOKENIZERS.REQUIRED)
        self.assertEqual(
            (self.target / TOKENIZERS.REQUIRED[0]).read_text(), f"existing:{TOKENIZERS.REQUIRED[0]}"
        )

    def test_prepare_uses_zip_fallback_when_source_is_missing_or_empty(self):
        empty = self.source / TOKENIZERS.REQUIRED[0]
        empty.parent.mkdir(parents=True)
        empty.write_text("")
        archive = build_zip({name: f"zip:{name}" for name in TOKENIZERS.REQUIRED})
        digest = hashlib.sha256(archive).hexdigest()

        def download(url, destination):
            self.assertEqual(url, TOKENIZERS.URL)
            destination.write_bytes(archive)

        with (
            mock.patch.object(TOKENIZERS, "SHA256", digest),
            mock.patch.object(TOKENIZERS, "_download_asset", side_effect=download) as downloader,
        ):
            TOKENIZERS.prepare(self.source, self.target, TOKENIZERS.REQUIRED)

        downloader.assert_called_once_with(TOKENIZERS.URL, mock.ANY)
        for name in TOKENIZERS.REQUIRED:
            self.assertEqual((self.target / name).read_text(), f"zip:{name}")

    def test_prepare_rejects_bad_checksum_without_touching_target(self):
        archive = build_zip({name: "zip" for name in TOKENIZERS.REQUIRED})
        self.target.mkdir()
        existing = self.target / "keep.txt"
        existing.write_text("keep")

        def download(url, destination):
            destination.write_bytes(archive)

        with mock.patch.object(TOKENIZERS, "_download_asset", side_effect=download):
            with self.assertRaisesRegex(RuntimeError, "checksum"):
                TOKENIZERS.prepare(self.source, self.target, TOKENIZERS.REQUIRED)

        self.assertEqual(existing.read_text(), "keep")
        for name in TOKENIZERS.REQUIRED:
            self.assertFalse((self.target / name).exists())

    def test_prepare_rejects_zip_with_empty_required_file(self):
        entries = {name: "zip" for name in TOKENIZERS.REQUIRED}
        entries[TOKENIZERS.REQUIRED[1]] = ""
        archive = build_zip(entries)

        def download(url, destination):
            destination.write_bytes(archive)

        with (
            mock.patch.object(TOKENIZERS, "SHA256", hashlib.sha256(archive).hexdigest()),
            mock.patch.object(TOKENIZERS, "_download_asset", side_effect=download),
        ):
            with self.assertRaisesRegex(RuntimeError, "missing required files"):
                TOKENIZERS.prepare(self.source, self.target, TOKENIZERS.REQUIRED)
        self.assertFalse(self.target.exists())

    def test_prepare_rejects_symlink_target_and_required_path(self):
        write_required(self.source, "source")
        self.target.mkdir()
        with mock.patch.object(
            Path, "is_symlink", autospec=True, side_effect=lambda path: path == self.target
        ):
            with self.assertRaisesRegex(RuntimeError, "container-local"):
                TOKENIZERS.prepare(self.source, self.target, TOKENIZERS.REQUIRED)
        self.assertFalse((self.target / TOKENIZERS.REQUIRED[0]).exists())

        (self.target / "tiktoken").mkdir()
        child = self.target / "tiktoken"
        with mock.patch.object(
            Path, "is_symlink", autospec=True, side_effect=lambda path: path == child
        ):
            with self.assertRaisesRegex(RuntimeError, "mount or symlink"):
                TOKENIZERS.prepare(self.source, self.target, TOKENIZERS.REQUIRED)
        self.assertFalse((self.target / TOKENIZERS.REQUIRED[0]).exists())

    def test_prepare_rejects_mounted_target(self):
        write_required(self.source, "source")
        self.target.mkdir()
        with mock.patch.object(
            Path, "is_mount", autospec=True, side_effect=lambda path: path == self.target
        ):
            with self.assertRaisesRegex(RuntimeError, "container-local"):
                TOKENIZERS.prepare(self.source, self.target, TOKENIZERS.REQUIRED)
        self.assertFalse((self.target / TOKENIZERS.REQUIRED[0]).exists())


if __name__ == "__main__":
    unittest.main()

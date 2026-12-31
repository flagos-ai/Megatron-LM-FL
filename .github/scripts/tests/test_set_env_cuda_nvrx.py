import os
import shutil
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SHELL_TEST = ROOT / "test_set_env_cuda_nvrx.sh"


def find_bash():
    candidates = [os.environ.get("NVRX_TEST_BASH"), shutil.which("bash")]
    if os.name == "nt":
        candidates.extend(
            [r"C:\Program Files\Git\bin\bash.exe", r"C:\Program Files\Git\usr\bin\bash.exe"]
        )
    else:
        candidates.extend(["/bin/bash", "/usr/bin/bash"])

    for candidate in candidates:
        if not candidate or not Path(candidate).exists():
            continue
        try:
            probe = subprocess.run(
                [candidate, "--version"], capture_output=True, text=True, timeout=10
            )
        except (OSError, subprocess.SubprocessError):
            continue
        if probe.returncode == 0 and "GNU bash" in probe.stdout:
            return candidate
    return None


class SetEnvCudaNvrxTests(unittest.TestCase):
    def test_nvrx_download_scenarios(self):
        bash = find_bash()
        if not bash:
            self.skipTest("GNU bash is required for the NVRx shell regression test")

        result = subprocess.run(
            [bash, str(SHELL_TEST)], capture_output=True, text=True, timeout=120
        )
        self.assertEqual(
            result.returncode,
            0,
            f"shell test failed\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}",
        )
        self.assertIn("PASS: set_env_cuda.sh NVRx download scenarios", result.stdout)


if __name__ == "__main__":
    unittest.main()

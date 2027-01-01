"""Exercise deployment configuration locally, without contacting cloud APIs or running as root."""

from __future__ import annotations

import base64
import os
import secrets
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def bash() -> str:
    if os.name == "nt":
        git_bash = Path(os.environ["PROGRAMFILES"]) / "Git/bin/bash.exe"
        if git_bash.is_file():
            return str(git_bash)
    if binary := shutil.which("bash"):
        return binary
    pytest.skip("Bash is unavailable")


@pytest.mark.parametrize("public", ["0", "1", "invalid"])
@pytest.mark.parametrize("weak", [False, True])
def test_cloud_run_pins_valid_secret_without_disclosing_it(public: str, weak: bool):
    token = "change-me" if weak else secrets.token_urlsafe(32)
    encoded = base64.urlsafe_b64encode(token.encode()).decode()
    mock = """
python3() { "$PYTHON" "$@"; }
gcloud() {
    echo "command $*" >&2
    if [[ $1 == secrets ]]; then printf '%s' "$FAKE_SECRET"; fi
    if [[ $1 == builds ]]; then cat >/dev/null; fi
}
source deploy/gcp-gpu-worker/deploy_cloud_run_gpu.sh
"""
    result = subprocess.run(
        [bash(), "-c", mock], cwd=ROOT, capture_output=True, text=True,
        env={**os.environ, "PYTHON": Path(sys.executable).as_posix(), "FAKE_SECRET": encoded,
             "PUBLIC_INGRESS": public, "WORKER_TOKEN_SECRET": "worker", "WORKER_TOKEN_VERSION": "12",
             "PROJECT_ID": "mock-project"},
    )
    output = result.stdout + result.stderr
    assert token not in output and encoded not in output
    if weak or public == "invalid":
        assert result.returncode != 0
        assert "command builds" not in output
        assert "command run deploy" not in output
    else:
        assert result.returncode == 0, output
        assert "--set-secrets=PORTRAIT_CRAFT_WORKER_TOKEN=worker:12" in output
        assert "--invoker-iam-check" in output
        assert ("--allow-unauthenticated" in output) == (public == "1")
        assert ("--no-allow-unauthenticated" in output) == (public == "0")

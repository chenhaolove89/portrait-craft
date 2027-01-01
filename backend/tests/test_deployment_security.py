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
        [bash(), "-c", mock],
        cwd=ROOT,
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "PYTHON": Path(sys.executable).as_posix(),
            "FAKE_SECRET": encoded,
            "PUBLIC_INGRESS": public,
            "WORKER_TOKEN_SECRET": "worker",
            "WORKER_TOKEN_VERSION": "12",
            "PROJECT_ID": "mock-project",
        },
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


@pytest.fixture
def installer(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "deploy/oracle-telemetry"))
    import configure_caddy

    return configure_caddy


def test_caddy_keeps_existing_sites_and_backs_up_exactly_once(tmp_path, installer, monkeypatch):
    root = tmp_path / "Caddyfile"
    original = b"# private service\r\napp.example.org {\r\n\treverse_proxy localhost:9010\r\n}\r\n"
    root.write_bytes(original)
    validated = []

    def caddy(command, path):
        if command == "adapt":
            return b'{"routes":[{"match":[{"host":["app.example.org"]}]}]}'
        assert command == "validate"
        validated.append(path.read_bytes())
        return b""

    monkeypatch.setattr(installer, "_caddy", caddy)
    for _ in range(2):
        installer.configure(root, "events.example.org", 8900)
    assert root.read_bytes() == original + b"\nimport portrait-craft-telemetry.caddy\n"
    assert validated == [root.read_bytes()] * 2
    assert [p.read_bytes() for p in tmp_path.glob("*.bak")] == [original]
    fragment = (tmp_path / "portrait-craft-telemetry.caddy").read_text()
    assert "events.example.org {" in fragment
    assert "output discard" in fragment and "max_size 4096" in fragment
    # Caddy handles an oversized request before the ASGI middleware can set headers.
    error_handler = fragment.split("handle_errors {", 1)[1].split("respond", 1)[0]
    assert 'Cache-Control "no-store"' in error_handler
    assert 'X-Content-Type-Options "nosniff"' in error_handler


def test_caddy_conflicts_and_validation_failure_never_overwrite(tmp_path, installer, monkeypatch):
    root = tmp_path / "Caddyfile"
    root.write_text("import other.caddy\n")
    snippet = tmp_path / "portrait-craft-telemetry.caddy"
    for host in ["events.example.org", "*.example.org"]:
        monkeypatch.setattr(
            installer, "_caddy", lambda *_args, host=host: '{"host":["' + host + '"]}'
        )
        with pytest.raises(ValueError):
            installer.configure(root, "events.example.org", 8900)
        assert not snippet.exists()

    def fail(command, path):
        if command == "adapt":
            return b"{}"
        raise subprocess.CalledProcessError(1, ["caddy", "validate"])

    monkeypatch.setattr(installer, "_caddy", fail)
    with pytest.raises(subprocess.CalledProcessError):
        installer.configure(root, "events.example.org", 8900)
    assert not snippet.exists()
    snippet.write_text("owned by someone else")
    with pytest.raises(ValueError):
        installer.configure(root, "events.example.org", 8900)
    assert snippet.read_text() == "owned by someone else"
    assert root.read_text() == "import other.caddy\n"


def test_real_caddy_when_installed(tmp_path, installer):
    if not shutil.which("caddy"):
        pytest.skip("Caddy not available")
    root = tmp_path / "Caddyfile"
    root.write_text("import other.caddy\n")
    other = tmp_path / "other.caddy"
    other.write_text("app.example.org {\n respond 204\n}\n")
    with pytest.raises(ValueError):
        installer.configure(root, "app.example.org", 8900)
    installer.configure(root, "events.example.org", 8900)
    installer.configure(root, "events.example.org", 8900)
    output = installer._caddy("adapt", root)
    assert b"events.example.org" in output and b"app.example.org" in output


@pytest.mark.skipif(os.name == "nt", reason="Linux systemd environment ownership and mode")
def test_receiver_env_is_private_idempotent_and_not_sourced(tmp_path, installer, capsys):
    import configure_env

    path = tmp_path / "env"
    args = (
        "prepare",
        str(path),
        "events.example.org",
        "caddy",
        "8900",
        "/data/portrait-craft-flywheel",
        "5",
        "30",
    )
    configure_env.main(*args)
    original = path.read_text()
    assert path.stat().st_mode & 0o777 == 0o600
    configure_env.main(*args)
    assert path.read_text() == original
    output = capsys.readouterr().out
    for line in original.splitlines():
        if "_TOKEN=" in line:
            assert line.split("=")[1] not in output
    path.write_text(original + "malformed=1\n")
    with pytest.raises(SystemExit):
        configure_env.main(*args)
    assert path.read_text() == original + "malformed=1\n"

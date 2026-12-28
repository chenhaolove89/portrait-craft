from __future__ import annotations

import socket

import pytest


@pytest.fixture(autouse=True)
def _isolate_user_models_dir(
    tmp_path_factory: pytest.TempPathFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep test suite isolated from real multi-GB ONNX weights in %LOCALAPPDATA%."""
    isolated = tmp_path_factory.mktemp("isolated_models")
    monkeypatch.setenv("PORTRAIT_CRAFT_MODELS_DIR", str(isolated))


@pytest.fixture
def telemetry_example_dns(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give the in-process telemetry transports deterministic public example hosts."""
    lookup = socket.getaddrinfo

    def resolve(host, port, *args, **kwargs):
        if host in {"official.example.com", "attacker.example.com", "flywheel.oracle.example.com"}:
            return [(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", ("93.184.216.34", port))]
        return lookup(host, port, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", resolve)

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _isolate_user_models_dir(
    tmp_path_factory: pytest.TempPathFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep test suite isolated from real multi-GB ONNX weights in %LOCALAPPDATA%."""
    isolated = tmp_path_factory.mktemp("isolated_models")
    monkeypatch.setenv("PORTRAIT_CRAFT_MODELS_DIR", str(isolated))

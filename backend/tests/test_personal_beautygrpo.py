from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from portrait_craft.ai_runtime.manager import ModelManager
from portrait_craft.api import personal_models
from portrait_craft.api.app import create_app
from portrait_craft.compute.beautygrpo_preview import BeautyGRPOComparison
from portrait_craft.compute.local_provider import LocalComputeProvider
from portrait_craft.core.precision import WorkingImage
from portrait_craft.retouch import beautygrpo_runtime
from portrait_craft.runtime import create_container

_API = "/api/models/personal/beautygrpo"
_ADMIN_TOKEN = "test-only-private-admin-token-32-characters"


@pytest.fixture
def local_app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(personal_models, "sys", SimpleNamespace(platform="win32"))
    local = LocalComputeProvider(model_manager=ModelManager(models_dir=tmp_path / "models"))
    return create_app(
        create_container(
            local_compute=local,
            asset_dir=tmp_path / "luts",
            review_dir=tmp_path / "reviews",
            project_dir=tmp_path / "projects",
            jobs_db=tmp_path / "jobs.sqlite3",
            collaboration_db=tmp_path / "collaboration.sqlite3",
        ),
        review_admin_token=_ADMIN_TOKEN,
        require_admin_token=False,
    )


def test_personal_model_registration_and_photo_confirmation(
    local_app, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    invalid = tmp_path / "invalid"
    invalid.mkdir()
    verified = []
    compared = []

    def verify(path: Path):
        if path != bundle:
            raise ValueError("Unexpected package")
        verified.append(path)

    async def render(input_path, preset, _guide):
        compared.append((input_path, preset.name))
        before = WorkingImage.from_image(Image.new("RGB", (36, 32), (178, 120, 110)))
        after = WorkingImage.from_image(Image.new("RGB", (36, 32), (174, 122, 114)))
        return BeautyGRPOComparison(before, after, 1, True)

    monkeypatch.setattr(personal_models, "LocalBeautyGRPO", verify)
    monkeypatch.setattr(personal_models, "windows_bundle_present", lambda path: path == bundle)
    monkeypatch.setattr(local_app.state.container.pipeline, "render_personal_beautygrpo", render)
    with TestClient(local_app, base_url="http://127.0.0.1", client=("127.0.0.1", 41000)) as client:
        before = client.get("/api/models").json()
        assert before["personal_beautygrpo"]["state"] == "needs_bundle"
        configured = client.put(_API, json={"bundle_path": str(bundle)})
        assert configured.json() == {"state": "ready", "bundle_path": str(bundle)}
        assert client.put(_API, json={"bundle_path": str(invalid)}).status_code == 422
        after = client.get("/api/models").json()
        assert after["personal_beautygrpo"] == configured.json()
        assert before["acceleration"]["runtime_config"] == after["acceleration"]["runtime_config"]
        assert verified == [bundle]

        payload = {"input_path": str(tmp_path / "portrait.png"), "preset": "natural_portrait"}
        for confirmation in ({}, {"adult_confirmed": False}, {"adult_confirmed": "true"}):
            assert client.post(_API + "/compare", json=payload | confirmation).status_code == 422
        confirmed = payload | {"adult_confirmed": True}
        assert not client.post(_API + "/compare", json=confirmed | {"preset": "child_safe"}).json()["applied"]
        for protected_role in ("child", "senior"):
            protected = confirmed | {"face_edits": [
                {"face_index": 0, "overrides": {"subject_role_override": protected_role}},
            ]}
            assert not client.post(_API + "/compare", json=protected).json()["applied"]
        assert compared == []

        response = client.post(_API + "/compare", json=confirmed)
        assert response.status_code == 200
        assert response.headers["Cache-Control"] == "no-store"
        result = response.json()
        assert result["applied"]
        assert result["baseline"].startswith("data:image/png;base64,")
        assert result["evaluated"].startswith("data:image/png;base64,")
        assert result["baseline"] != result["evaluated"]
        assert compared == [(payload["input_path"], "natural_portrait")]


@pytest.mark.parametrize(("client_ip", "host", "headers"), [
    ("192.0.2.1", "127.0.0.1", {}),
    ("127.0.0.1", "photos.example.test", {}),
    ("127.0.0.1", "127.0.0.1", {"Origin": "https://photos.example.test"}),
    ("127.0.0.1", "127.0.0.1", {"X-Portrait-Craft-Client": "mobile-p2p"}),
])
def test_personal_model_stays_local(local_app, client_ip, host, headers) -> None:
    with TestClient(
        local_app, base_url=f"http://{host}", client=(client_ip, 41000),
        headers=headers | {"X-Review-Admin-Token": _ADMIN_TOKEN},
    ) as client:
        catalog = client.get("/api/models")
        assert catalog.status_code == 200
        assert "personal_beautygrpo" not in catalog.json()
        assert client.put(_API, json={"bundle_path": "bundle"}).status_code == 403
        assert client.post(
            _API + "/compare", json={"input_path": "portrait.png", "adult_confirmed": True},
        ).status_code == 403


def test_windows_bundle_checks_all_runtime_libraries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = tmp_path / "runtime" / "cuda"
    runtime.mkdir(parents=True)
    pinned = {"sd-cli.exe": b"Pinned CLI", "cublasLt64_12.dll": b"Pinned CUDA library"}
    for name, contents in pinned.items():
        (runtime / name).write_bytes(contents)
    monkeypatch.setattr(beautygrpo_runtime, "os", SimpleNamespace(name="nt", environ={}))
    monkeypatch.setattr(beautygrpo_runtime, "_WEIGHTS", {})
    monkeypatch.setattr(beautygrpo_runtime, "_WINDOWS_BINARIES", {
        name: hashlib.sha256(contents).hexdigest() for name, contents in pinned.items()
    })
    assert beautygrpo_runtime.LocalBeautyGRPO(tmp_path).cli == runtime / "sd-cli.exe"
    (runtime / "cublasLt64_12.dll").write_bytes(b"Changed library")
    with pytest.raises(ValueError, match=r"cublasLt64_12\.dll"):
        beautygrpo_runtime.LocalBeautyGRPO(tmp_path)
    (runtime / "unverified.dll").write_bytes(b"Unexpected library")
    with pytest.raises(ValueError, match=r"unverified\.dll"):
        beautygrpo_runtime.LocalBeautyGRPO(tmp_path)

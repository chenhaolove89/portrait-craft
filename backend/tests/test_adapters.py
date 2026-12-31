"""Tests for PhotoCraft, darktable, and LightCraft adapter command building & execution."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import tifffile

from portrait_craft.adapters.darktable import DarktableAdapter
from portrait_craft.adapters.lightcraft import LightCraftAdapter
from portrait_craft.adapters.photocraft import PhotoCraftAdapter
from portrait_craft.core.models import LayerPlan


class _FakeProcess:
    def __init__(self, returncode: int, stdout: bytes = b"", stderr: bytes = b"") -> None:
        self.returncode = returncode
        self._stdout = stdout
        self._stderr = stderr
        self.pid = 4321

    async def communicate(self, input: bytes | None = None) -> tuple[bytes, bytes]:
        self.received_input = input
        return self._stdout, self._stderr


@pytest.mark.parametrize("cancel", [False, True])
async def test_cli_reaps_timed_out_or_cancelled_exports(
    monkeypatch: pytest.MonkeyPatch, cancel: bool,
) -> None:
    started = asyncio.Event()
    calls = []

    class BusyProcess:
        returncode: int | None = None

        async def communicate(self, input=None):
            if self.returncode is None:
                calls.append("started")
                started.set()
                await asyncio.Event().wait()
            calls.append("drained")
            return b"", b""

        def kill(self):
            assert self.returncode is None
            self.returncode = -1
            calls.append("killed")

    async def launch(*args, **kwargs):
        return BusyProcess()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", launch)
    task = asyncio.create_task(
        PhotoCraftAdapter().run_command(["test-cli"], timeout=10.0 if cancel else 0.01)
    )
    await asyncio.wait_for(started.wait(), timeout=1.0)
    if cancel:
        task.cancel()
    with pytest.raises(asyncio.CancelledError if cancel else TimeoutError):
        await task
    assert calls == ["started", "killed", "drained"]


def test_photocraft_command_builders_and_inplace_refusal(tmp_path: Path) -> None:
    fake_cli = tmp_path / "photocraft-cli.exe"
    fake_cli.write_text("stub")
    fake_gui = tmp_path / "photocraft.exe"
    fake_gui.write_text("stub")

    adapter = PhotoCraftAdapter(cli_path=fake_cli, gui_path=fake_gui)
    assert adapter.discover_cli() == fake_cli
    assert adapter.discover_gui() == fake_gui

    in_file = tmp_path / "in" / "portrait.png"
    out_file = tmp_path / "out" / "portrait.psd"

    run_cmd = adapter.build_run_command(
        in_file,
        out_file,
        commands=[("layer.new.layer", {"name": "Skin"})],
        quality=95,
    )
    assert "--in-place" not in run_cmd
    assert run_cmd[-2:] == ["--out", str(out_file)]

    with pytest.raises(ValueError, match="Refusing in-place"):
        adapter.build_run_command(in_file, in_file)

    serve_cmd = adapter.build_serve_command(
        read_roots=[in_file.parent],
        write_root=out_file.parent,
    )
    assert "--automation-read-root" in serve_cmd
    assert "--automation-write-root" in serve_cmd


async def test_photocraft_serve_rpc_and_open_editor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_cli = tmp_path / "photocraft-cli.exe"
    fake_cli.write_text("stub")
    fake_gui = tmp_path / "photocraft.exe"
    fake_gui.write_text("stub")

    launched_cmds: list[list[str]] = []

    def fake_launcher(cmd: list[str]) -> Any:
        launched_cmds.append(cmd)

        class _Proc:
            pid = 9999

        return _Proc()

    adapter = PhotoCraftAdapter(cli_path=fake_cli, gui_path=fake_gui, launcher=fake_launcher)

    base_png = tmp_path / "in" / "base.png"
    retouch_png = tmp_path / "in" / "retouch.png"
    base_png.parent.mkdir()
    base_png.write_bytes(b"png")
    retouch_png.write_bytes(b"png")
    psd_out = tmp_path / "out" / "final.psd"

    rpc_stdout = "\n".join(
        [
            json.dumps({"id": "open_base", "ok": True, "result": {}}),
            json.dumps({"id": "place_retouch", "ok": True, "result": {}}),
            json.dumps({"id": "save_psd", "ok": True, "result": {"path": str(psd_out)}}),
            json.dumps({"id": "close_doc", "ok": True, "result": {}}),
        ]
    ).encode("utf-8")

    captured_exec: list[tuple[Any, ...]] = []

    async def fake_exec(*args: Any, **kwargs: Any) -> _FakeProcess:
        captured_exec.append(args)
        psd_out.parent.mkdir(parents=True, exist_ok=True)
        psd_out.write_bytes(b"8BPS-stub")
        return _FakeProcess(0, stdout=rpc_stdout)

    monkeypatch.setattr("asyncio.create_subprocess_exec", fake_exec)

    res = await adapter.assemble_layered_psd(
        base_image_path=base_png,
        retouched_image_path=retouch_png,
        output_psd_path=psd_out,
        layer_plans=[LayerPlan(name="Skin", kind="retouch_skin")],
    )
    assert res["rpc_steps"] == 4
    assert psd_out.exists()
    assert "serve" in captured_exec[0]

    launch = adapter.open_in_photocraft(psd_out)
    assert launch["launched"] is True
    assert launch["pid"] == 9999
    assert launched_cmds == [[str(fake_gui), str(psd_out)]]


async def test_darktable_command_and_develop_mock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_dt = tmp_path / "darktable-cli.exe"
    fake_dt.write_text("stub")
    adapter = DarktableAdapter(cli_path=fake_dt)

    raw_file = tmp_path / "raw" / "DSC001.ARW"
    raw_file.parent.mkdir()
    raw_file.write_bytes(b"raw")
    xmp_file = tmp_path / "raw" / "DSC001.ARW.xmp"
    xmp_file.write_text("<xmp/>")
    tiff_out = tmp_path / "work" / "DSC001_raw.tif"

    cmd = adapter.build_tiff_command(
        raw_file,
        tiff_out,
        xmp_path=xmp_file,
        style="natural_family",
    )
    assert cmd[0] == str(fake_dt)
    assert cmd[1:4] == [
        raw_file.resolve().as_posix(),
        xmp_file.resolve().as_posix(),
        tiff_out.resolve().as_posix(),
    ]
    assert "--out-ext" in cmd and "tif" in cmd
    assert "--style" in cmd and "natural_family" in cmd
    assert cmd[cmd.index("--icc-type") + 1] == "SRGB"
    assert "plugins/imageio/storage/overwrite=1" in cmd
    assert "plugins/imageio/format/tiff/bpp=16" in cmd

    with pytest.raises(ValueError, match="Refusing to write darktable intermediate TIFF"):
        adapter.build_tiff_command(raw_file, raw_file.parent / "DSC001.tif")

    async def fake_exec(*args: Any, **kwargs: Any) -> _FakeProcess:
        staged_tiff = Path(args[3])
        assert staged_tiff.parent != raw_file.parent
        assert staged_tiff != tiff_out
        tifffile.imwrite(staged_tiff, np.zeros((4, 4, 3), dtype=np.uint16), photometric="rgb")
        return _FakeProcess(0, stdout=b"exported")

    monkeypatch.setattr("asyncio.create_subprocess_exec", fake_exec)
    developed = await adapter.develop_to_tiff(raw_file, tiff_out, xmp_path=xmp_file)
    assert developed == tiff_out
    assert tiff_out.exists()


async def test_lightcraft_stub_adapter(tmp_path: Path) -> None:
    stub = LightCraftAdapter()
    info = await stub.doctor()
    assert info["tool"] == "lightcraft"
    assert info["available"] is False
    assert info["status"] == "planned"
    with pytest.raises(NotImplementedError):
        await stub.develop_to_tiff(tmp_path / "a.arw", tmp_path / "b.tif")

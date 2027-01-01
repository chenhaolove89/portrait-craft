"""One-click self-check & smoke-test CLI for Portrait-Craft Cloud GPU Slot Worker.

Supports both:
  1. Local / Colab environment check + in-memory ASGI loopback smoke test:
       python -m cloud_worker.self_check --local
  2. Live remote Cloudflare Tunnel / GPU server check:
       python -m cloud_worker.self_check --url https://xxxx.trycloudflare.com [--smoke-slot matte]
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import os
import secrets
import sys
import time
from io import BytesIO
from typing import Any

import httpx
import numpy as np
from PIL import Image

from cloud_worker.model_registry import (
    CloudGpuInfo,
    CloudSlotSpec,
    SlotInferenceOutput,
    probe_cloud_gpu,
)
from cloud_worker.server import create_worker_app

REQUIRED_PACKAGES: tuple[str, ...] = ("fastapi", "uvicorn", "httpx", "PIL", "numpy", "python_multipart")
ML_PACKAGES: tuple[str, ...] = ("torch", "diffusers", "transformers", "accelerate", "huggingface_hub")


def check_installed_packages() -> dict[str, bool]:
    """Check whether core web and PyTorch/diffusers ML packages are importable."""
    status: dict[str, bool] = {}
    for pkg in (*REQUIRED_PACKAGES, *ML_PACKAGES):
        status[pkg] = importlib.util.find_spec(pkg) is not None
    return status


async def run_local_self_check(
    *,
    gpu_info: CloudGpuInfo | None = None,
    commercial_only: bool | None = None,
) -> dict[str, Any]:
    """Run hardware probe, package audit, and in-memory ASGI loopback smoke tests."""
    gpu = gpu_info or probe_cloud_gpu()
    packages = check_installed_packages()
    token = secrets.token_urlsafe(32)

    def _smoke_matte(
        spec: CloudSlotSpec,
        image: Image.Image,
        _mask: Image.Image | None,
        _refs: list[Image.Image],
        _params: dict[str, Any],
    ) -> SlotInferenceOutput:
        w, h = image.size
        alpha = np.full((h, w), 65535, dtype=np.uint16)
        return SlotInferenceOutput(
            image=Image.fromarray(alpha),
            output_kind="mask16",
            metadata={"smoke": True, "model_id": spec.model_id},
        )

    def _smoke_edit(
        spec: CloudSlotSpec,
        image: Image.Image,
        _mask: Image.Image | None,
        refs: list[Image.Image],
        _params: dict[str, Any],
    ) -> SlotInferenceOutput:
        return SlotInferenceOutput(
            image=image.convert("RGB"),
            output_kind="rgb",
            metadata={"smoke": True, "model_id": spec.model_id, "ref_count": len(refs)},
        )

    worker = create_worker_app(
        auth_token=token,
        commercial_only=commercial_only,
        gpu_info=gpu,
        custom_runners={"matte": _smoke_matte, "generative_edit": _smoke_edit},
    )

    checks: dict[str, Any] = {}
    headers = {"Authorization": f"Bearer {token}"}
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=worker),
        base_url="http://127.0.0.1:8765",
    ) as client:
        # 1. Health endpoint
        r_health = await client.get("/v1/health", headers=headers)
        checks["health"] = r_health.status_code == 200 and r_health.json().get("status") == "ready"

        # 2. Auth enforcement (rejects missing token)
        r_unauth = await client.get("/v1/capabilities")
        checks["auth_enforced"] = r_unauth.status_code == 401

        # 3. Capabilities discovery
        r_caps = await client.get("/v1/capabilities", headers=headers)
        caps = r_caps.json() if r_caps.status_code == 200 else {}
        checks["capabilities"] = r_caps.status_code == 200
        slots = caps.get("slots", [])

        # 4. Binary multipart matte smoke test (if a matte slot is eligible for this GPU)
        slot_names = {s["slot"] for s in slots}
        if "matte" in slot_names:
            buf = BytesIO()
            Image.new("RGB", (32, 32), (120, 110, 100)).save(buf, format="PNG")
            r_matte = await client.post(
                "/v1/slots/matte",
                headers=headers,
                files={"image": ("smoke.png", buf.getvalue(), "image/png")},
                data={"params": json.dumps({"input_size": 1024})},
            )
            checks["matte_roundtrip"] = r_matte.status_code == 200 and len(r_matte.content) > 0
        else:
            checks["matte_roundtrip"] = "skipped_low_vram"

        # 5. Multi-reference upload smoke test (2 extra refs)
        if "generative_edit" in slot_names:
            img_buf = BytesIO()
            Image.new("RGB", (32, 32), (100, 100, 100)).save(img_buf, format="PNG")
            ref_buf = BytesIO()
            Image.new("RGB", (16, 16), (200, 150, 120)).save(ref_buf, format="PNG")
            r_edit = await client.post(
                "/v1/slots/generative_edit",
                headers=headers,
                files=[
                    ("image", ("src.png", img_buf.getvalue(), "image/png")),
                    ("ref_1", ("ref1.png", ref_buf.getvalue(), "image/png")),
                    ("ref_2", ("ref2.png", ref_buf.getvalue(), "image/png")),
                ],
                data={"params": json.dumps({"prompt": "smoke check"})},
            )
            meta_hdr = json.loads(r_edit.headers.get("X-Slot-Metadata", "{}"))
            checks["multi_ref_roundtrip"] = (
                r_edit.status_code == 200 and meta_hdr.get("ref_count") == 2
            )
        else:
            checks["multi_ref_roundtrip"] = "skipped_low_vram"

        # 6. Explicit VRAM unload check
        r_unload = await client.post("/v1/unload", headers=headers, json={})
        checks["unload"] = r_unload.status_code == 200 and bool(r_unload.json().get("ok"))

    all_passed = all(v is True or isinstance(v, str) for v in checks.values())
    return {
        "mode": "local",
        "ok": all_passed,
        "gpu": {
            "name": gpu.name,
            "vram_total_mb": gpu.vram_total_mb,
            "vram_free_mb": gpu.vram_free_mb,
            "cloud_tier": gpu.cloud_tier,
            "tier_code": gpu.tier_code,
            "resident_mode": gpu.resident_mode,
        },
        "commercial_only": worker.state.slot_manager.commercial_only,
        "packages": packages,
        "unlocked_slot_count": len(slots),
        "unlocked_models": [
            {
                "slot": s["slot"],
                "model_id": s["model_id"],
                "license_tier": s["license_tier"],
                "license": s["license"],
            }
            for s in slots
        ],
        "checks": checks,
    }


async def run_remote_self_check(
    base_url: str,
    *,
    token: str = "",
    smoke_slot: str | None = None,
    timeout: float = 30.0,
) -> dict[str, Any]:
    """Probe a live remote Cloud Slot Worker over HTTPS (e.g. Cloudflare Quick Tunnel)."""
    url = base_url.rstrip("/")
    if token and httpx.URL(url).scheme != "https" and httpx.URL(url).host not in {"localhost", "127.0.0.1", "::1"}:
        raise ValueError("A remote Worker requires HTTPS.")
    headers: dict[str, str] = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    t0 = time.perf_counter()
    async with httpx.AsyncClient(base_url=url, timeout=timeout) as client:
        r_health = await client.get("/v1/health", headers=headers)
        r_caps = await client.get("/v1/capabilities", headers=headers)
        caps_ok = r_caps.status_code == 200
        caps = r_caps.json() if caps_ok else {}

        smoke_result: dict[str, Any] | None = None
        if smoke_slot and caps_ok:
            buf = BytesIO()
            Image.new("RGB", (64, 64), (130, 115, 105)).save(buf, format="PNG")
            st0 = time.perf_counter()
            r_slot = await client.post(
                f"/v1/slots/{smoke_slot}",
                headers=headers,
                files={"image": ("smoke.png", buf.getvalue(), "image/png")},
                data={"params": json.dumps({"input_size": 512})},
            )
            smoke_result = {
                "slot": smoke_slot,
                "status_code": r_slot.status_code,
                "ok": r_slot.status_code == 200 and len(r_slot.content) > 0,
                "model_id": r_slot.headers.get("X-Slot-Model-Id", ""),
                "elapsed_ms": round((time.perf_counter() - st0) * 1000.0, 2),
                "bytes": len(r_slot.content),
            }

    total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    ok = r_health.status_code == 200 and caps_ok and (smoke_result is None or smoke_result["ok"])
    return {
        "mode": "remote",
        "ok": ok,
        "base_url": url,
        "latency_ms": total_ms,
        "health_status": r_health.status_code,
        "capabilities_status": r_caps.status_code,
        "capabilities": caps if caps_ok else None,
        "smoke": smoke_result,
    }


def _format_report(report: dict[str, Any]) -> str:
    if report["mode"] == "local":
        gpu = report["gpu"]
        lines = [
            "=== Portrait-Craft Cloud Slot Worker 本地自检报告 ===",
            f"状态          : {'PASS' if report['ok'] else 'FAIL'}",
            f"GPU           : {gpu['name']} ({gpu['vram_total_mb']} MB)",
            f"自动云端档位  : {gpu['tier_code']} ({gpu['cloud_tier']} · "
            f"{'热驻留' if gpu['resident_mode'] else '按需换出'})",
            f"已解锁模型数  : {report['unlocked_slot_count']} (commercial_only={report['commercial_only']})",
            "依赖包检测    : "
            + ", ".join(f"{k}={'OK' if v else 'MISS'}" for k, v in report["packages"].items()),
            "环回测试      : "
            + ", ".join(f"{k}={v}" for k, v in report["checks"].items()),
        ]
        if report["unlocked_models"]:
            lines.append("已解锁槽位模型:")
            for m in report["unlocked_models"]:
                lines.append(f"  - [{m['slot']}] {m['model_id']} ({m['license_tier']} · {m['license']})")
        return "\n".join(lines)

    lines = [
        "=== Portrait-Craft Cloud Slot Worker 远端连通自检 ===",
        f"状态          : {'PASS' if report['ok'] else 'FAIL'}",
        f"隧道地址      : {report['base_url']} ({report['latency_ms']} ms)",
        f"Health / Caps : HTTP {report['health_status']} / HTTP {report['capabilities_status']}",
    ]
    caps = report.get("capabilities")
    if isinstance(caps, dict):
        lines.append(
            f"远端显卡      : {caps.get('tier_code')} · {caps.get('gpu_name')} "
            f"({caps.get('vram_total_mb')} MB · slots={len(caps.get('slots', []))})"
        )
    if report.get("smoke"):
        sm = report["smoke"]
        lines.append(
            f"实测槽位      : {sm['slot']} -> HTTP {sm['status_code']} "
            f"(model={sm['model_id']}, {sm['bytes']} bytes, {sm['elapsed_ms']} ms)"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Portrait-Craft Cloud Slot Worker 一键自检工具")
    parser.add_argument("--local", action="store_true", help="运行本机/Colab GPU 检测与内存 ASGI 环回冒烟测试")
    parser.add_argument("--url", type=str, default="", help="检测已启动的远端 Cloud Worker HTTPS 地址")
    parser.add_argument("--token", type=str, default=os.getenv("PORTRAIT_CRAFT_CLOUD_TOKEN", ""), help="远端 Worker Bearer Token")
    parser.add_argument("--smoke-slot", type=str, default=None, help="对远端指定槽位发送合成图进行实测（如 matte）")
    parser.add_argument("--commercial-only", action=argparse.BooleanOptionalAction, default=None, help="仅检查纯商用合规模型")
    parser.add_argument("--json", action="store_true", dest="as_json", help="输出 JSON 格式结果")
    args = parser.parse_args(argv)

    if args.url:
        report = asyncio.run(
            run_remote_self_check(args.url, token=args.token, smoke_slot=args.smoke_slot)
        )
    else:
        report = asyncio.run(run_local_self_check(commercial_only=args.commercial_only))

    if args.as_json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(_format_report(report))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

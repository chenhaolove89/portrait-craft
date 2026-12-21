#!/usr/bin/env python3
"""Automated Commercial Edition Compliance Gate & Pure-Baseline Verification Tool.

Run from repository root:
    uv --directory backend run python ../scripts/commercial_compliance_gate.py
    uv --directory backend run python ../scripts/commercial_compliance_gate.py --json-out report.json
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_SRC = REPO_ROOT / "backend" / "src"
if str(BACKEND_SRC) not in sys.path:
    sys.path.insert(0, str(BACKEND_SRC))

from portrait_craft.ai_runtime.cloud_slot_bridge import CloudSlotBridge  # noqa: E402
from portrait_craft.ai_runtime.manifest import (  # noqa: E402
    load_builtin_manifest,
    validate_commercial_compliance,
)
from portrait_craft.api.app import create_app  # noqa: E402
from portrait_craft.compute.cloud_provider import (  # noqa: E402
    CloudCapabilities,
    CloudComputeProvider,
    CloudSlotModelInfo,
)
from portrait_craft.retouch.foundation_vision import (  # noqa: E402
    FIVEK_RESEARCH_MICRO_MODELS,
    BuiltinMicroModelSuite,
    builtin_micro_models_audit,
)
from portrait_craft.runtime import create_container  # noqa: E402


@dataclass
class GateCheck:
    name: str
    passed: bool
    detail: str
    metrics: dict[str, Any]


def _check_manifest() -> GateCheck:
    catalog = load_builtin_manifest(require_commercial=True)
    violations = validate_commercial_compliance(catalog)
    return GateCheck(
        name="commercial_manifest_permissive_only",
        passed=len(violations) == 0 and len(catalog.models) > 0,
        detail=(
            f"Verified {len(catalog.models)} commercial models with 0 license violations."
            if not violations
            else f"Found {len(violations)} commercial license violations: {violations[:3]}"
        ),
        metrics={"model_count": len(catalog.models), "violation_count": len(violations)},
    )


def _check_fivek_provenance_lock() -> GateCheck:
    suite = BuiltinMicroModelSuite(strict_commercial_provenance=True)
    blocked_ok = [fname for fname in sorted(FIVEK_RESEARCH_MICRO_MODELS) if suite.is_model_blocked(fname) and not suite.has_model(fname)]
    audit = builtin_micro_models_audit(strict_commercial_provenance=True)
    passed = (
        len(blocked_ok) == len(FIVEK_RESEARCH_MICRO_MODELS)
        and bool(audit["commercial_provenance_compliant"])
    )
    return GateCheck(
        name="fivek_dataset_provenance_isolation",
        passed=passed,
        detail=(
            f"All {len(blocked_ok)}/{len(FIVEK_RESEARCH_MICRO_MODELS)} FiveK micro-models blocked under strict commercial provenance."
        ),
        metrics={
            "blocked_fivek_count": len(blocked_ok),
            "active_builtin_micro_count": audit["active_count"],
            "commercial_provenance_compliant": audit["commercial_provenance_compliant"],
        },
    )


def _check_commercial_api_and_routes() -> GateCheck:
    with tempfile.TemporaryDirectory(prefix="pc-comm-gate-") as tmp:
        tmp_path = Path(tmp)
        container = create_container(
            data_dir=tmp_path / "data",
            asset_dir=tmp_path / "luts",
            review_dir=tmp_path / "reviews",
            project_dir=tmp_path / "projects",
            jobs_db=tmp_path / "jobs.sqlite3",
            edition="commercial",
            server_mode="all-in-one",
        )
        app = create_app(container, require_admin_token=False)
        personal_routes = [
            getattr(route, "path", "")
            for route in app.routes
            if "/models/personal" in str(getattr(route, "path", ""))
        ]

        client = TestClient(app, client=("127.0.0.1", 50000))
        edition_resp = client.get("/api/edition")
        comp_resp = client.get("/api/system/compliance")
        models_resp = client.get("/api/models")
        downgrade_accel = client.post("/api/system/acceleration", json={"commercial_only": False})
        downgrade_pack = client.post("/api/models/install-recommended", json={"commercial_only": False})
        personal_probe = client.get("/api/models/personal/catalog")

        edition_json = edition_resp.json()
        comp_json = comp_resp.json()
        models_json = models_resp.json()

        non_comm_models = [
            m["id"]
            for m in models_json.get("models", [])
            if m.get("license_tier") != "commercial_safe" or not m.get("commercial_ok", False)
        ]

        passed = all(
            [
                edition_resp.status_code == 200,
                edition_json.get("edition") == "commercial",
                edition_json.get("policy", {}).get("commercial_only_locked") is True,
                comp_resp.status_code == 200,
                comp_json.get("overall_commercial_compliant") is True,
                len(personal_routes) == 0,
                personal_probe.status_code == 404,
                "personal_beautygrpo" not in models_json,
                len(non_comm_models) == 0,
                downgrade_accel.status_code == 403,
                downgrade_pack.status_code == 403,
            ]
        )
        return GateCheck(
            name="commercial_api_isolation_and_lock",
            passed=passed,
            detail=(
                "Commercial FastAPI enforces zero personal routes, zero non-commercial models, "
                "HTTP 403 on commercial_only downgrade, and overall_commercial_compliant=True."
                if passed
                else f"Commercial API gate failed: personal_routes={personal_routes}, non_comm={non_comm_models}"
            ),
            metrics={
                "personal_route_count": len(personal_routes),
                "exposed_model_count": len(models_json.get("models", [])),
                "non_commercial_model_count": len(non_comm_models),
                "downgrade_accel_status": downgrade_accel.status_code,
                "downgrade_pack_status": downgrade_pack.status_code,
                "personal_probe_status": personal_probe.status_code,
            },
        )


def _check_cloud_worker_handshake() -> GateCheck:
    with tempfile.TemporaryDirectory(prefix="pc-cloud-gate-") as tmp:
        cloud = CloudComputeProvider(config_path=Path(tmp) / "cloud.json")
        cloud.configure(base_url="https://worker.example.com", token="secret-token-12345678", enabled=True)

        bridge = CloudSlotBridge(cloud, require_commercial_only=True)

        # Case 1: Worker advertising commercial_only=False must be rejected even if it carries a commercial_safe slot
        cloud._cached_capabilities = CloudCapabilities(
            commercial_only=False,
            slots=[
                CloudSlotModelInfo(
                    slot="matte",
                    model_id="birefnet-hr-matting",
                    license="MIT",
                    license_tier="commercial_safe",
                    commercial_ok=True,
                )
            ],
        )
        rejected_non_comm_worker = bridge.resolve_slot_model("matte") is None

        # Case 2: Worker advertising commercial_only=True accepts commercial_safe slot and rejects non-commercial slot
        cloud._cached_capabilities = CloudCapabilities(
            commercial_only=True,
            slots=[
                CloudSlotModelInfo(
                    slot="matte",
                    model_id="birefnet-hr-matting",
                    license="MIT",
                    license_tier="commercial_safe",
                    commercial_ok=True,
                ),
                CloudSlotModelInfo(
                    slot="face_restore",
                    model_id="osdface-cvpr25-cloud",
                    license="Academic Research-Only",
                    license_tier="personal_non_commercial",
                    commercial_ok=False,
                ),
            ],
        )
        accepted_comm_slot = bridge.resolve_slot_model("matte") is not None
        rejected_non_comm_slot = bridge.resolve_slot_model("face_restore") is None

        passed = rejected_non_comm_worker and accepted_comm_slot and rejected_non_comm_slot
        return GateCheck(
            name="commercial_cloud_worker_handshake",
            passed=passed,
            detail="Commercial CloudSlotBridge rejects non-commercial workers and non-commercial slots.",
            metrics={
                "rejected_non_comm_worker": rejected_non_comm_worker,
                "accepted_comm_slot": accepted_comm_slot,
                "rejected_non_comm_slot": rejected_non_comm_slot,
            },
        )


def _check_packaging_spec_and_notices() -> GateCheck:
    spec_text = (REPO_ROOT / "backend" / "portrait_craft_sidecar.spec").read_text(encoding="utf-8")
    notices_path = REPO_ROOT / "THIRD_PARTY_LICENSES.md"
    missing_exclusions = [
        item
        for item in (
            "extended_onnx_manifest.json",
            "personal_models_manifest.json",
            "portrait_craft.api.personal_models",
            *sorted(FIVEK_RESEARCH_MICRO_MODELS),
        )
        if item not in spec_text
    ]
    passed = notices_path.is_file() and len(missing_exclusions) == 0
    return GateCheck(
        name="packaging_spec_and_notices",
        passed=passed,
        detail=(
            "PyInstaller spec excludes all non-commercial manifests, personal modules, and FiveK ONNX files; "
            "THIRD_PARTY_LICENSES.md is present."
            if passed
            else f"Missing spec exclusions={missing_exclusions}, notices_present={notices_path.is_file()}"
        ),
        metrics={
            "notices_present": notices_path.is_file(),
            "missing_spec_exclusions": missing_exclusions,
        },
    )


def _check_pure_commercial_preview_smoke() -> GateCheck:
    with tempfile.TemporaryDirectory(prefix="pc-smoke-gate-") as tmp:
        tmp_path = Path(tmp)
        sample_path = tmp_path / "sample_portrait.jpg"
        # Synthetic warm portrait-like gradient canvas for deterministic smoke rendering
        yy, xx = np.mgrid[0:384, 0:384].astype(np.float32) / 383.0
        rgb = np.stack(
            [
                np.clip(0.55 + 0.30 * (1.0 - np.hypot(xx - 0.5, yy - 0.45)), 0.0, 1.0),
                np.clip(0.42 + 0.25 * (1.0 - np.hypot(xx - 0.5, yy - 0.45)), 0.0, 1.0),
                np.clip(0.35 + 0.20 * (1.0 - np.hypot(xx - 0.5, yy - 0.45)), 0.0, 1.0),
            ],
            axis=-1,
        )
        Image.fromarray((rgb * 255).astype(np.uint8), mode="RGB").save(sample_path, quality=92)

        container = create_container(
            data_dir=tmp_path / "data",
            read_roots=[tmp_path],
            write_roots=[tmp_path],
            edition="commercial",
        )
        app = create_app(container, require_admin_token=False)
        client = TestClient(app, client=("127.0.0.1", 50000))
        resp = client.post(
            "/api/edit/preview",
            json={"input_path": str(sample_path), "preset": "commercial_portrait"},
        )
        payload = resp.json() if resp.status_code == 200 else {}
        passed = resp.status_code == 200 and bool(
            payload.get("after") or payload.get("after_url") or payload.get("after_data_url")
        )
        return GateCheck(
            name="pure_commercial_preview_smoke",
            passed=passed,
            detail=(
                "Commercial edition end-to-end preview pipeline succeeded with FiveK & personal tracks locked out."
                if passed
                else f"Preview smoke failed with HTTP {resp.status_code}: {resp.text[:240]}"
            ),
            metrics={"http_status": resp.status_code},
        )


def run_all_gates() -> dict[str, Any]:
    checks = [
        _check_manifest(),
        _check_fivek_provenance_lock(),
        _check_commercial_api_and_routes(),
        _check_cloud_worker_handshake(),
        _check_packaging_spec_and_notices(),
        _check_pure_commercial_preview_smoke(),
    ]
    all_passed = all(c.passed for c in checks)
    return {
        "passed": all_passed,
        "total_checks": len(checks),
        "passed_checks": sum(1 for c in checks if c.passed),
        "checks": [asdict(c) for c in checks],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Portrait Craft Commercial Edition Compliance Gate")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to write JSON audit report.")
    args = parser.parse_args()

    report = run_all_gates()
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    for check in report["checks"]:
        badge = "[PASS]" if check["passed"] else "[FAIL]"
        print(f"{badge} {check['name']}: {check['detail']}")
    print(f"\nSummary: {report['passed_checks']}/{report['total_checks']} checks passed.")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

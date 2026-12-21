#!/usr/bin/env python3
"""Offline Ed25519 Commercial License Keygen & Signing Tool (Vendor Internal Use Only).

Never bundle vendor private keys into client apps or customer Docker images.

Examples:
    uv --directory backend run python ../scripts/license_keygen.py keygen --out-dir ./vendor_keys
    uv --directory backend run python ../scripts/license_keygen.py issue \\
        --private-key-file ./vendor_keys/vendor_ed25519.priv \\
        --license-id LIC-2026-0001 --customer "Studio A" --seats 8 --days 365 --out license.lic
    uv --directory backend run python ../scripts/license_keygen.py verify \\
        --public-key-file ./vendor_keys/vendor_ed25519.pub --license-file license.lic
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_SRC = REPO_ROOT / "backend" / "src"
if str(BACKEND_SRC) not in sys.path:
    sys.path.insert(0, str(BACKEND_SRC))

from portrait_craft.core.licensing import (  # noqa: E402
    LicensePayload,
    generate_ed25519_keypair,
    sign_license,
    verify_license_document,
)


def _cmd_keygen(args: argparse.Namespace) -> int:
    out_dir: Path = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    priv, pub = generate_ed25519_keypair()
    priv_path = out_dir / "vendor_ed25519.priv"
    pub_path = out_dir / "vendor_ed25519.pub"
    priv_path.write_text(priv + "\n", encoding="utf-8")
    pub_path.write_text(pub + "\n", encoding="utf-8")
    print(f"Generated Ed25519 keypair:\n  PRIVATE (keep offline!): {priv_path}\n  PUBLIC  (embed in server): {pub_path}\n  PUBLIC_KEY_B64={pub}")
    return 0


def _cmd_issue(args: argparse.Namespace) -> int:
    priv = args.private_key_file.read_text(encoding="utf-8").strip()
    now = datetime.now(UTC)
    expires = now + timedelta(days=int(args.days))
    features = [f.strip() for f in args.features.split(",") if f.strip()]
    fingerprints = [fp.strip() for fp in (args.fingerprint or []) if fp.strip()]
    payload = LicensePayload(
        license_id=args.license_id,
        customer=args.customer,
        edition=args.edition,
        max_concurrent_seats=int(args.seats),
        features=features,
        hardware_fingerprints=fingerprints,
        issued_at=now.isoformat().replace("+00:00", "Z"),
        expires_at=expires.isoformat().replace("+00:00", "Z"),
    )
    doc = sign_license(payload, priv)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(doc.model_dump_json(indent=2) + "\n", encoding="utf-8")
    print(f"Issued commercial license -> {args.out} (expires {payload.expires_at}, seats={payload.max_concurrent_seats})")
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    pub = args.public_key_file.read_text(encoding="utf-8").strip()
    raw = args.license_file.read_text(encoding="utf-8")
    result = verify_license_document(raw, pub)
    print(json.dumps(result.model_dump(mode="json"), indent=2, ensure_ascii=False))
    return 0 if result.valid else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Portrait Craft Commercial Ed25519 License Tool")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_gen = sub.add_parser("keygen", help="Generate a fresh Ed25519 vendor keypair")
    p_gen.add_argument("--out-dir", type=Path, required=True)

    p_issue = sub.add_parser("issue", help="Sign a commercial license.lic for a customer")
    p_issue.add_argument("--private-key-file", type=Path, required=True)
    p_issue.add_argument("--license-id", required=True)
    p_issue.add_argument("--customer", required=True)
    p_issue.add_argument(
        "--edition",
        choices=("commercial_onprem_5090", "commercial_cloud", "commercial_oem", "commercial_trial"),
        default="commercial_onprem_5090",
    )
    p_issue.add_argument("--seats", type=int, default=4)
    p_issue.add_argument("--days", type=int, default=365)
    p_issue.add_argument("--features", default="batch_export,psd_handoff,nas_mount,cloud_slot_worker")
    p_issue.add_argument("--fingerprint", action="append", default=[])
    p_issue.add_argument("--out", type=Path, required=True)

    p_ver = sub.add_parser("verify", help="Verify an existing license.lic file")
    p_ver.add_argument("--public-key-file", type=Path, required=True)
    p_ver.add_argument("--license-file", type=Path, required=True)

    args = parser.parse_args()
    if args.cmd == "keygen":
        return _cmd_keygen(args)
    if args.cmd == "issue":
        return _cmd_issue(args)
    return _cmd_verify(args)


if __name__ == "__main__":
    raise SystemExit(main())

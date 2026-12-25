"""Offline-capable Ed25519 commercial license signing, verification, and seat enforcement.

Designed for self-hosted studio deployments (e.g. air-gapped LAN RTX 5090 workstations)
as well as OEM/cloud commercial servers:
  - Asymmetric Ed25519 verification (server only embeds the 32-byte public key).
  - Expiry validation + monotonic clock rollback watermark guard.
  - Optional hardware fingerprint binding (e.g. NVIDIA GPU UUID or host machine ID).
  - Concurrent active seat tracking & feature entitlement checks.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import platform
import subprocess
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)
from cryptography.hazmat.primitives.serialization import (
    Encoding,
    NoEncryption,
    PrivateFormat,
    PublicFormat,
)
from pydantic import BaseModel, ConfigDict, Field

CommercialLicenseTier = Literal[
    "commercial_onprem_5090",
    "commercial_cloud",
    "commercial_oem",
    "commercial_trial",
]


class LicensePayload(BaseModel):
    """Canonical signed claims inside a Portrait Craft Commercial `license.lic`."""

    model_config = ConfigDict(extra="forbid")

    license_id: str = Field(min_length=4, max_length=96)
    customer: str = Field(min_length=1, max_length=160)
    edition: CommercialLicenseTier = "commercial_onprem_5090"
    max_concurrent_seats: int = Field(default=4, ge=1, le=10_000)
    features: list[str] = Field(
        default_factory=lambda: ["batch_export", "psd_handoff", "nas_mount", "cloud_slot_worker"]
    )
    hardware_fingerprints: list[str] = Field(default_factory=list)
    issued_at: str
    expires_at: str


class SignedLicenseDocument(BaseModel):
    """Envelope stored on disk as `license.lic` (JSON)."""

    model_config = ConfigDict(extra="forbid")

    version: Literal[1] = 1
    algorithm: Literal["Ed25519"] = "Ed25519"
    payload_b64: str = Field(min_length=16)
    signature_b64: str = Field(min_length=32)


class LicenseVerificationResult(BaseModel):
    """Structured outcome returned by offline license verification and status endpoints."""

    model_config = ConfigDict(extra="forbid")

    enforced: bool
    valid: bool
    reason: str = "ok"
    license_id: str | None = None
    customer: str | None = None
    edition: CommercialLicenseTier | None = None
    max_concurrent_seats: int | None = None
    features: list[str] = Field(default_factory=list)
    issued_at: str | None = None
    expires_at: str | None = None
    days_remaining: int | None = None


def _b64u_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _b64u_decode(text: str) -> bytes:
    padded = text.strip() + "=" * (-len(text.strip()) % 4)
    return base64.urlsafe_b64decode(padded.encode("ascii"))


def generate_ed25519_keypair() -> tuple[str, str]:
    """Generate `(private_key_b64, public_key_b64)` raw 32-byte Ed25519 keys."""
    priv = Ed25519PrivateKey.generate()
    priv_raw = priv.private_bytes(Encoding.Raw, PrivateFormat.Raw, NoEncryption())
    pub_raw = priv.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    return _b64u_encode(priv_raw), _b64u_encode(pub_raw)


def sign_license(payload: LicensePayload, private_key_b64: str) -> SignedLicenseDocument:
    """Sign a `LicensePayload` with the vendor's offline Ed25519 private key."""
    priv_bytes = _b64u_decode(private_key_b64)
    priv = Ed25519PrivateKey.from_private_bytes(priv_bytes)
    canonical = json.dumps(
        payload.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    sig = priv.sign(canonical)
    return SignedLicenseDocument(
        payload_b64=_b64u_encode(canonical),
        signature_b64=_b64u_encode(sig),
    )


def _parse_iso_utc(raw: str) -> datetime:
    cleaned = raw.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    dt = datetime.fromisoformat(cleaned)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def collect_local_hardware_fingerprints() -> set[str]:
    """Collect deterministic non-PII local machine/GPU fingerprints for optional binding."""
    fps: set[str] = set()
    node = platform.node().strip()
    if node:
        fps.add("host:" + hashlib.sha256(f"{platform.system()}:{node}".encode()).hexdigest()[:24])
    try:
        run_kwargs: dict[str, Any] = {
            "capture_output": True,
            "text": True,
            "timeout": 2,
            "check": False,
        }
        if os.name == "nt":
            run_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"],
            **run_kwargs,
        )
        if res.returncode == 0:
            for line in res.stdout.splitlines():
                uuid = line.strip()
                if uuid:
                    fps.add(uuid)
                    fps.add("gpu:" + hashlib.sha256(uuid.encode()).hexdigest()[:24])
    except Exception:
        pass
    return fps


def verify_license_document(
    document: SignedLicenseDocument | str,
    public_key_b64: str,
    *,
    now: datetime | None = None,
    local_fingerprints: set[str] | None = None,
    required_feature: str | None = None,
    clock_watermark_path: Path | None = None,
) -> LicenseVerificationResult:
    """Verify Ed25519 signature, validity window, clock rollback, hardware lock, and feature flag."""
    try:
        doc = (
            SignedLicenseDocument.model_validate_json(document)
            if isinstance(document, str)
            else document
        )
        pub = Ed25519PublicKey.from_public_bytes(_b64u_decode(public_key_b64))
        payload_bytes = _b64u_decode(doc.payload_b64)
        signature = _b64u_decode(doc.signature_b64)
        pub.verify(signature, payload_bytes)
        payload = LicensePayload.model_validate_json(payload_bytes.decode("utf-8"))
    except InvalidSignature:
        return LicenseVerificationResult(enforced=True, valid=False, reason="invalid_signature")
    except Exception as exc:
        return LicenseVerificationResult(
            enforced=True,
            valid=False,
            reason=f"malformed_license: {exc}",
        )

    current_time = (now or datetime.now(UTC)).astimezone(UTC)
    if clock_watermark_path is not None:
        try:
            if clock_watermark_path.is_file():
                last_ts = float(clock_watermark_path.read_text(encoding="utf-8").strip())
                if current_time.timestamp() + 300.0 < last_ts:
                    return LicenseVerificationResult(
                        enforced=True,
                        valid=False,
                        reason="clock_rollback_detected",
                        license_id=payload.license_id,
                        customer=payload.customer,
                    )
            clock_watermark_path.parent.mkdir(parents=True, exist_ok=True)
            clock_watermark_path.write_text(f"{current_time.timestamp():.3f}", encoding="utf-8")
        except OSError:
            pass

    issued_dt = _parse_iso_utc(payload.issued_at)
    expires_dt = _parse_iso_utc(payload.expires_at)
    if current_time + (UTC.utcoffset(current_time) or __import__("datetime").timedelta(0)) < issued_dt:
        return LicenseVerificationResult(
            enforced=True,
            valid=False,
            reason="license_not_yet_valid",
            license_id=payload.license_id,
            customer=payload.customer,
            edition=payload.edition,
            issued_at=payload.issued_at,
            expires_at=payload.expires_at,
        )
    if current_time > expires_dt:
        return LicenseVerificationResult(
            enforced=True,
            valid=False,
            reason="license_expired",
            license_id=payload.license_id,
            customer=payload.customer,
            edition=payload.edition,
            issued_at=payload.issued_at,
            expires_at=payload.expires_at,
            days_remaining=0,
        )

    if payload.hardware_fingerprints:
        fps = local_fingerprints if local_fingerprints is not None else collect_local_hardware_fingerprints()
        if not any(fp in fps for fp in payload.hardware_fingerprints):
            return LicenseVerificationResult(
                enforced=True,
                valid=False,
                reason="hardware_fingerprint_mismatch",
                license_id=payload.license_id,
                customer=payload.customer,
                edition=payload.edition,
            )

    if required_feature and required_feature not in payload.features:
        return LicenseVerificationResult(
            enforced=True,
            valid=False,
            reason=f"feature_not_licensed:{required_feature}",
            license_id=payload.license_id,
            customer=payload.customer,
            edition=payload.edition,
            features=list(payload.features),
        )

    days_left = max(0, int((expires_dt - current_time).total_seconds() // 86400))
    return LicenseVerificationResult(
        enforced=True,
        valid=True,
        reason="ok",
        license_id=payload.license_id,
        customer=payload.customer,
        edition=payload.edition,
        max_concurrent_seats=payload.max_concurrent_seats,
        features=list(payload.features),
        issued_at=payload.issued_at,
        expires_at=payload.expires_at,
        days_remaining=days_left,
    )


class LicenseEnforcer:
    """Runtime license verifier and active-seat tracker for commercial server deployments."""

    def __init__(
        self,
        *,
        enforced: bool = False,
        license_path: Path | None = None,
        public_key_b64: str | None = None,
        watermark_path: Path | None = None,
        seat_ttl_seconds: float = 300.0,
    ) -> None:
        self.enforced = enforced
        self.license_path = license_path
        self.public_key_b64 = (public_key_b64 or "").strip()
        self.watermark_path = watermark_path
        self.seat_ttl_seconds = max(30.0, float(seat_ttl_seconds))
        self._seat_lock = threading.Lock()
        self._active_seats: dict[str, float] = {}

    @classmethod
    def from_env(cls, *, data_dir: Path | None = None) -> LicenseEnforcer:
        enforced = os.getenv("PORTRAIT_CRAFT_LICENSE_REQUIRED", "").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        raw_path = os.getenv("PORTRAIT_CRAFT_LICENSE_FILE", "").strip()
        lic_path = Path(raw_path).expanduser().resolve(strict=False) if raw_path else None
        pub = os.getenv("PORTRAIT_CRAFT_LICENSE_PUBLIC_KEY", "").strip()
        wm = (data_dir / ".license_clock_watermark") if data_dir is not None else None
        return cls(
            enforced=enforced,
            license_path=lic_path,
            public_key_b64=pub,
            watermark_path=wm,
        )

    def check(self, *, required_feature: str | None = None) -> LicenseVerificationResult:
        if not self.enforced:
            return LicenseVerificationResult(enforced=False, valid=True, reason="license_not_enforced")
        if not self.public_key_b64:
            return LicenseVerificationResult(enforced=True, valid=False, reason="missing_public_key")
        if self.license_path is None or not self.license_path.is_file():
            return LicenseVerificationResult(enforced=True, valid=False, reason="missing_license_file")
        try:
            raw = self.license_path.read_text(encoding="utf-8")
        except OSError:
            return LicenseVerificationResult(enforced=True, valid=False, reason="unreadable_license_file")
        return verify_license_document(
            raw,
            self.public_key_b64,
            required_feature=required_feature,
            clock_watermark_path=self.watermark_path,
        )

    def touch_seat(self, seat_id: str) -> tuple[bool, int, int | None]:
        """Register or refresh an active retoucher seat; returns `(allowed, active_count, limit)`."""
        res = self.check()
        if not res.valid:
            return False, 0, res.max_concurrent_seats
        limit = res.max_concurrent_seats
        if not self.enforced or limit is None:
            return True, 0, limit
        now = time.monotonic()
        with self._seat_lock:
            expired = [sid for sid, ts in self._active_seats.items() if (now - ts) > self.seat_ttl_seconds]
            for sid in expired:
                del self._active_seats[sid]
            if seat_id not in self._active_seats and len(self._active_seats) >= limit:
                return False, len(self._active_seats), limit
            self._active_seats[seat_id] = now
            return True, len(self._active_seats), limit

    def public_status(self) -> dict[str, Any]:
        res = self.check()
        now = time.monotonic()
        with self._seat_lock:
            active_seats = sum(1 for ts in self._active_seats.values() if (now - ts) <= self.seat_ttl_seconds)
        return {
            **res.model_dump(mode="json"),
            "active_seats": active_seats,
        }

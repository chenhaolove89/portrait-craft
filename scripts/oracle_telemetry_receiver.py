"""Standalone Oracle Cloud Server receiver for Portrait Craft opt-in training flywheel.

Deploy on your Oracle Cloud instance (Ubuntu / Oracle Linux ARM64 or x86_64):
    export ORACLE_TELEMETRY_TOKEN="your-32-char-secret-bearer-token"
    export ORACLE_TELEMETRY_STORAGE_DIR="/data/portrait-craft-flywheel"
    uv run --with fastapi --with uvicorn --with python-multipart python scripts/oracle_telemetry_receiver.py --port 8900

Features:
- Constant-time Bearer token verification (`ORACLE_TELEMETRY_TOKEN`)
- Content-addressed SHA-256 source image deduplication (`sources/<sha256>.webp`) so multiple
  exports or virtual copies of the same photo never duplicate storage on your Oracle disk!
- Stores complete retouch `ExportRecipe` JSON + manual repair/D&B strokes + lossless 512x512
  `(before, after)` ROI patches under `bundles/<bundle_id>/`
- Appends ready-to-train records to `dataset_manifest.jsonl` and indexes metadata in SQLite.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import secrets
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

import uvicorn
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile

RECEIVER_VERSION = "1.0.0"


def create_oracle_receiver_app(
    storage_dir: Path,
    *,
    expected_token: str = "",
) -> FastAPI:
    storage_dir = Path(storage_dir).resolve()
    sources_dir = storage_dir / "sources"
    bundles_dir = storage_dir / "bundles"
    manifest_jsonl = storage_dir / "dataset_manifest.jsonl"
    db_path = storage_dir / "telemetry_catalog.sqlite3"
    sources_dir.mkdir(parents=True, exist_ok=True)
    bundles_dir.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(db_path) as conn:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS samples (
                bundle_id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                received_at TEXT NOT NULL,
                mode TEXT NOT NULL,
                source_sha256 TEXT NOT NULL,
                camera_model TEXT,
                lens_model TEXT,
                preset TEXT,
                has_manual_strokes INTEGER NOT NULL,
                patch_count INTEGER NOT NULL,
                source_rel_path TEXT,
                bundle_rel_dir TEXT NOT NULL
            )
            """
        )
        conn.commit()

    def verify_auth(authorization: Annotated[str | None, Header()] = None) -> None:
        if not expected_token:
            return
        supplied = ""
        if authorization and authorization.lower().startswith("bearer "):
            supplied = authorization[7:].strip()
        if not supplied or not secrets.compare_digest(supplied, expected_token):
            raise HTTPException(status_code=401, detail="Invalid or missing Bearer token.")

    app = FastAPI(title="Portrait Craft Oracle Dataset Flywheel Receiver", version=RECEIVER_VERSION)

    @app.get("/v1/telemetry/health", dependencies=[Depends(verify_auth)])
    async def health() -> dict[str, Any]:
        with sqlite3.connect(db_path) as conn:
            count = int(conn.execute("SELECT COUNT(*) FROM samples").fetchone()[0])
            unique_sources = int(conn.execute("SELECT COUNT(DISTINCT source_sha256) FROM samples").fetchone()[0])
        return {
            "status": "ok",
            "version": RECEIVER_VERSION,
            "stored_bundles": count,
            "unique_sources": unique_sources,
        }

    @app.post("/v1/telemetry/ingest", dependencies=[Depends(verify_auth)])
    async def ingest(
        meta_json: Annotated[str, Form()],
        files: Annotated[list[UploadFile] | None, File()] = None,
    ) -> dict[str, Any]:
        try:
            meta = json.loads(meta_json)
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=422, detail=f"Invalid meta_json: {exc}") from exc

        if not isinstance(meta, dict):
            raise HTTPException(status_code=422, detail="meta_json must be an object.")
        # Defense-in-depth: refuse any child_safe or anonymous_recipe pixel files even on the server side
        recipe = meta.get("recipe") if isinstance(meta.get("recipe"), dict) else {}
        is_child_safe = bool(recipe.get("child_safe")) or str(meta.get("mode") or "") == "anonymous_recipe"

        raw_id = str(meta.get("bundle_id") or "")
        safe_id = "".join(ch for ch in raw_id if ch.isalnum() or ch in {"_", "-"})[:64]
        if not safe_id:
            raise HTTPException(status_code=422, detail="Invalid bundle_id.")

        src_sha = "".join(ch for ch in str(meta.get("source_sha256") or "").lower() if ch in "0123456789abcdef")[:64]
        if not src_sha:
            src_sha = hashlib.sha256(meta_json.encode("utf-8")).hexdigest()

        b_dir = bundles_dir / safe_id
        b_dir.mkdir(parents=True, exist_ok=True)

        patch_name_re = re.compile(r"^patch_[0-7]_(before|after)\.png$")
        source_rel_path: str | None = None
        saved_patches = 0
        if files and not is_child_safe:
            for up in files[:12]:
                fname = Path(up.filename or "").name
                if not fname or ".." in fname:
                    continue
                payload = await up.read()
                if len(payload) > 25 * 1024 * 1024:
                    raise HTTPException(status_code=413, detail="Uploaded artifact exceeds 25 MB limit.")
                if fname == "source_ref.webp":
                    # Content-addressed deduplication across multiple recipes on the same photo!
                    dedup_file = sources_dir / f"{src_sha}.webp"
                    if not dedup_file.is_file():
                        dedup_file.write_bytes(payload)
                    source_rel_path = f"sources/{src_sha}.webp"
                elif patch_name_re.fullmatch(fname):
                    (b_dir / fname).write_bytes(payload)
                    if fname.endswith("_after.png"):
                        saved_patches += 1

        received_at = datetime.now(UTC).isoformat()
        meta["received_at"] = received_at
        meta["deduplicated_source"] = source_rel_path
        (b_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

        exif = meta.get("optical_exif") if isinstance(meta.get("optical_exif"), dict) else {}
        with sqlite3.connect(db_path) as conn:
            already_existed = (
                conn.execute("SELECT 1 FROM samples WHERE bundle_id = ?", (safe_id,)).fetchone() is not None
            )
            conn.execute(
                """
                INSERT OR REPLACE INTO samples (
                    bundle_id, created_at, received_at, mode, source_sha256,
                    camera_model, lens_model, preset, has_manual_strokes,
                    patch_count, source_rel_path, bundle_rel_dir
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    safe_id,
                    str(meta.get("created_at") or received_at),
                    received_at,
                    str(meta.get("mode") or "anonymous_recipe"),
                    src_sha,
                    exif.get("camera_model"),
                    exif.get("lens_model"),
                    recipe.get("preset"),
                    1 if meta.get("has_manual_strokes") else 0,
                    saved_patches,
                    source_rel_path,
                    f"bundles/{safe_id}",
                ),
            )
            conn.commit()

        if not already_existed:
            manifest_row = {
                "bundle_id": safe_id,
                "source_sha256": src_sha,
                "source_rel_path": source_rel_path,
                "bundle_rel_dir": f"bundles/{safe_id}",
                "has_manual_strokes": bool(meta.get("has_manual_strokes")),
                "patch_count": saved_patches,
                "preset": recipe.get("preset"),
                "camera_model": exif.get("camera_model"),
            }
            with manifest_jsonl.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(manifest_row, ensure_ascii=False) + "\n")

        return {
            "accepted": True,
            "bundle_id": safe_id,
            "deduplicated_source": source_rel_path,
            "saved_patches": saved_patches,
        }

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Portrait Craft Oracle Telemetry & Dataset Receiver")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8900)
    parser.add_argument(
        "--storage-dir",
        default=os.environ.get("ORACLE_TELEMETRY_STORAGE_DIR", "./oracle_telemetry_data"),
    )
    args = parser.parse_args()
    token = os.environ.get("ORACLE_TELEMETRY_TOKEN", "").strip()
    app = create_oracle_receiver_app(Path(args.storage_dir), expected_token=token)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""One-way Clean Commercial Private Repository Exporter.

Exports a clean, build-locked commercial-only tree into a separate destination directory
suitable for initializing or syncing a private closed-source repository (`portrait-craft-commercial`):
  - Physically strips all personal / non-commercial / conditional-community manifests & modules
  - Physically strips the 7 MIT-Adobe FiveK-derived ONNX micro-models
  - Freezes `portrait_craft/_build_edition.py` to `LOCKED_EDITION = "commercial"`
  - Switches `opencv-contrib-python` to `opencv-python-headless` in backend/pyproject.toml
  - Emits a machine-readable `COMMERCIAL_EXPORT_MANIFEST.json` audit receipt

Example:
    python scripts/export_commercial_repo.py --output E:/portrait-craft-commercial --force
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]

EXCLUDED_REL_FILES: frozenset[str] = frozenset(
    {
        "backend/src/portrait_craft/api/personal_models.py",
        "backend/src/portrait_craft/ai_runtime/extended_onnx_manifest.json",
        "backend/src/portrait_craft/ai_runtime/personal_models_manifest.json",
        "backend/src/portrait_craft/ai_runtime/personal_catalog.py",
        "backend/src/portrait_craft/ai_runtime/personal_doctor.py",
        "backend/src/portrait_craft/ai_runtime/sdcpp_runner.py",
        "backend/src/portrait_craft/retouch/beautygrpo.py",
        "backend/src/portrait_craft/retouch/beautygrpo_runtime.py",
        "backend/src/portrait_craft/compute/beautygrpo_preview.py",
        "backend/src/portrait_craft/models/pc_fivek_adaptive_3dlut_v1.onnx",
        "backend/src/portrait_craft/models/pc_nafnet_face_sculpt_v1.onnx",
        "backend/src/portrait_craft/models/pc_nafnet_dewrinkle_v1.onnx",
        "backend/src/portrait_craft/models/pc_skin_lesion_seg_v1.onnx",
        "backend/src/portrait_craft/models/pc_pair_param_regressor_v1.onnx",
        "backend/src/portrait_craft/models/pc_neural_dehaze_v1.onnx",
        "backend/src/portrait_craft/models/pc_horizon_upright_v1.onnx",
        "backend/tests/test_personal_beautygrpo.py",
        "backend/tests/test_personal_generative_and_doctor.py",
        "backend/tests/test_personal_max_quality_phase1.py",
        "backend/tests/test_personal_v2_optimizations.py",
        "apps/desktop/src-tauri/tauri.edition.personal.conf.json",
    }
)

EXCLUDED_DIR_NAMES: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "node_modules",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".portrait-craft",
        ".runtime",
        "dist",
        "build",
        "target",
        "binaries",
        "resources",
    }
)

INCLUDED_TOP_ITEMS: tuple[str, ...] = (
    ".gitattributes",
    "THIRD_PARTY_LICENSES.md",
    "backend/pyproject.toml",
    "backend/portrait_craft_sidecar.spec",
    "backend/src",
    "backend/tests/conftest.py",
    "backend/tests/test_commercial_compliance_track.py",
    "backend/tests/test_commercial_edition_gate.py",
    "backend/tests/test_commercial_server_phase2.py",
    "deploy/commercial-server",
    "docs/commercial-edition-separation-plan.md",
    "scripts/commercial_compliance_gate.py",
    "scripts/license_keygen.py",
    "scripts/build_offline_installer.ps1",
    "scripts/build_offline_installer_macos.sh",
)

COMMERCIAL_GITIGNORE = """# Python / uv
.venv/
__pycache__/
*.py[cod]
.pytest_cache/
.ruff_cache/
build/
dist/
*.egg-info/

# Node / Tauri / Rust
node_modules/
apps/desktop/dist/
apps/desktop/src-tauri/target/
apps/desktop/src-tauri/binaries/
apps/desktop/src-tauri/resources/

# Runtime data & release staging
.portrait-craft/
.portrait-craft-server/
.runtime/
release-*/
commercial-audit*.json

# Secrets, private signing keys & customer licenses (NEVER commit!)
.env
.env.*
*.priv
*.lic
vendor_keys/
private-keys/
deploy/commercial-server/license/*.lic
"""

COMMERCIAL_README = """# Portrait Craft Commercial (Closed-Source)

**Proprietary Commercial Edition** — Strictly commercial-compliant portrait retouching backend (Cloud SaaS / Self-hosted Studio RTX 5090 LAN) and lightweight thin desktop clients.

> Zero non-commercial weights, zero personal experimental routes, zero MIT-Adobe FiveK-derived micro-models. Build-time locked via `portrait_craft/_build_edition.py`.

## Deliverables

1. **Standalone Commercial Engine Server (`backend` + `deploy/commercial-server/`)**
   - Single image / entrypoint (`python -m portrait_craft.server_main`) supporting `--mode all-in-one | api | worker`
   - RTX 5090 (32GB Blackwell `sm_120`, CUDA 12.8+) hot-resident pool + P0 interactive preview preemptive queue
   - Unified `AssetRef` (`nas_path` zero-copy read-only shares + SHA-256 deduplicated chunked uploads + S3/OSS/Local store)
   - Offline Ed25519 commercial licensing & concurrent seat enforcement (`scripts/license_keygen.py`)
   - Native `.so` closed-source delivery via Nuitka (`deploy/commercial-server/Dockerfile.nuitka`)
2. **Lightweight Commercial Thin Desktop Clients (`apps/desktop`)**
   - `Portrait Craft Commercial LAN` (`com.portraitcraft.commercial.lan`, locked `lan_server` mode for studio 5090 hosts)
   - `Portrait Craft Commercial Cloud` (`com.portraitcraft.commercial.cloud`, locked `cloud_saas` mode with baked HTTPS URL)

## Quick Commands

```powershell
# 1. Verify commercial compliance gate (6/6 checks)
uv --directory backend run python ../scripts/commercial_compliance_gate.py

# 2. Run commercial backend tests
uv --directory backend run pytest -q

# 3. Build ALL commercial thin installers (LAN 5090 + Cloud SaaS)
.\\scripts\\build_offline_installer.ps1 -BuildAllCommercialThin -BackendUrl https://api.your-domain.com

# 4. Build RTX 5090 CUDA 12.8+ commercial server Docker image
docker build -f deploy/commercial-server/Dockerfile.cuda128 -t portrait-craft-commercial-server:latest .
```

See [deploy/commercial-server/README.md](deploy/commercial-server/README.md), [docs/commercial-edition-separation-plan.md](docs/commercial-edition-separation-plan.md), and [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
"""

COMMERCIAL_CI_WORKFLOW = """name: Commercial CI

on:
  push:
    branches: [main]
  pull_request:
    branches: [main]

jobs:
  commercial-backend:
    name: Commercial Backend (Compliance Gate + Pytest + Ruff)
    runs-on: ubuntu-latest
    defaults:
      run:
        working-directory: backend
    steps:
      - uses: actions/checkout@v4
      - uses: astral-sh/setup-uv@v5
        with:
          enable-cache: true
      - name: Install system imaging libraries
        run: |
          sudo apt-get update
          sudo apt-get install -y --no-install-recommends libgl1 libglib2.0-0
      - name: Set up Python 3.12 & sync commercial dependencies
        run: |
          uv python install 3.12
          uv sync --dev
      - name: Run Ruff check
        run: uv run ruff check src tests
      - name: Run Commercial Compliance Gate
        run: uv run python ../scripts/commercial_compliance_gate.py
      - name: Run Commercial Backend Pytest
        run: uv run pytest -v

  commercial-desktop:
    name: Commercial Thin Clients (LAN + Cloud Typecheck, Tests & Builds)
    runs-on: ubuntu-latest
    defaults:
      run:
        working-directory: apps/desktop
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-node@v4
        with:
          node-version: "22"
          cache: "npm"
          cache-dependency-path: apps/desktop/package-lock.json
      - run: npm ci
      - run: npm run typecheck
      - run: npm test
      - name: Build Commercial Studio LAN bundle
        env:
          VITE_EDITION: commercial
          VITE_BACKEND_MODE: lan_server
        run: npm run build
      - name: Build Commercial Cloud SaaS bundle
        env:
          VITE_EDITION: commercial
          VITE_BACKEND_MODE: cloud_saas
          VITE_API_BASE_URL: https://api.portraitcraft.example.com
        run: npm run build

  commercial-rust:
    name: Commercial Desktop Native Rust Tests
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - name: Install Linux Tauri system libraries
        run: |
          sudo apt-get update
          sudo apt-get install -y --no-install-recommends \
            libwebkit2gtk-4.1-dev libappindicator3-dev librsvg2-dev patchelf libgtk-3-dev
      - uses: dtolnay/rust-toolchain@stable
      - uses: Swatinem/rust-cache@v2
        with:
          workspaces: apps/desktop/src-tauri
      - working-directory: apps/desktop/src-tauri
        run: cargo test --lib
"""


def _should_skip(rel_posix: str, path: Path) -> bool:
    if any(part in EXCLUDED_DIR_NAMES for part in path.parts):
        return True
    if rel_posix in EXCLUDED_REL_FILES:
        return True
    return path.suffix == ".pyc"


def export_commercial_tree(
    source_root: Path,
    dest_root: Path,
    *,
    force: bool = False,
    include_desktop_thin_client: bool = False,
) -> dict[str, Any]:
    src = source_root.resolve()
    dst = dest_root.resolve()
    if dst == src or src in dst.parents:
        raise ValueError("Destination directory must be outside the source repository.")
    if dst.exists():
        if not force:
            raise FileExistsError(f"Destination {dst} already exists (pass --force to overwrite).")
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)

    items = list(INCLUDED_TOP_ITEMS)
    if include_desktop_thin_client:
        items.append("apps/desktop")

    copied_files: list[str] = []
    skipped_excluded: list[str] = []

    for rel_item in items:
        src_item = src / rel_item
        if not src_item.exists():
            continue
        if src_item.is_file():
            rel_posix = src_item.relative_to(src).as_posix()
            if _should_skip(rel_posix, src_item):
                skipped_excluded.append(rel_posix)
                continue
            target = dst / rel_posix
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_item, target)
            copied_files.append(rel_posix)
        else:
            for file_path in sorted(src_item.rglob("*")):
                if not file_path.is_file():
                    continue
                rel_posix = file_path.relative_to(src).as_posix()
                if _should_skip(rel_posix, file_path):
                    if rel_posix in EXCLUDED_REL_FILES:
                        skipped_excluded.append(rel_posix)
                    continue
                target = dst / rel_posix
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(file_path, target)
                copied_files.append(rel_posix)

    # Freeze build-time commercial edition lock inside exported tree
    lock_file = dst / "backend" / "src" / "portrait_craft" / "_build_edition.py"
    lock_file.parent.mkdir(parents=True, exist_ok=True)
    lock_file.write_text(
        '"""Build-time frozen Commercial Edition lock (auto-generated by export_commercial_repo.py)."""\n\n'
        'LOCKED_EDITION = "commercial"\n',
        encoding="utf-8",
    )
    copied_files.append("backend/src/portrait_craft/_build_edition.py")

    # Install dedicated commercial-only workflows, README, and .gitignore inside the private repository
    (dst / ".gitignore").write_text(COMMERCIAL_GITIGNORE, encoding="utf-8")
    copied_files.append(".gitignore")
    (dst / "README.md").write_text(COMMERCIAL_README, encoding="utf-8")
    copied_files.append("README.md")

    ci_dst = dst / ".github" / "workflows" / "ci.yml"
    ci_dst.parent.mkdir(parents=True, exist_ok=True)
    ci_dst.write_text(COMMERCIAL_CI_WORKFLOW, encoding="utf-8")
    copied_files.append(".github/workflows/ci.yml")

    comm_release_tpl = src / "deploy" / "commercial-server" / "release-commercial.yml"
    if comm_release_tpl.is_file():
        wf_dst = dst / ".github" / "workflows" / "release.yml"
        wf_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(comm_release_tpl, wf_dst)
        copied_files.append(".github/workflows/release.yml")

    # Normalize backend/pyproject.toml for closed-source commercial deployment
    pyproject_dst = dst / "backend" / "pyproject.toml"
    if pyproject_dst.is_file():
        original_toml = pyproject_dst.read_text(encoding="utf-8")
        patched_toml = re.sub(
            r'license\s*=\s*\{\s*text\s*=\s*"Apache-2\.0"\s*\}',
            'license = { text = "Proprietary" }',
            original_toml,
        )
        patched_toml = re.sub(
            r'"opencv-contrib-python[^"]*"',
            '"opencv-python-headless>=4.10,<4.12"',
            patched_toml,
        )
        if '"cryptography' not in patched_toml:
            patched_toml = patched_toml.replace(
                '"boto3>=1.35,<2",\n',
                '"boto3>=1.35,<2",\n    "cryptography>=44.0",\n',
                1,
            )
        pyproject_dst.write_text(patched_toml, encoding="utf-8")

    # Sanity assertion: zero excluded files exist in destination
    leaked = [rel for rel in EXCLUDED_REL_FILES if (dst / rel).exists()]
    if leaked:
        raise RuntimeError(f"Commercial export integrity error: leaked excluded files {leaked}")

    receipt = {
        "exported_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "edition": "commercial",
        "locked_by_build": True,
        "include_desktop_thin_client": include_desktop_thin_client,
        "copied_file_count": len(copied_files),
        "excluded_file_count": len(skipped_excluded),
        "excluded_files_stripped": sorted(skipped_excluded),
        "leaked_excluded_files": leaked,
    }
    (dst / "COMMERCIAL_EXPORT_MANIFEST.json").write_text(
        json.dumps(receipt, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description="Export a clean closed-source Commercial repository tree.")
    parser.add_argument("--output", type=Path, required=True, help="Target directory outside this repo.")
    parser.add_argument("--force", action="store_true", help="Overwrite target directory if it already exists.")
    parser.add_argument(
        "--include-desktop",
        action="store_true",
        help="Also export apps/desktop thin-client source (default: commercial backend only).",
    )
    args = parser.parse_args()
    receipt = export_commercial_tree(
        REPO_ROOT,
        args.output,
        force=args.force,
        include_desktop_thin_client=args.include_desktop,
    )
    print(json.dumps(receipt, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

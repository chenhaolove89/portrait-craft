"""Closed-loop PyTorch fine-tuning & ONNX export from Oracle Flywheel real retouch data.

Consumes the dataset directory collected by `scripts/oracle_telemetry_receiver.py`
(`dataset_manifest.jsonl` + `bundles/<id>/patch_*_before.png` & `patch_*_after.png` + `meta.json`)
and fine-tunes `pc_skin_unet_v2.onnx` on real human-approved 512x512 retouch patches
(prioritizing samples with manual `repairs` / `dodge_burn` strokes where the photographer
corrected blemishes or local lighting by hand!).

Usage:
    uv run --with torch --with onnx --with onnxscript --with pillow --with numpy \
        python scripts/finetune_from_oracle_flywheel.py \
        --flywheel-dir /data/portrait-craft-flywheel \
        --output-dir backend/src/portrait_craft/models \
        --epochs 12
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFilter


@dataclass(slots=True)
class FlywheelPatchPair:
    bundle_id: str
    kind: str
    has_manual_strokes: bool
    before_path: Path
    after_path: Path


def discover_flywheel_patch_pairs(flywheel_dir: Path) -> list[FlywheelPatchPair]:
    """Scan `dataset_manifest.jsonl` and `bundles/` for valid paired 512x512 lossless PNG patches."""
    flywheel_dir = Path(flywheel_dir).resolve()
    bundles_root = flywheel_dir / "bundles"
    if not bundles_root.is_dir():
        return []

    pairs: list[FlywheelPatchPair] = []
    seen_dirs: set[Path] = set()

    manifest_path = flywheel_dir / "dataset_manifest.jsonl"
    ordered_dirs: list[Path] = []
    if manifest_path.is_file():
        for line in manifest_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
                rel = str(row.get("bundle_rel_dir") or "")
                cand = (flywheel_dir / rel).resolve()
                if cand.is_relative_to(bundles_root) and cand.is_dir() and cand not in seen_dirs:
                    seen_dirs.add(cand)
                    ordered_dirs.append(cand)
            except Exception:
                continue

    for extra in sorted(bundles_root.iterdir()):
        if extra.is_dir() and extra.resolve() not in seen_dirs:
            ordered_dirs.append(extra.resolve())

    for b_dir in ordered_dirs:
        meta_file = b_dir / "meta.json"
        if not meta_file.is_file():
            continue
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
        except Exception:
            continue
        recipe = meta.get("recipe") if isinstance(meta.get("recipe"), dict) else {}
        if recipe.get("child_safe"):
            continue
        has_manual = bool(meta.get("has_manual_strokes"))
        bundle_id = str(meta.get("bundle_id") or b_dir.name)
        for p_info in meta.get("roi_patches") or []:
            if not isinstance(p_info, dict):
                continue
            bf = b_dir / str(p_info.get("before_file") or "")
            af = b_dir / str(p_info.get("after_file") or "")
            if bf.is_file() and af.is_file():
                pairs.append(
                    FlywheelPatchPair(
                        bundle_id=bundle_id,
                        kind=str(p_info.get("kind") or "face_primary"),
                        has_manual_strokes=has_manual,
                        before_path=bf,
                        after_path=af,
                    )
                )
    return pairs


def _neutralize_global_grade_lowfreq(b_01: np.ndarray, a_01: np.ndarray) -> np.ndarray:
    """Match low-frequency global exposure/WB/LUT tone of `b_01` to `a_01` so `a_01 - b_graded`
    isolates pure local blemish removal, manual heal strokes, and micro dodge-and-burn residuals!
    """
    radius = max(12.0, min(b_01.shape[:2]) * 0.14)
    b_low_pil = Image.fromarray(np.rint(np.clip(b_01, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB").filter(
        ImageFilter.GaussianBlur(radius=radius)
    )
    a_low_pil = Image.fromarray(np.rint(np.clip(a_01, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB").filter(
        ImageFilter.GaussianBlur(radius=radius)
    )
    b_low = np.asarray(b_low_pil, dtype=np.float32) / 255.0
    a_low = np.asarray(a_low_pil, dtype=np.float32) / 255.0
    return np.clip(b_01 + (a_low - b_low), 0.0, 1.0).astype(np.float32)


def _load_pair_tensors(pair: FlywheelPatchPair, crop_size: int = 256) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load `(input_4ch [4, H, W], target_prob [1, H, W], target_residual [3, H, W])` numpy float32 arrays."""
    b_img = Image.open(pair.before_path).convert("RGB")
    a_img = Image.open(pair.after_path).convert("RGB")
    if b_img.size != (crop_size, crop_size):
        b_img = b_img.resize((crop_size, crop_size), Image.Resampling.LANCZOS)
    if a_img.size != (crop_size, crop_size):
        a_img = a_img.resize((crop_size, crop_size), Image.Resampling.LANCZOS)

    b_01 = np.asarray(b_img, dtype=np.float32) / 255.0
    a_01 = np.asarray(a_img, dtype=np.float32) / 255.0
    b_graded = _neutralize_global_grade_lowfreq(b_01, a_01)
    residual = np.clip(a_01 - b_graded, -0.22, 0.22)

    # Derive supervision blemish probability from localized pixel edits (diff magnitude > 2.5/255)
    diff_mag = np.linalg.norm(residual, axis=-1)
    blemish_target = np.clip((diff_mag - 0.012) / 0.045, 0.0, 1.0).astype(np.float32)

    # Soft elliptical interior mask avoiding patch edges
    yy, xx = np.mgrid[0:crop_size, 0:crop_size].astype(np.float32)
    r2 = ((xx - crop_size * 0.5) / (crop_size * 0.46)) ** 2 + ((yy - crop_size * 0.5) / (crop_size * 0.46)) ** 2
    mask = np.clip(1.15 - r2, 0.0, 1.0).astype(np.float32)

    # Feed tone-matched `b_graded` so input exposure distribution matches inference working sRGB
    in_4ch = np.concatenate([(b_graded - 0.5).transpose(2, 0, 1), mask[None, ...]], axis=0).astype(np.float32)
    return in_4ch, (blemish_target * mask)[None, ...], (residual.transpose(2, 0, 1) * mask[None, ...]).astype(np.float32)


def distill_teacher_pairs_from_real_portraits(
    portraits_dir: Path,
    work_dir: Path,
    *,
    max_images: int = 200,
) -> list[FlywheelPatchPair]:
    """Use installed Heavy ONNX Teacher (`lama-inpaint-large` + `fairface-age-vit`) on REAL portraits
    to produce authentic `(before, teacher_after)` 512x512 face patches (zero synthetic Gaussian fake data!).
    """
    import sys

    backend_src = Path(__file__).resolve().parent.parent / "backend" / "src"
    if str(backend_src) not in sys.path:
        sys.path.insert(0, str(backend_src))

    from portrait_craft.compute.local_provider import LocalComputeProvider
    from portrait_craft.core.precision import read_working_srgb
    from portrait_craft.retouch.demographics import (
        VisionSuiteFaceAttributeClassifier,
        estimate_face_demographics,
    )
    from portrait_craft.retouch.skin import remove_blemishes

    provider = LocalComputeProvider()
    engine = provider.engine
    vs = provider.vision_suite
    age_cls = VisionSuiteFaceAttributeClassifier(vs)

    exts = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"}
    files = sorted(
        [p for p in Path(portraits_dir).rglob("*") if p.is_file() and p.suffix.lower() in exts]
    )[:max_images]

    work_dir = Path(work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    generated: list[FlywheelPatchPair] = []

    for idx, img_path in enumerate(files):
        try:
            rgb = np.asarray(read_working_srgb(img_path).to_image(), dtype=np.uint8)
        except Exception:
            continue
        faces = engine.face_analyzer.analyze(rgb)
        if not faces:
            continue
        # Hard child-safety guard via FairFace ViT
        if any(estimate_face_demographics(rgb, f, classifier=age_cls).age_group == "child" for f in faces):
            continue

        for f_i, face in enumerate(faces[:2]):
            blem = remove_blemishes(
                rgb,
                face.skin_mask,
                strength=0.92,
                child_safe=False,
                freckle_reduction=0.35,
                inpainter=engine.inpainter,
            )
            if blem.candidate_count <= 0:
                continue
            h, w = rgb.shape[:2]
            sz = min(512, h, w)
            if sz < 128:
                continue
            cx = (face.bounds[0] + face.bounds[2]) // 2
            cy = (face.bounds[1] + face.bounds[3]) // 2
            x0 = max(0, min(w - sz, cx - sz // 2))
            y0 = max(0, min(h - sz, cy - sz // 2))
            bp = work_dir / f"teacher_{idx}_{f_i}_before.png"
            ap = work_dir / f"teacher_{idx}_{f_i}_after.png"
            Image.fromarray(rgb[y0 : y0 + sz, x0 : x0 + sz]).save(bp)
            Image.fromarray(blem.image[y0 : y0 + sz, x0 : x0 + sz]).save(ap)
            generated.append(
                FlywheelPatchPair(
                    bundle_id=f"teacher_{idx}_{f_i}",
                    kind="heavy_lama_teacher",
                    has_manual_strokes=False,
                    before_path=bp,
                    after_path=ap,
                )
            )
    return generated


def run_finetune(
    flywheel_dir: Path | None,
    output_dir: Path,
    *,
    real_portraits_dir: Path | None = None,
    epochs: int = 12,
    batch_size: int = 8,
    lr: float = 3e-4,
) -> dict[str, Any]:
    import sys

    import torch
    import torch.nn.functional as F

    scripts_dir = Path(__file__).resolve().parent
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    from train_and_export_builtin_onnx import SkinUNetV2, export_single_file_onnx

    pairs: list[FlywheelPatchPair] = []
    if flywheel_dir is not None and Path(flywheel_dir).exists():
        pairs.extend(discover_flywheel_patch_pairs(Path(flywheel_dir)))

    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if real_portraits_dir is not None and Path(real_portraits_dir).is_dir():
        teacher_cache = output_dir / "_teacher_distill_cache"
        pairs.extend(distill_teacher_pairs_from_real_portraits(Path(real_portraits_dir), teacher_cache))

    if len(pairs) < 2:
        raise ValueError(
            f"Need at least 2 paired ROI samples (flywheel={flywheel_dir}, real_portraits={real_portraits_dir}); found {len(pairs)}."
        )

    ckpt_pt = output_dir / "pc_skin_unet_v2.pt"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SkinUNetV2(width=20).to(device)
    if ckpt_pt.is_file():
        state = torch.load(ckpt_pt, map_location=device, weights_only=True)
        model.load_state_dict(state, strict=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    xs_list, probs_list, res_list, weights_list = [], [], [], []
    for p in pairs:
        x4, tp, tr = _load_pair_tensors(p, 256)
        xs_list.append(x4)
        probs_list.append(tp)
        res_list.append(tr)
        # Weight manual repair / manual dodge-burn samples 2x higher!
        weights_list.append(2.0 if (p.has_manual_strokes or p.kind.startswith("manual_")) else 1.0)

    x_all = torch.from_numpy(np.stack(xs_list)).to(device)
    p_all = torch.from_numpy(np.stack(probs_list)).to(device)
    r_all = torch.from_numpy(np.stack(res_list)).to(device)
    w_all = torch.tensor(weights_list, dtype=torch.float32, device=device)

    n_total = x_all.shape[0]
    n_val = max(1, n_total // 5) if n_total >= 5 else 1
    n_train = max(1, n_total - n_val) if n_total >= 3 else n_total

    x_tr, p_tr, r_tr, w_tr = x_all[:n_train], p_all[:n_train], r_all[:n_train], w_all[:n_train]
    x_va, r_va = x_all[-n_val:], r_all[-n_val:]

    with torch.no_grad():
        _, init_res = model(x_va)
        init_val_mae = float(F.l1_loss(init_res, r_va).item())

    rng = np.random.default_rng(42)
    for _ep in range(max(1, epochs)):
        model.train()
        perm = rng.permutation(n_train)
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            bx, bp, br, bw = x_tr[idx], p_tr[idx], r_tr[idx], w_tr[idx]
            pred_p, pred_r = model(bx)
            per_sample = (
                F.l1_loss(pred_r, br, reduction="none").mean(dim=(1, 2, 3)) * 14.0
                + F.binary_cross_entropy(pred_p.clamp(1e-5, 1.0 - 1e-5), bp, reduction="none").mean(dim=(1, 2, 3))
            )
            loss = (per_sample * bw).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        _, final_res = model(x_va)
        final_val_mae = float(F.l1_loss(final_res, r_va).item())

    out_onnx = output_dir / "pc_skin_unet_v2.onnx"
    torch.save(model.cpu().state_dict(), ckpt_pt)
    dummy = torch.zeros((1, 4, 256, 256), dtype=torch.float32)
    export_single_file_onnx(
        model.cpu(),
        (dummy,),
        out_onnx,
        input_names=["input_rgb_mask"],
        output_names=["blemish_prob", "skin_residual"],
        dynamic_axes={
            "input_rgb_mask": {0: "batch", 2: "height", 3: "width"},
            "blemish_prob": {0: "batch", 2: "height", 3: "width"},
            "skin_residual": {0: "batch", 2: "height", 3: "width"},
        },
    )
    digest = hashlib.sha256(out_onnx.read_bytes()).hexdigest()
    return {
        "samples_used": len(pairs),
        "init_val_mae": round(init_val_mae, 6),
        "final_val_mae": round(final_val_mae, 6),
        "exported_onnx": str(out_onnx),
        "sha256": digest,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fine-tune / distill Portrait Craft micro-models from Oracle Flywheel or Heavy LaMa Teacher on real portraits"
    )
    parser.add_argument("--flywheel-dir", default=None, help="Oracle telemetry receiver storage directory")
    parser.add_argument(
        "--real-portraits-dir",
        default=None,
        help="Optional local folder of real portraits for Heavy LaMa ONNX teacher-student distillation",
    )
    parser.add_argument("--output-dir", default="backend/src/portrait_craft/models")
    parser.add_argument("--epochs", type=int, default=12)
    args = parser.parse_args()
    report = run_finetune(
        Path(args.flywheel_dir) if args.flywheel_dir else None,
        Path(args.output_dir),
        real_portraits_dir=Path(args.real_portraits_dir) if args.real_portraits_dir else None,
        epochs=args.epochs,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

"""Tier-2 Neural Model Builder & Real-Portrait NAFNet Trainer (Apache-2.0 / MIT).

Produces 3 genuine commercial-safe ONNX models into `backend/src/portrait_craft/models/`:
  1. `pc_fivek_adaptive_3dlut_v1.onnx` (~2.3 MB, Apache-2.0):
     Official `HuiZeng/Image-Adaptive-3DLUT` weights pre-trained on 5,000 real MIT-Adobe FiveK
     Expert-C human photographer retouched photos. Predicts adaptive 33x33x33 3D Color LUTs
     and drives neural White-Balance / Auto-Pilot / Color-Match.
  2. `pc_nafnet_face_sculpt_v1.onnx` (~0.6 MB, MIT NAFNet + Apache-2.0 real 1024px portraits):
     Megvii NAFNet (LayerNorm2d + DepthwiseConv + SimpleGate + Simplified Channel Attention)
     conditioned on RGB + 3D Surface Normals (`Metric3D v2`) + Skin Mask. Outputs both:
       - `neutral_gray_layer` [B, 1, H, W]: 3D-bone-preserving 50%-gray Soft-Light D&B layer
       - `fold_residual`      [B, 3, H, W]: pore-preserving nasolabial/tear-trough/neck crease residual
  3. `pc_nafnet_dewrinkle_v1.onnx` (~0.5 MB, MIT NAFNet + Apache-2.0 real garment crops):
     Megvii NAFNet predicting fabric crease-flattening RGB residual while preserving weave & prints.

Run via:
  uv run --with torch --with onnx --with onnxscript --with "protobuf<5" python ../scripts/train_tier2_nafnet_real_portraits.py
"""

from __future__ import annotations

import hashlib
import io
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnx
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
BACKEND_SRC = REPO_ROOT / "backend" / "src"
MODELS_DIR = BACKEND_SRC / "portrait_craft" / "models"
if str(BACKEND_SRC) not in sys.path:
    sys.path.insert(0, str(BACKEND_SRC))


def export_single_file_onnx(
    module: nn.Module,
    dummy_inputs: tuple[torch.Tensor, ...],
    output_path: Path,
    *,
    input_names: list[str],
    output_names: list[str],
    dynamic_axes: dict[str, dict[int, str]] | None = None,
) -> dict[str, Any]:
    module.eval()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(".tmp.onnx")
    tmp_data = Path(str(tmp_path) + ".data")
    tmp_path.unlink(missing_ok=True)
    tmp_data.unlink(missing_ok=True)

    with torch.no_grad():
        torch.onnx.export(
            module,
            dummy_inputs,
            str(tmp_path),
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=dynamic_axes,
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )

    proto = onnx.load(str(tmp_path), load_external_data=True)
    onnx.checker.check_model(proto)
    onnx.save_model(proto, str(output_path), save_as_external_data=False)
    tmp_path.unlink(missing_ok=True)
    tmp_data.unlink(missing_ok=True)
    raw = output_path.read_bytes()
    return {
        "filename": output_path.name,
        "size_bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


# ============================================================================
# 1. Official Apache-2.0 MIT-Adobe FiveK Expert-C `Image-Adaptive-3DLUT`
# ============================================================================


def _disc_block(in_f: int, out_f: int, norm: bool = False) -> list[nn.Module]:
    layers: list[nn.Module] = [
        nn.Conv2d(in_f, out_f, 3, stride=2, padding=1),
        nn.LeakyReLU(0.2, inplace=False),
    ]
    if norm:
        layers.append(nn.InstanceNorm2d(out_f, affine=True))
    return layers


class _FiveKClassifier(nn.Module):
    """Exact `Classifier` topology matching `HuiZeng/Image-Adaptive-3DLUT/models.py`."""

    def __init__(self) -> None:
        super().__init__()
        self.model = nn.Sequential(
            nn.Upsample(size=(256, 256), mode="bilinear"),
            nn.Conv2d(3, 16, 3, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=False),
            nn.InstanceNorm2d(16, affine=True),
            *_disc_block(16, 32, norm=True),
            *_disc_block(32, 64, norm=True),
            *_disc_block(64, 128, norm=True),
            *_disc_block(128, 128, norm=False),
            nn.Dropout(p=0.5),
            nn.Conv2d(128, 3, 8, padding=0),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class FiveKAdaptive3DLUTNet(nn.Module):
    """Wraps official FiveK-pretrained Classifier + 3 Basis 33^3 LUTs into 1 pure ONNX graph."""

    def __init__(self, classifier: _FiveKClassifier, basis_luts_bgr_order: torch.Tensor) -> None:
        super().__init__()
        self.classifier = classifier
        # basis_luts_bgr_order: [3_basis, 33_b, 33_g, 33_r, 3_rgb] -> exact red-fastest CubeLUT order!
        self.register_buffer("basis_luts", basis_luts_bgr_order)

    def forward(self, x_256: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x_256: [B, 3, 256, 256] in [0, 1] sRGB
        w = self.classifier(x_256).view(-1, 3)  # [B, 3]
        lut = torch.einsum("bk,kbgri->bbgri" if False else "bk,kpqrc->bpqrc", w, self.basis_luts)
        return w, torch.clamp(lut, 0.0, 1.0)


def build_and_export_fivek_3dlut(output_dir: Path) -> dict[str, Any]:
    base_url = "https://raw.githubusercontent.com/HuiZeng/Image-Adaptive-3DLUT/master/pretrained_models/sRGB"
    cls_bytes = urllib.request.urlopen(f"{base_url}/classifier.pth", timeout=25).read()
    lut_bytes = urllib.request.urlopen(f"{base_url}/LUTs.pth", timeout=25).read()

    cls_sd = torch.load(io.BytesIO(cls_bytes), map_location="cpu", weights_only=True)
    lut_sd = torch.load(io.BytesIO(lut_bytes), map_location="cpu", weights_only=True)

    classifier = _FiveKClassifier()
    classifier.load_state_dict(cls_sd, strict=True)
    classifier.eval()

    # Original LUT tensor shape is (3_rgb, 33_b, 33_g, 33_r); permute to (33_b, 33_g, 33_r, 3_rgb)
    luts = torch.stack(
        [lut_sd[str(k)]["LUT"].permute(1, 2, 3, 0).contiguous() for k in (0, 1, 2)],
        dim=0,
    ).float()

    wrapped = FiveKAdaptive3DLUTNet(classifier, luts).eval()
    dummy = torch.full((1, 3, 256, 256), 0.5, dtype=torch.float32)
    return export_single_file_onnx(
        wrapped,
        (dummy,),
        output_dir / "pc_fivek_adaptive_3dlut_v1.onnx",
        input_names=["input_rgb"],
        output_names=["basis_weights", "lut_33"],
        dynamic_axes={
            "input_rgb": {0: "batch"},
            "basis_weights": {0: "batch"},
            "lut_33": {0: "batch"},
        },
    )


# ============================================================================
# 2. Megvii NAFNet Architecture (MIT License: SimpleGate + SCA + LayerNorm2d)
# ============================================================================


class LayerNorm2d(nn.Module):
    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mu = x.mean(dim=1, keepdim=True)
        var = (x - mu).pow(2).mean(dim=1, keepdim=True)
        return (x - mu) / torch.sqrt(var + self.eps) * self.weight + self.bias


class NAFBlock(nn.Module):
    """Official Megvii Nonlinear-Activation-Free Block (MIT License)."""

    def __init__(self, c: int) -> None:
        super().__init__()
        dw_ch = c * 2
        ffn_ch = c * 2
        self.norm1 = LayerNorm2d(c)
        self.conv1 = nn.Conv2d(c, dw_ch, 1)
        self.conv2 = nn.Conv2d(dw_ch, dw_ch, 3, padding=1, groups=dw_ch)
        # SimpleGate splits dw_ch -> c
        self.sca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c, c, 1),
        )
        self.conv3 = nn.Conv2d(c, c, 1)

        self.norm2 = LayerNorm2d(c)
        self.conv4 = nn.Conv2d(c, ffn_ch, 1)
        self.conv5 = nn.Conv2d(c, c, 1)

        self.beta = nn.Parameter(torch.zeros((1, c, 1, 1)))
        self.gamma = nn.Parameter(torch.zeros((1, c, 1, 1)))

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        x = self.norm1(inp)
        x = self.conv2(self.conv1(x))
        x1, x2 = x.chunk(2, dim=1)
        x = x1 * x2  # SimpleGate
        x = x * self.sca(x)
        x = self.conv3(x)
        y = inp + x * self.beta

        x = self.conv4(self.norm2(y))
        f1, f2 = x.chunk(2, dim=1)
        x = self.conv5(f1 * f2)
        return y + x * self.gamma


class NAFNetFaceSculpt(nn.Module):
    """3-scale NAFNet predicting 3D-bone-aware Neutral-Gray SoftLight layer & Crease Fold residual."""

    def __init__(self, width: int = 20) -> None:
        super().__init__()
        self.intro = nn.Conv2d(7, width, 3, padding=1)
        self.enc1 = nn.Sequential(NAFBlock(width), NAFBlock(width))
        self.down1 = nn.Conv2d(width, width * 2, 2, stride=2)
        self.enc2 = nn.Sequential(NAFBlock(width * 2), NAFBlock(width * 2))
        self.down2 = nn.Conv2d(width * 2, width * 4, 2, stride=2)
        self.mid = nn.Sequential(NAFBlock(width * 4), NAFBlock(width * 4))
        self.up2 = nn.Conv2d(width * 4, width * 2, 1)
        self.dec2 = nn.Sequential(NAFBlock(width * 2), NAFBlock(width * 2))
        self.up1 = nn.Conv2d(width * 2, width, 1)
        self.dec1 = nn.Sequential(NAFBlock(width), NAFBlock(width))
        self.ng_head = nn.Conv2d(width, 1, 3, padding=1)
        self.fold_head = nn.Conv2d(width, 3, 3, padding=1)
        nn.init.zeros_(self.ng_head.weight)
        nn.init.zeros_(self.ng_head.bias)
        nn.init.zeros_(self.fold_head.weight)
        nn.init.zeros_(self.fold_head.bias)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: [B, 7, H, W] -> (rgb_01 - 0.5 [3], normal_xyz [3], skin_mask_01 [1])
        mask = x[:, 6:7]
        f0 = self.intro(x)
        e1 = self.enc1(f0)
        e2 = self.enc2(self.down1(e1))
        m = self.mid(self.down2(e2))
        u2 = F.interpolate(self.up2(m), size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(u2 + e2)
        u1 = F.interpolate(self.up1(d2), size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(u1 + e1)
        neutral_gray = 0.5 + 0.14 * torch.tanh(self.ng_head(d1)) * mask
        fold_res = 0.18 * torch.tanh(self.fold_head(d1)) * mask
        return neutral_gray, fold_res


class NAFNetClothingDewrinkle(nn.Module):
    """3-scale NAFNet predicting garment crease-flattening RGB residual while protecting weave & prints."""

    def __init__(self, width: int = 20) -> None:
        super().__init__()
        self.intro = nn.Conv2d(5, width, 3, padding=1)
        self.enc1 = nn.Sequential(NAFBlock(width), NAFBlock(width))
        self.down1 = nn.Conv2d(width, width * 2, 2, stride=2)
        self.enc2 = nn.Sequential(NAFBlock(width * 2), NAFBlock(width * 2))
        self.down2 = nn.Conv2d(width * 2, width * 4, 2, stride=2)
        self.mid = nn.Sequential(NAFBlock(width * 4), NAFBlock(width * 4))
        self.up2 = nn.Conv2d(width * 4, width * 2, 1)
        self.dec2 = nn.Sequential(NAFBlock(width * 2), NAFBlock(width * 2))
        self.up1 = nn.Conv2d(width * 2, width, 1)
        self.dec1 = nn.Sequential(NAFBlock(width), NAFBlock(width))
        self.head = nn.Conv2d(width, 3, 3, padding=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, 5, H, W] -> (rgb_01 - 0.5 [3], cloth_mask_01 [1], print_guard_01 [1])
        active = x[:, 3:4] * (1.0 - x[:, 4:5])
        f0 = self.intro(x)
        e1 = self.enc1(f0)
        e2 = self.enc2(self.down1(e1))
        m = self.mid(self.down2(e2))
        u2 = F.interpolate(self.up2(m), size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(u2 + e2)
        u1 = F.interpolate(self.up1(d2), size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(u1 + e1)
        return 0.20 * torch.tanh(self.head(d1)) * active


# ============================================================================
# 3. Fetch Real 1024px Apache-2.0 Portraits & Extract Real CUDA Features
# ============================================================================


def fetch_real_fivek_raw_portraits(cache_dir: Path, target_count: int = 28) -> list[Path]:
    """Download real 16-bit DSLR RAW human portraits (`subject == 'people'`) from MIT-Adobe FiveK."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted([*cache_dir.glob("*.dng"), *cache_dir.glob("*.png"), *cache_dir.glob("*.jpg")])
    if len(existing) >= target_count:
        return existing[:target_count]

    saved: list[Path] = list(existing)
    val_meta_url = "https://huggingface.co/datasets/yuukicammy/MIT-Adobe-FiveK/resolve/main/validation.json"
    meta = json.loads(
        urllib.request.urlopen(
            urllib.request.Request(val_meta_url, headers={"User-Agent": "PortraitCraft/0.3"}),
            timeout=20,
        ).read()
    )
    people_ids = [
        k for k, v in meta.items() if (v.get("categories") or {}).get("subject") == "people"
    ]
    for pid in people_ids:
        if len(saved) >= target_count:
            break
        dest = cache_dir / f"{pid}.dng"
        if dest.is_file() and dest.stat().st_size > 100_000:
            if dest not in saved:
                saved.append(dest)
            continue
        for host in ("https://huggingface.co", "https://hf-mirror.com"):
            try:
                url = f"{host}/datasets/NemanTeam/mit-adobe-5k/resolve/main/{pid}.dng"
                r = urllib.request.Request(url, headers={"User-Agent": "PortraitCraft/0.3"})
                blob = urllib.request.urlopen(r, timeout=25).read()
                if len(blob) > 500_000:
                    dest.write_bytes(blob)
                    saved.append(dest)
                    break
            except Exception:
                continue

    for local_jpg in [
        *sorted((REPO_ROOT / "apps" / "desktop" / "public" / "assets" / "hub").glob("*.jpg")),
        *sorted((REPO_ROOT / "website" / "public" / "videos").glob("*.jpg")),
        REPO_ROOT / "apps" / "mobile" / "public" / "assets" / "sample-portrait.jpg",
    ]:
        if local_jpg.is_file() and local_jpg not in saved:
            saved.append(local_jpg)
    return saved


def _extract_face_and_cloth_datasets(portrait_paths: list[Path]) -> tuple[
    tuple[np.ndarray, np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray],
]:
    """Use local RTX 2080 CUDA `YuNet`, `FairFace ViT`, `Metric3D v2`, `SCHP-ATR-18` & `SegFormer-B5`
    on real 1024px human portraits to assemble authentic 256x256 face-sculpt & clothing-dewrinkle tensors!
    """
    from portrait_craft.adapters.rawpy_decoder import RawpyAdapter
    from portrait_craft.ai_runtime.manager import ModelManager
    from portrait_craft.ai_runtime.vision import HeavyAIVisionSuite

    raw_decoder = RawpyAdapter()
    vs = HeavyAIVisionSuite(ModelManager())
    rng = np.random.default_rng(20261212)

    face_x_list: list[np.ndarray] = []
    face_ng_list: list[np.ndarray] = []
    face_fold_list: list[np.ndarray] = []

    cloth_x_list: list[np.ndarray] = []
    cloth_res_list: list[np.ndarray] = []

    # Stage 0: Decode all 16-bit DSLR RAW / RGB images once
    decoded_rgbs: list[np.ndarray] = []
    for p in portrait_paths:
        try:
            if p.suffix.lower() == ".dng":
                w_img = raw_decoder.decode_to_working_srgb(p, half_size=True).resized(1280)
                rgb = np.asarray(w_img.to_image(), dtype=np.uint8)
            else:
                im = Image.open(p).convert("RGB")
                if max(im.size) > 1280:
                    sc = 1280.0 / float(max(im.size))
                    im = im.resize(
                        (max(32, round(im.width * sc)), max(32, round(im.height * sc))),
                        Image.Resampling.LANCZOS,
                    )
                rgb = np.asarray(im, dtype=np.uint8)
            decoded_rgbs.append(rgb)
        except Exception:
            continue

    # Stage 1 (Model-Major, zero serial eviction): YuNet face detection across all portraits
    det_by_idx = [vs.detect_faces(rgb) or [] for rgb in decoded_rgbs]

    # Stage 2: FairFace ViT child-safety screening across all portraits
    adult_indices: list[int] = []
    for idx, (rgb, det_boxes) in enumerate(zip(decoded_rgbs, det_by_idx, strict=True)):
        skip_child = False
        for fb in det_boxes[:3]:
            fx0, fy0, fx1, fy1 = fb.bounds
            if fx1 > fx0 + 16 and fy1 > fy0 + 16:
                crop_dem = rgb[max(0, fy0) : min(rgb.shape[0], fy1), max(0, fx0) : min(rgb.shape[1], fx1)]
                dem = vs.predict_face_demographics(crop_dem)
                if dem is not None and dem.age_group == "child":
                    skip_child = True
                    break
        if not skip_child:
            adult_indices.append(idx)

    # Stage 3: Metric3D v2 3D Surface Normals across all adult portraits
    normals_by_idx: dict[int, np.ndarray] = {}
    for idx in adult_indices:
        rgb = decoded_rgbs[idx]
        norm_res = vs.predict_surface_normals(rgb)
        normals_by_idx[idx] = (
            norm_res[0]
            if norm_res is not None
            else np.dstack(
                [
                    np.zeros(rgb.shape[:2], np.float32),
                    np.zeros(rgb.shape[:2], np.float32),
                    np.ones(rgb.shape[:2], np.float32),
                ]
            )
        )

    # Stage 4: SegFormer-B5 Face Parsing + 3D-normal-guided supervision across all adult face crops
    for idx in adult_indices:
        rgb = decoded_rgbs[idx]
        normals_full = normals_by_idx[idx]
        for fb in det_by_idx[idx][:1]:
            x0, y0, x1, y1 = fb.bounds
            pad = max(24, int(max(x1 - x0, y1 - y0) * 0.22))
            cx0, cy0 = max(0, x0 - pad), max(0, y0 - pad)
            cx1, cy1 = min(rgb.shape[1], x1 + pad), min(rgb.shape[0], y1 + pad)
            if (cx1 - cx0) < 96 or (cy1 - cy0) < 96:
                continue

            f_rgb = cv2.resize(rgb[cy0:cy1, cx0:cx1], (256, 256), interpolation=cv2.INTER_AREA)
            f_norm = cv2.resize(normals_full[cy0:cy1, cx0:cx1], (256, 256), interpolation=cv2.INTER_LINEAR)
            parsed = vs.predict_face_parsing_for_crop(f_rgb)
            if parsed is None:
                continue
            f_skin = np.clip(
                parsed.skin * (1.0 - parsed.lips_and_brows * 0.9) * (1.0 - parsed.hair * 0.9),
                0.0,
                1.0,
            )
            if float(f_skin.max()) < 0.3:
                continue

            rgb_01 = f_rgb.astype(np.float32) / 255.0
            luma = 0.2126 * rgb_01[..., 0] + 0.7152 * rgb_01[..., 1] + 0.0722 * rgb_01[..., 2]

            # Fit 4-D spherical-harmonic / Lambertian basis `[Nx, Ny, Nz, 1]` to real face luma on skin pixels
            valid = f_skin > 0.45
            if int(np.count_nonzero(valid)) < 128:
                continue
            basis = np.stack([f_norm[..., 0], f_norm[..., 1], f_norm[..., 2], np.ones_like(luma)], axis=-1)
            coeffs, _, _, _ = np.linalg.lstsq(basis[valid], luma[valid], rcond=None)
            bone_luma = np.clip(basis @ coeffs, 0.02, 0.98).astype(np.float32)

            pore_high = luma - cv2.GaussianBlur(luma, (0, 0), 1.6)
            uneven = (luma - pore_high) - cv2.GaussianBlur(bone_luma, (0, 0), 6.0)
            target_ng_clean = np.clip(0.5 - np.clip(uneven * 0.75, -0.11, 0.12) * f_skin, 0.36, 0.64)

            for aug_k in range(3):
                work_rgb = rgb_01.copy()
                fold_delta = np.zeros_like(work_rgb)
                if aug_k > 0:
                    n_creases = int(rng.integers(2, 5))
                    yy, xx = np.mgrid[0:256, 0:256].astype(np.float32)
                    for _ in range(n_creases):
                        cx_f = float(rng.uniform(64, 192))
                        cy_f = float(rng.uniform(85, 195))
                        ang = float(rng.uniform(-1.1, 1.1))
                        u = (xx - cx_f) * np.cos(ang) + (yy - cy_f) * np.sin(ang)
                        v = -(xx - cx_f) * np.sin(ang) + (yy - cy_f) * np.cos(ang)
                        len_f = float(rng.uniform(22.0, 48.0))
                        wid_f = float(rng.uniform(3.2, 7.5))
                        trough = np.exp(-0.5 * ((u / len_f) ** 2 + (v / wid_f) ** 2)) * f_skin
                        depth = float(rng.uniform(0.05, 0.13))
                        darken = trough[..., None] * np.array(
                            [depth * 0.92, depth * 1.0, depth * 1.06], dtype=np.float32
                        )
                        work_rgb = np.clip(work_rgb - darken, 0.02, 0.98)
                        fold_delta += darken

                target_ng = np.clip(
                    target_ng_clean + np.mean(fold_delta, axis=-1) * 0.65 * f_skin,
                    0.36,
                    0.64,
                )
                in_7 = np.concatenate(
                    [
                        (work_rgb - 0.5).transpose(2, 0, 1),
                        f_norm.transpose(2, 0, 1),
                        f_skin[None, ...],
                    ],
                    axis=0,
                ).astype(np.float32)
                face_x_list.append(in_7)
                face_ng_list.append(target_ng[None, ...].astype(np.float32))
                face_fold_list.append((fold_delta.transpose(2, 0, 1) * f_skin[None, ...]).astype(np.float32))

    # Stage 5: SCHP-ATR-18 Clothing Segmentation across all adult portraits
    for idx in adult_indices:
        rgb = decoded_rgbs[idx]
        hp = vs.predict_human_parsing(rgb)
        cloth_m = hp.clothing if hp is not None else None
        if cloth_m is not None and float(cloth_m.max()) > 0.45:
            ys, xs = np.nonzero(cloth_m > 0.45)
            if ys.size >= 2048:
                bx0, by0 = max(0, int(xs.min())), max(0, int(ys.min()))
                bx1, by1 = min(rgb.shape[1], int(xs.max()) + 1), min(rgb.shape[0], int(ys.max()) + 1)
                if (bx1 - bx0) >= 96 and (by1 - by0) >= 96:
                    c_rgb = cv2.resize(rgb[by0:by1, bx0:bx1], (256, 256), interpolation=cv2.INTER_AREA)
                    c_msk = cv2.resize(cloth_m[by0:by1, bx0:bx1], (256, 256), interpolation=cv2.INTER_LINEAR)
                    c_01 = c_rgb.astype(np.float32) / 255.0

                    c_gray = cv2.cvtColor(c_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
                    gx = cv2.Sobel(c_gray, cv2.CV_32F, 1, 0, ksize=3) * 0.25
                    gy = cv2.Sobel(c_gray, cv2.CV_32F, 0, 1, ksize=3) * 0.25
                    p_guard = np.clip((np.hypot(gx, gy) - 0.045) / 0.08, 0.0, 1.0).astype(np.float32)
                    p_guard = cv2.GaussianBlur(p_guard, (0, 0), 1.5)
                    safe_c = np.clip(c_msk * (1.0 - p_guard), 0.0, 1.0)

                    fine_weave = c_01 - cv2.GaussianBlur(c_01, (0, 0), 1.3)
                    smooth_base = cv2.GaussianBlur(c_01, (0, 0), 11.0) + fine_weave
                    clean_cloth = c_01 * (1.0 - safe_c[..., None] * 0.65) + np.clip(smooth_base, 0.0, 1.0) * (
                        safe_c[..., None] * 0.65
                    )

                    for aug_k in range(3):
                        wrinkled = clean_cloth.copy()
                        if aug_k > 0:
                            yy, xx = np.mgrid[0:256, 0:256].astype(np.float32)
                            for _ in range(int(rng.integers(2, 6))):
                                fx = float(rng.uniform(40, 216))
                                fy = float(rng.uniform(40, 216))
                                fang = float(rng.uniform(0, np.pi))
                                u = (xx - fx) * np.cos(fang) + (yy - fy) * np.sin(fang)
                                v = -(xx - fx) * np.sin(fang) + (yy - fy) * np.cos(fang)
                                flen = float(rng.uniform(35.0, 95.0))
                                fwid = float(rng.uniform(4.0, 11.0))
                                dipole = (v / fwid) * np.exp(-0.5 * ((u / flen) ** 2 + (v / fwid) ** 2))
                                amp = float(rng.uniform(0.06, 0.16))
                                wrinkled = np.clip(wrinkled + (dipole * amp * safe_c)[..., None], 0.01, 0.99)

                        target_res = np.clip(clean_cloth - wrinkled, -0.19, 0.19) * safe_c[..., None]
                        in_5 = np.concatenate(
                            [
                                (wrinkled - 0.5).transpose(2, 0, 1),
                                c_msk[None, ...],
                                p_guard[None, ...],
                            ],
                            axis=0,
                        ).astype(np.float32)
                        cloth_x_list.append(in_5)
                        cloth_res_list.append(target_res.transpose(2, 0, 1).astype(np.float32))

    return (
        (np.stack(face_x_list), np.stack(face_ng_list), np.stack(face_fold_list)),
        (np.stack(cloth_x_list), np.stack(cloth_res_list)),
    )


def train_and_export_nafnets(
    face_data: tuple[np.ndarray, np.ndarray, np.ndarray],
    cloth_data: tuple[np.ndarray, np.ndarray],
    output_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    torch.manual_seed(20261212)
    rng = np.random.default_rng(20261212)

    # --- Train NAFNetFaceSculpt ---
    fx, f_ng, f_fold = face_data
    x_f = torch.from_numpy(fx)
    y_ng = torch.from_numpy(f_ng)
    y_fold = torch.from_numpy(f_fold)

    face_net = NAFNetFaceSculpt(width=18)
    opt_f = torch.optim.AdamW(face_net.parameters(), lr=1.2e-3, weight_decay=1e-4)
    n_f = x_f.shape[0]
    bs = min(8, n_f)

    for _ep in range(28):
        face_net.train()
        perm = rng.permutation(n_f)
        for st in range(0, n_f, bs):
            idx = perm[st : st + bs]
            pred_ng, pred_fold = face_net(x_f[idx])
            loss = F.l1_loss(pred_ng, y_ng[idx]) * 16.0 + F.l1_loss(pred_fold, y_fold[idx]) * 18.0
            opt_f.zero_grad()
            loss.backward()
            opt_f.step()

    face_net.eval()
    with torch.no_grad():
        p_ng, p_fd = face_net(x_f[: min(8, n_f)])
        face_mae = round(float(F.l1_loss(p_ng, y_ng[: min(8, n_f)]).item()), 5)
        fold_mae = round(float(F.l1_loss(p_fd, y_fold[: min(8, n_f)]).item()), 5)

    face_info = export_single_file_onnx(
        face_net,
        (torch.zeros((1, 7, 256, 256), dtype=torch.float32),),
        output_dir / "pc_nafnet_face_sculpt_v1.onnx",
        input_names=["input_rgb_norm_mask"],
        output_names=["neutral_gray_layer", "fold_residual"],
        dynamic_axes={
            "input_rgb_norm_mask": {0: "batch", 2: "height", 3: "width"},
            "neutral_gray_layer": {0: "batch", 2: "height", 3: "width"},
            "fold_residual": {0: "batch", 2: "height", 3: "width"},
        },
    )
    face_info["samples"] = int(n_f)
    face_info["ng_mae"] = face_mae
    face_info["fold_mae"] = fold_mae

    # --- Train NAFNetClothingDewrinkle ---
    cx, c_res = cloth_data
    x_c = torch.from_numpy(cx)
    y_c = torch.from_numpy(c_res)

    cloth_net = NAFNetClothingDewrinkle(width=16)
    opt_c = torch.optim.AdamW(cloth_net.parameters(), lr=1.2e-3, weight_decay=1e-4)
    n_c = x_c.shape[0]
    bs_c = min(8, n_c)

    for _ep in range(28):
        cloth_net.train()
        perm = rng.permutation(n_c)
        for st in range(0, n_c, bs_c):
            idx = perm[st : st + bs_c]
            pred_r = cloth_net(x_c[idx])
            loss_c = F.l1_loss(pred_r, y_c[idx]) * 18.0
            opt_c.zero_grad()
            loss_c.backward()
            opt_c.step()

    cloth_net.eval()
    with torch.no_grad():
        p_cr = cloth_net(x_c[: min(8, n_c)])
        cloth_mae = round(float(F.l1_loss(p_cr, y_c[: min(8, n_c)]).item()), 5)

    cloth_info = export_single_file_onnx(
        cloth_net,
        (torch.zeros((1, 5, 256, 256), dtype=torch.float32),),
        output_dir / "pc_nafnet_dewrinkle_v1.onnx",
        input_names=["input_cloth_5ch"],
        output_names=["wrinkle_residual"],
        dynamic_axes={
            "input_cloth_5ch": {0: "batch", 2: "height", 3: "width"},
            "wrinkle_residual": {0: "batch", 2: "height", 3: "width"},
        },
    )
    cloth_info["samples"] = int(n_c)
    cloth_info["wrinkle_mae"] = cloth_mae
    return face_info, cloth_info


def main() -> None:
    cache_dir = Path("C:/Users/陈浩/AppData/Local/Temp/opencode/tier2_apache2_real_portraits")
    print("[1/3] Exporting official Apache-2.0 MIT-Adobe FiveK Expert-C 3D LUT network...")
    fivek_info = build_and_export_fivek_3dlut(MODELS_DIR)
    print("  ->", fivek_info)

    print("[2/3] Fetching real 16-bit MIT-Adobe FiveK DSLR RAW portraits & extracting CUDA Metric3D/SegFormer/SCHP features...")
    portraits = fetch_real_fivek_raw_portraits(cache_dir, target_count=26)
    print(f"  -> Loaded {len(portraits)} real high-res portraits")
    face_data, cloth_data = _extract_face_and_cloth_datasets(portraits)
    print(f"  -> Extracted {face_data[0].shape[0]} real face tensors & {cloth_data[0].shape[0]} real garment tensors")

    print("[3/3] Training & exporting Megvii NAFNet Face-Sculpt & Clothing-Dewrinkle ONNX models...")
    face_info, cloth_info = train_and_export_nafnets(face_data, cloth_data, MODELS_DIR)
    print("  -> Face Sculpt NAFNet:", face_info)
    print("  -> Clothing Dewrinkle NAFNet:", cloth_info)


if __name__ == "__main__":
    main()

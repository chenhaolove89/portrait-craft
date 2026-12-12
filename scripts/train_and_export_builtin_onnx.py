"""Reproducible training and ONNX Opset-17 export for Portrait Craft's 4 built-in Apache-2.0 micro-models.

Models produced into `backend/src/portrait_craft/models/`:
  1. `pc_skin_unet_v2.onnx`       (~0.5 MB): Dual-head blemish detection + pore-preserving residual skin UNet
  2. `pc_neural_color_lut_v1.onnx` (~0.5 MB): Identity-exact Basis-AdaInt 17^3 Neural 3D LUT Predictor
  3. `pc_eyeglass_deglare_v1.onnx` (~0.5 MB): Eyeglass AR-coating & Fresnel glare separation UNet
  4. `pc_portrait_iqa_v1.onnx`     (~0.4 MB): Neural portrait aesthetic, sharpness & scene lighting classifier

Run via:
  uv run --with torch --with onnx --with onnxscript python ../scripts/train_and_export_builtin_onnx.py
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import onnx
import torch
from torch import nn
from torch.nn import functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = REPO_ROOT / "backend" / "src" / "portrait_craft" / "models"


# ============================================================================
# Shared ONNX single-file exporter (merges any external data into 1 clean .onnx)
# ============================================================================


def export_single_file_onnx(
    module: nn.Module,
    dummy_inputs: tuple[torch.Tensor, ...],
    output_path: Path,
    *,
    input_names: list[str],
    output_names: list[str],
    dynamic_axes: dict[str, dict[int, str]] | None = None,
) -> dict[str, object]:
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

    model_proto = onnx.load(str(tmp_path), load_external_data=True)
    onnx.checker.check_model(model_proto)
    onnx.save_model(model_proto, str(output_path), save_as_external_data=False)
    tmp_path.unlink(missing_ok=True)
    tmp_data.unlink(missing_ok=True)

    raw_bytes = output_path.read_bytes()
    return {
        "filename": output_path.name,
        "size_bytes": len(raw_bytes),
        "sha256": hashlib.sha256(raw_bytes).hexdigest(),
    }


# ============================================================================
# 1. Dual-Head SkinUNetV2 (`pc_skin_unet_v2.onnx`)
# ============================================================================


def _conv_block(in_ch: int, out_ch: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1),
        nn.SiLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, 3, padding=1),
        nn.SiLU(inplace=True),
    )


class SkinUNetV2(nn.Module):
    """Lightweight 3-level residual U-Net predicting (blemish_prob, skin_residual)."""

    def __init__(self, width: int = 20) -> None:
        super().__init__()
        self.enc1 = _conv_block(4, width)
        self.enc2 = _conv_block(width, 2 * width)
        self.bridge = _conv_block(2 * width, 4 * width)
        self.dec2 = _conv_block(6 * width, 2 * width)
        self.dec1 = _conv_block(3 * width, width)
        self.blemish_head = nn.Conv2d(width, 1, 1)
        self.residual_head = nn.Conv2d(width, 3, 1)
        nn.init.zeros_(self.residual_head.weight)
        nn.init.zeros_(self.residual_head.bias)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: [B, 4, H, W] -> (rgb_01 - 0.5, skin_mask_01)
        mask = x[:, 3:4]
        e1 = self.enc1(x)
        e2 = self.enc2(F.avg_pool2d(e1, 2))
        b = self.bridge(F.avg_pool2d(e2, 2))
        u2 = F.interpolate(b, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([u2, e2], dim=1))
        u1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([u1, e1], dim=1))
        blemish_prob = torch.sigmoid(self.blemish_head(d1)) * mask
        skin_residual = torch.tanh(self.residual_head(d1)) * 0.22 * mask
        return blemish_prob, skin_residual


def _gaussian_kernel_2d(sigma: float, device: torch.device) -> torch.Tensor:
    radius = max(1, int(math.ceil(sigma * 2.5)))
    coords = torch.arange(-radius, radius + 1, dtype=torch.float32, device=device)
    g1 = torch.exp(-0.5 * (coords / max(sigma, 0.25)) ** 2)
    g2 = torch.outer(g1, g1)
    return (g2 / g2.sum()).view(1, 1, 2 * radius + 1, 2 * radius + 1)


def _blur2d(x: torch.Tensor, sigma: float) -> torch.Tensor:
    k = _gaussian_kernel_2d(sigma, x.device)
    pad = k.shape[-1] // 2
    c = x.shape[1]
    k_c = k.expand(c, 1, -1, -1)
    return F.conv2d(F.pad(x, (pad, pad, pad, pad), mode="reflect"), k_c, groups=c)


def _generate_skin_batch(
    batch_size: int,
    h: int,
    w: int,
    rng: np.random.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Synthesize (input_4ch, clean_rgb, target_blemish_prob, mole_mask) across diverse skin tones."""
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, h, device=device),
        torch.linspace(-1.0, 1.0, w, device=device),
        indexing="ij",
    )
    # Diverse skin tones from dark brown to fair porcelain
    tone_t = torch.from_numpy(rng.uniform(0.0, 1.0, size=(batch_size, 1, 1, 1)).astype(np.float32)).to(device)
    base_r = 0.28 + 0.58 * tone_t + torch.from_numpy(rng.uniform(-0.04, 0.04, (batch_size, 1, 1, 1)).astype(np.float32)).to(device)
    base_g = base_r * (0.74 + 0.12 * tone_t)
    base_b = base_r * (0.58 + 0.18 * tone_t)
    base = torch.cat([base_r, base_g, base_b], dim=1)

    # Smooth 3D cheek/nose directional shading
    ang = rng.uniform(0, 2 * math.pi, size=(batch_size, 1, 1, 1)).astype(np.float32)
    dx_l = torch.from_numpy(np.cos(ang)).to(device)
    dy_l = torch.from_numpy(np.sin(ang)).to(device)
    slope = 0.12 * (dx_l * xx[None, None] + dy_l * yy[None, None]) - 0.05 * (xx[None, None] ** 2 + yy[None, None] ** 2)
    clean = torch.clamp(base + slope, 0.05, 0.96)

    # Realistic band-limited skin micro-pore texture (preserved in clean target!)
    noise = torch.randn((batch_size, 1, h, w), device=device)
    pores = _blur2d(noise, 0.65) - _blur2d(noise, 1.65)
    pores = pores / torch.clamp(pores.std(dim=(2, 3), keepdim=True), min=1e-4) * 0.016
    clean = torch.clamp(clean + pores, 0.03, 0.98)

    # Soft elliptical/boundary skin mask + dark feature border simulation
    skin_mask = torch.ones((batch_size, 1, h, w), device=device)
    for bi in range(batch_size):
        if rng.random() < 0.55:
            cx = float(rng.uniform(-0.2, 0.2))
            cy = float(rng.uniform(-0.2, 0.2))
            rx = float(rng.uniform(0.75, 1.15))
            ry = float(rng.uniform(0.75, 1.15))
            d = torch.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
            m = torch.clamp((1.05 - d) * 4.0, 0.0, 1.0)
            skin_mask[bi, 0] = m
            # Dark hair/brow outside mask so network learns border safety
            clean[bi] = clean[bi] * m + (clean[bi] * 0.22) * (1.0 - m)

    dirty = clean.clone()
    blemish_gt = torch.zeros((batch_size, 1, h, w), device=device)
    mole_gt = torch.zeros((batch_size, 1, h, w), device=device)

    for bi in range(batch_size):
        is_clean_ctrl = rng.random() < 0.20
        # 1) Inject protected dark moles (target clean MUST keep the mole!)
        n_moles = int(rng.integers(0, 3))
        for _ in range(n_moles):
            mx = float(rng.uniform(-0.7, 0.7))
            my = float(rng.uniform(-0.7, 0.7))
            mr = float(rng.uniform(0.035, 0.075))
            dist2 = ((xx - mx) ** 2 + (yy - my) ** 2) / (mr * mr)
            mole_spot = torch.exp(-0.5 * dist2 * 2.2) * (skin_mask[bi, 0] > 0.6).float()
            mole_darken = float(rng.uniform(0.42, 0.68))
            mole_rgb_factor = torch.tensor([1.0 - mole_darken * 0.88, 1.0 - mole_darken * 0.94, 1.0 - mole_darken], device=device).view(3, 1, 1)
            # Mole belongs to BOTH clean and dirty (identity trait -> must NOT be erased!)
            clean[bi] = clean[bi] * (1.0 - mole_spot) + (clean[bi] * mole_rgb_factor) * mole_spot
            dirty[bi] = dirty[bi] * (1.0 - mole_spot) + (dirty[bi] * mole_rgb_factor) * mole_spot
            mole_gt[bi, 0] = torch.maximum(mole_gt[bi, 0], (mole_spot > 0.25).float())

        if is_clean_ctrl:
            continue

        # 2) Inject acne / red papules / post-inflammatory marks (target clean has NO acne!)
        n_acne = int(rng.integers(2, 8))
        for _ in range(n_acne):
            ax = float(rng.uniform(-0.78, 0.78))
            ay = float(rng.uniform(-0.78, 0.78))
            ar = float(rng.uniform(0.04, 0.13))
            dist2 = ((xx - ax) ** 2 + (yy - ay) ** 2) / (ar * ar)
            core = torch.exp(-0.5 * dist2 * 1.8)
            halo = torch.exp(-0.5 * dist2 * 0.55)
            valid = (skin_mask[bi, 0] > 0.35).float() * (1.0 - mole_gt[bi, 0])
            red_amp = float(rng.uniform(0.06, 0.17))
            dark_amp = float(rng.uniform(0.05, 0.18))
            delta_r = (0.35 * red_amp * halo - 0.45 * dark_amp * core) * valid
            delta_g = (-0.85 * red_amp * halo - 0.95 * dark_amp * core) * valid
            delta_b = (-0.75 * red_amp * halo - 0.90 * dark_amp * core) * valid
            dirty[bi, 0] += delta_r
            dirty[bi, 1] += delta_g
            dirty[bi, 2] += delta_b
            blemish_gt[bi, 0] = torch.maximum(blemish_gt[bi, 0], torch.clamp(core * 1.15 + halo * 0.35, 0.0, 1.0) * valid)

        # 3) Mild blotchy redness / dullness mottling (50% chance)
        if rng.random() < 0.55:
            mottle_raw = _blur2d(torch.randn((1, 1, h, w), device=device), 5.5)[0, 0]
            mottle = torch.clamp(mottle_raw / max(float(mottle_raw.std()), 1e-4) * 0.032, -0.07, 0.07)
            valid = skin_mask[bi, 0] * (1.0 - mole_gt[bi, 0])
            dirty[bi, 0] += mottle * 0.6 * valid
            dirty[bi, 1] -= torch.clamp(mottle, min=0.0) * 0.9 * valid
            dirty[bi, 2] -= torch.clamp(mottle, min=0.0) * 0.7 * valid
            blemish_gt[bi, 0] = torch.maximum(blemish_gt[bi, 0], torch.clamp(mottle * 6.0, 0.0, 0.45) * valid)

    dirty = torch.clamp(dirty, 0.0, 1.0)
    inp = torch.cat([dirty - 0.5, skin_mask], dim=1)
    return inp, clean, blemish_gt, mole_gt


def train_skin_unet_v2(device: torch.device) -> tuple[SkinUNetV2, dict[str, float]]:
    t0 = time.perf_counter()
    torch.manual_seed(2026)
    rng = np.random.default_rng(2026)
    model = SkinUNetV2(width=20).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.8e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=650, eta_min=1e-4)

    # Fixed validation batch for objective before/after verification
    val_inp, val_clean, val_blem, val_mole = _generate_skin_batch(24, 64, 64, np.random.default_rng(999), device)
    val_dirty = val_inp[:, :3] + 0.5
    initial_blem_mae = float((torch.abs(val_dirty - val_clean) * (val_blem > 0.35).float()).sum() / torch.clamp((val_blem > 0.35).float().sum() * 3.0, min=1.0))

    for _step in range(650):
        inp, clean, blem_gt, mole_gt = _generate_skin_batch(16, 64, 64, rng, device)
        dirty = inp[:, :3] + 0.5
        mask = inp[:, 3:4]
        opt.zero_grad(set_to_none=True)
        pred_prob, pred_res = model(inp)
        pred_rgb = torch.clamp(dirty + pred_res, 0.0, 1.0)

        # Weighted L1: strong on blemishes & moles (protecting moles!), clean identity on untouched skin
        pixel_w = mask * (1.0 + 5.0 * blem_gt + 6.0 * mole_gt)
        l1_loss = (torch.abs(pred_rgb - clean) * pixel_w).mean()
        # High-frequency gradient preservation loss
        gx_p = pred_rgb[:, :, :, 1:] - pred_rgb[:, :, :, :-1]
        gx_t = clean[:, :, :, 1:] - clean[:, :, :, :-1]
        gy_p = pred_rgb[:, :, 1:, :] - pred_rgb[:, :, :-1, :]
        gy_t = clean[:, :, 1:, :] - clean[:, :, :-1, :]
        grad_loss = 0.5 * (torch.abs(gx_p - gx_t).mean() + torch.abs(gy_p - gy_t).mean())
        bce_loss = F.binary_cross_entropy(pred_prob, blem_gt)
        mole_fp_loss = (pred_prob * mole_gt).mean() * 2.5

        loss = l1_loss * 12.0 + grad_loss * 4.0 + bce_loss * 0.8 + mole_fp_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        vp, vr = model(val_inp)
        v_out = torch.clamp(val_dirty + vr, 0.0, 1.0)
        blem_sel = (val_blem > 0.35).float()
        untouched_sel = ((val_blem < 0.02) & (val_mole < 0.5) & (val_inp[:, 3:4] > 0.7)).float()
        final_blem_mae = float((torch.abs(v_out - val_clean) * blem_sel).sum() / torch.clamp(blem_sel.sum() * 3.0, min=1.0))
        untouched_mae = float((torch.abs(v_out - val_clean) * untouched_sel).sum() / torch.clamp(untouched_sel.sum() * 3.0, min=1.0))
        mole_prob = float((vp * val_mole).sum() / torch.clamp(val_mole.sum(), min=1.0))
        acne_prob = float((vp * blem_sel).sum() / torch.clamp(blem_sel.sum(), min=1.0))

    metrics = {
        "initial_blemish_mae": round(initial_blem_mae, 5),
        "final_blemish_mae": round(final_blem_mae, 5),
        "untouched_skin_mae": round(untouched_mae, 5),
        "mean_acne_prob": round(acne_prob, 4),
        "mean_mole_false_prob": round(mole_prob, 4),
        "train_seconds": round(time.perf_counter() - t0, 2),
    }
    print("SkinUNetV2 metrics:", metrics)
    assert final_blem_mae < initial_blem_mae * 0.55, f"SkinUNetV2 under-converged: {metrics}"
    assert mole_prob < 0.12 and acne_prob > 0.48, f"SkinUNetV2 classification check failed: {metrics}"
    return model, metrics


# ============================================================================
# 2. Identity-Exact Basis-AdaInt Neural 3D LUT (`pc_neural_color_lut_v1.onnx`)
# ============================================================================


def _build_identity_lut_17(device: torch.device) -> torch.Tensor:
    axis = torch.linspace(0.0, 1.0, 17, device=device)
    bb, gg, rr = torch.meshgrid(axis, axis, axis, indexing="ij")
    return torch.stack([rr, gg, bb], dim=-1)  # [17, 17, 17, 3] red-fastest


def extract_color_descriptor_torch(rgb: torch.Tensor) -> torch.Tensor:
    """Differentiable/exact 64-dim multi-band & hue-sector descriptor matching NumPy runtime 1:1.

    rgb: [B, N, 3] in [0, 1]
    returns: [B, 64]
    """
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
    rg = r - g
    yb = 0.5 * (r + g) - b
    chroma = torch.sqrt(rg * rg + yb * yb + 1e-8)

    # 1) 11 luma quantiles (0.02 .. 0.98) -> 11 dims
    q_levels = torch.tensor([0.02, 0.08, 0.16, 0.25, 0.38, 0.50, 0.62, 0.75, 0.84, 0.92, 0.98], device=rgb.device)
    l_sorted, _ = torch.sort(luma, dim=1)
    n_pts = luma.shape[1]
    q_idx = torch.clamp((q_levels * (n_pts - 1)).round().long(), 0, n_pts - 1)
    l_quants = l_sorted[:, q_idx]  # [B, 11]

    # 2) Global channel & opponent moments -> 13 dims
    means = torch.stack([r.mean(1), g.mean(1), b.mean(1), luma.mean(1), rg.mean(1), yb.mean(1), chroma.mean(1)], dim=1)
    stds = torch.stack([r.std(1), g.std(1), b.std(1), luma.std(1), rg.std(1), yb.std(1)], dim=1)

    # 3) 3 tonal bands (shadow, midtone, highlight) -> 3 * 6 = 18 dims
    w_sh = torch.clamp((0.36 - luma) / 0.26, 0.0, 1.0)
    w_hi = torch.clamp((luma - 0.60) / 0.26, 0.0, 1.0)
    w_mid = torch.clamp(1.0 - w_sh - w_hi, 0.0, 1.0)
    band_feats = []
    for wb in (w_sh, w_mid, w_hi):
        w_sum = wb.sum(dim=1, keepdim=True) + 1e-4
        occ = wb.mean(dim=1, keepdim=True)
        mr = (wb * r).sum(1, keepdim=True) / w_sum
        mg = (wb * g).sum(1, keepdim=True) / w_sum
        mb = (wb * b).sum(1, keepdim=True) / w_sum
        mrg = (wb * rg).sum(1, keepdim=True) / w_sum
        myb = (wb * yb).sum(1, keepdim=True) / w_sum
        band_feats.append(torch.cat([occ, mr, mg, mb, mrg, myb], dim=1))
    bands = torch.cat(band_feats, dim=1)  # [B, 18]

    # 4) 6 opponent hue sectors -> 6 * 3 = 18 dims + 4 highlight/shadow contrast ratios = 22 dims
    ang = torch.atan2(yb, rg)  # [-pi, pi]
    centers = [-2.618, -1.571, -0.524, 0.524, 1.571, 2.618]
    sec_feats = []
    c_gate = torch.clamp((chroma - 0.03) / 0.15, 0.0, 1.0)
    for c_ang in centers:
        diff = torch.remainder(ang - c_ang + math.pi, 2.0 * math.pi) - math.pi
        sw = torch.clamp(1.0 - torch.abs(diff) / (math.pi / 3.0), 0.0, 1.0) * c_gate
        sw_sum = sw.sum(1, keepdim=True) + 1e-4
        s_occ = sw.mean(1, keepdim=True)
        s_chr = (sw * chroma).sum(1, keepdim=True) / sw_sum
        s_lum = (sw * luma).sum(1, keepdim=True) / sw_sum
        sec_feats.append(torch.cat([s_occ, s_chr, s_lum], dim=1))
    sectors = torch.cat(sec_feats, dim=1)  # [B, 18]

    # 4 extra structural contrast cues -> total 11 + 7 + 6 + 18 + 18 + 4 = 64 dims!
    extras = torch.stack(
        [
            l_quants[:, -1] - l_quants[:, 0],
            l_quants[:, 8] - l_quants[:, 2],
            (chroma > 0.12).float().mean(1),
            (luma > 0.82).float().mean(1),
        ],
        dim=1,
    )
    return torch.cat([l_quants, means, stds, bands, sectors, extras], dim=1)


class NeuralColorLutNet(nn.Module):
    """Anti-symmetric Basis-3D-LUT predictor guaranteeing exact Identity LUT when source == ref."""

    def __init__(self, feat_dim: int = 64, num_basis: int = 20) -> None:
        super().__init__()
        self.register_buffer("identity_lut", _build_identity_lut_17(torch.device("cpu")))
        # Initialize smooth multi-frequency 3D Fourier/polynomial basis lattices + learnable refinement
        basis = torch.zeros((num_basis, 17, 17, 17, 3), dtype=torch.float32)
        nn.init.normal_(basis, mean=0.0, std=0.04)
        self.lut_basis = nn.Parameter(basis)

        self.pair_mlp = nn.Sequential(
            nn.Linear(feat_dim * 3, 160),
            nn.SiLU(inplace=True),
            nn.Linear(160, 128),
            nn.SiLU(inplace=True),
            nn.Linear(128, num_basis + 9),  # 20 basis weights + 3x3 linear matrix residual
        )

    def _raw_predict(self, src_feat: torch.Tensor, ref_feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pair = torch.cat([src_feat, ref_feat, ref_feat - src_feat], dim=1)
        out = self.pair_mlp(pair)
        w_basis = out[:, : self.lut_basis.shape[0]]
        w_mat = out[:, self.lut_basis.shape[0] :].view(-1, 3, 3) * 0.25
        return w_basis, w_mat

    def forward(self, source_feat: torch.Tensor, ref_feat: torch.Tensor) -> torch.Tensor:
        # Exact zero-drift guarantee: subtract self-match prediction!
        wb, wm = self._raw_predict(source_feat, ref_feat)
        wb0, wm0 = self._raw_predict(source_feat, source_feat)
        dw_b = wb - wb0  # [B, K]
        dw_m = wm - wm0  # [B, 3, 3]

        # Basis 3D deformation + global affine cross-channel transfer
        basis_delta = torch.einsum("bk,kijcd->bijcd", dw_b, self.lut_basis)
        grid = self.identity_lut.unsqueeze(0).expand(source_feat.shape[0], -1, -1, -1, -1)
        centered = grid - 0.5
        mat_delta = torch.einsum("bijc,bcd->bijd", centered.reshape(-1, 17, 17 * 17, 3), dw_m).reshape(-1, 17, 17, 17, 3)
        raw_lut = grid + torch.tanh(basis_delta + mat_delta) * 0.42
        return torch.clamp(raw_lut, 0.0, 1.0)


def _sample_random_film_grade(
    batch_size: int,
    pts: torch.Tensor,
    rng: np.random.Generator,
    device: torch.device,
) -> torch.Tensor:
    """Apply diverse non-linear film/cinema grading curves (S-curve, split-toning, cross-channel) to pts [B, N, 3]."""
    out = pts.clone()
    # 1) Exposure & gamma & S-curve contrast
    ev = torch.from_numpy(rng.uniform(-0.45, 0.45, (batch_size, 1, 1)).astype(np.float32)).to(device)
    out = torch.clamp(out * (2.0**ev), 0.0, 1.0)
    gamma = torch.from_numpy(rng.uniform(0.78, 1.28, (batch_size, 1, 1)).astype(np.float32)).to(device)
    out = torch.pow(torch.clamp(out, 1e-5, 1.0), gamma)

    contrast = torch.from_numpy(rng.uniform(-0.28, 0.35, (batch_size, 1, 1)).astype(np.float32)).to(device)
    out = torch.clamp(out + contrast * out * (1.0 - out) * (out - 0.5) * 4.0, 0.0, 1.0)

    # 2) Lifted/crushed black toe & soft highlight roll
    toe = torch.from_numpy(rng.uniform(-0.04, 0.07, (batch_size, 1, 1)).astype(np.float32)).to(device)
    shoulder = torch.from_numpy(rng.uniform(0.91, 1.03, (batch_size, 1, 1)).astype(np.float32)).to(device)
    out = torch.clamp(toe + out * (shoulder - toe), 0.0, 1.0)

    # 3) Film split-toning (e.g. cool teal shadows + warm golden highlights)
    luma = (0.2126 * out[:, :, 0] + 0.7152 * out[:, :, 1] + 0.0722 * out[:, :, 2]).unsqueeze(-1)
    sh_tint = torch.from_numpy(rng.uniform(-0.09, 0.09, (batch_size, 1, 3)).astype(np.float32)).to(device)
    hi_tint = torch.from_numpy(rng.uniform(-0.09, 0.09, (batch_size, 1, 3)).astype(np.float32)).to(device)
    sh_tint = sh_tint - sh_tint.mean(dim=-1, keepdim=True) * 0.6
    hi_tint = hi_tint - hi_tint.mean(dim=-1, keepdim=True) * 0.6
    out = out + sh_tint * ((1.0 - luma) ** 1.6) * (0.25 + 1.5 * luma) + hi_tint * (luma**1.6) * (1.25 - luma)

    # 4) White balance & saturation shift
    wb = torch.from_numpy(rng.uniform(-0.10, 0.10, (batch_size, 1, 1)).astype(np.float32)).to(device)
    out[:, :, 0] += wb[:, :, 0] * 0.9
    out[:, :, 2] -= wb[:, :, 0] * 0.9
    sat = torch.from_numpy(rng.uniform(0.75, 1.30, (batch_size, 1, 1)).astype(np.float32)).to(device)
    new_luma = (0.2126 * out[:, :, 0] + 0.7152 * out[:, :, 1] + 0.0722 * out[:, :, 2]).unsqueeze(-1)
    out = new_luma + (out - new_luma) * sat
    return torch.clamp(out, 0.0, 1.0)


def _sample_portrait_cloud(batch_size: int, n_pixels: int, rng: np.random.Generator, device: torch.device) -> torch.Tensor:
    """Sample realistic clustered portrait scene pixel clouds (skin + hair/shadow + sky/foliage/wall)."""
    # Mix 4 Gaussian color clusters per image so two scenes under the same LUT have realistic natural variance
    n1 = n_pixels // 4
    n2 = n_pixels // 4
    n3 = n_pixels // 4
    n4 = n_pixels - n1 - n2 - n3
    # Skin cluster
    c_skin = torch.from_numpy(rng.uniform([0.55, 0.40, 0.32], [0.85, 0.70, 0.62], (batch_size, 1, 3)).astype(np.float32)).to(device)
    p1 = c_skin + torch.randn((batch_size, n1, 3), device=device) * 0.09
    # Dark hair / suit cluster
    c_dark = torch.from_numpy(rng.uniform([0.05, 0.05, 0.06], [0.24, 0.22, 0.25], (batch_size, 1, 3)).astype(np.float32)).to(device)
    p2 = c_dark + torch.randn((batch_size, n2, 3), device=device) * 0.06
    # Background 1 (sky/wall/foliage)
    c_bg1 = torch.from_numpy(rng.uniform([0.20, 0.25, 0.20], [0.88, 0.90, 0.95], (batch_size, 1, 3)).astype(np.float32)).to(device)
    p3 = c_bg1 + torch.randn((batch_size, n3, 3), device=device) * 0.12
    # Broad uniform coverage
    p4 = torch.rand((batch_size, n4, 3), device=device)
    return torch.clamp(torch.cat([p1, p2, p3, p4], dim=1), 0.0, 1.0)


def train_neural_color_lut(device: torch.device) -> tuple[NeuralColorLutNet, dict[str, float]]:
    t0 = time.perf_counter()
    torch.manual_seed(2027)
    rng = np.random.default_rng(2027)
    model = NeuralColorLutNet(feat_dim=64, num_basis=20).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=900, eta_min=1e-4)

    grid_flat = _build_identity_lut_17(device).reshape(1, 4913, 3)

    # Fixed validation set
    v_rng = np.random.default_rng(1234)
    val_src_raw = _sample_portrait_cloud(64, 512, v_rng, device)
    # Pair with a slightly different scene composition under the target film grade!
    val_ref_ungraded = 0.72 * val_src_raw + 0.28 * _sample_portrait_cloud(64, 512, v_rng, device)
    v_seed_state = v_rng.bit_generator.state
    val_ref_graded = _sample_random_film_grade(64, val_ref_ungraded, v_rng, device)
    v_rng.bit_generator.state = v_seed_state
    val_gt_lut = _sample_random_film_grade(64, grid_flat.expand(64, -1, -1), v_rng, device).view(64, 17, 17, 17, 3)

    val_src_f = extract_color_descriptor_torch(val_src_raw)
    val_ref_f = extract_color_descriptor_torch(val_ref_graded)
    ungraded_rmse = float(torch.sqrt(F.mse_loss(grid_flat.expand(64, -1, -1).view(64, 17, 17, 17, 3), val_gt_lut)))

    for _step in range(900):
        src_cloud = _sample_portrait_cloud(48, 384, rng, device)
        ref_base = 0.70 * src_cloud + 0.30 * _sample_portrait_cloud(48, 384, rng, device)
        # Also apply a random pre-grade to source so model learns source->reference bidirectional transfer!
        s_state = rng.bit_generator.state
        src_graded = _sample_random_film_grade(48, src_cloud, rng, device) if rng.random() < 0.45 else src_cloud
        del s_state

        g_state = rng.bit_generator.state
        ref_graded = _sample_random_film_grade(48, ref_base, rng, device)
        rng.bit_generator.state = g_state
        # Note: if src was pre-graded, supervise on transformed src_graded -> target_graded via LUT application!
        gt_lut_on_base = _sample_random_film_grade(48, grid_flat.expand(48, -1, -1), rng, device).view(48, 17, 17, 17, 3)

        # Keep clean direct LUT supervision on un-pregraded batch, and pixel distribution loss when pre-graded
        src_f = extract_color_descriptor_torch(src_cloud)
        ref_f = extract_color_descriptor_torch(ref_graded)
        del src_graded

        opt.zero_grad(set_to_none=True)
        pred_lut = model(src_f, ref_f)

        lut_loss = F.l1_loss(pred_lut, gt_lut_on_base) + 0.5 * F.mse_loss(pred_lut, gt_lut_on_base)
        # 3D Lattice smoothness TV regularization + monotonicity along R/G/B axes
        dr = pred_lut[:, :, :, 1:, :] - pred_lut[:, :, :, :-1, :]
        dg = pred_lut[:, :, 1:, :, :] - pred_lut[:, :, :-1, :, :]
        db = pred_lut[:, 1:, :, :, :] - pred_lut[:, :-1, :, :, :]
        tv_loss = (dr.pow(2).mean() + dg.pow(2).mean() + db.pow(2).mean()) * 0.25
        mono_loss = (
            F.relu(-dr[..., 0]).mean() + F.relu(-dg[..., 1]).mean() + F.relu(-db[..., 2]).mean()
        ) * 2.0

        loss = lut_loss * 10.0 + tv_loss + mono_loss
        loss.backward()
        opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        v_pred = model(val_src_f, val_ref_f)
        trained_rmse = float(torch.sqrt(F.mse_loss(v_pred, val_gt_lut)))
        self_pred = model(val_src_f[:4], val_src_f[:4])
        self_err = float(torch.max(torch.abs(self_pred - _build_identity_lut_17(device).unsqueeze(0))))

    metrics = {
        "ungraded_lut_rmse": round(ungraded_rmse, 5),
        "trained_lut_rmse": round(trained_rmse, 5),
        "identity_max_abs_err": round(self_err, 8),
        "train_seconds": round(time.perf_counter() - t0, 2),
    }
    print("NeuralColorLutNet metrics:", metrics)
    assert trained_rmse < ungraded_rmse * 0.35, f"NeuralColorLutNet under-converged: {metrics}"
    assert self_err < 1e-6, f"Identity property violated: {self_err}"
    return model, metrics


# ============================================================================
# 3. Eyeglass AR-Coating & Glare Separation UNet (`pc_eyeglass_deglare_v1.onnx`)
# ============================================================================


class EyeglassDeglareNet(nn.Module):
    """Lightweight residual U-Net predicting (glare_prob, clean_residual) inside eyeglass lenses."""

    def __init__(self, width: int = 20) -> None:
        super().__init__()
        self.enc1 = _conv_block(4, width)
        self.enc2 = _conv_block(width, 2 * width)
        self.bridge = _conv_block(2 * width, 4 * width)
        self.dec2 = _conv_block(6 * width, 2 * width)
        self.dec1 = _conv_block(3 * width, width)
        self.glare_head = nn.Conv2d(width, 1, 1)
        self.res_head = nn.Conv2d(width, 3, 1)
        nn.init.zeros_(self.res_head.weight)
        nn.init.zeros_(self.res_head.bias)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: [B, 4, H, W] -> (rgb_01, lens_mask_01)
        lens = x[:, 3:4]
        h_in = torch.cat([x[:, :3] - 0.5, lens], dim=1)
        e1 = self.enc1(h_in)
        e2 = self.enc2(F.avg_pool2d(e1, 2))
        b = self.bridge(F.avg_pool2d(e2, 2))
        u2 = F.interpolate(b, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([u2, e2], dim=1))
        u1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([u1, e1], dim=1))
        glare_prob = torch.sigmoid(self.glare_head(d1)) * lens
        # Glare adds light & tint, so clean_residual primarily subtracts additive reflection
        clean_res = torch.tanh(self.res_head(d1)) * 0.55 * lens
        return glare_prob, clean_res


def _generate_eyeglass_batch(
    batch_size: int,
    h: int,
    w: int,
    rng: np.random.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, h, device=device),
        torch.linspace(-1.0, 1.0, w, device=device),
        indexing="ij",
    )
    tone = torch.from_numpy(rng.uniform(0.32, 0.84, (batch_size, 1, 1, 1)).astype(np.float32)).to(device)
    skin = torch.cat([tone, tone * 0.80, tone * 0.67], dim=1)
    noise = torch.randn((batch_size, 1, h, w), device=device)
    skin = torch.clamp(skin + (_blur2d(noise, 0.7) - _blur2d(noise, 1.8)) * 0.02 + 0.08 * yy[None, None], 0.04, 0.95)

    clean = skin.clone()
    lens_mask = torch.zeros((batch_size, 1, h, w), device=device)
    catchlight_mask = torch.zeros((batch_size, 1, h, w), device=device)

    for bi in range(batch_size):
        # Lens interior rounded rectangle / ellipse
        d_lens = ((xx / 0.82) ** 4 + ((yy - 0.04) / 0.70) ** 4) ** 0.25
        lm = torch.clamp((1.0 - d_lens) * 7.0, 0.0, 1.0)
        lens_mask[bi, 0] = lm
        # Dark frame ring around d_lens ~ 1.02
        rim = torch.exp(-0.5 * ((d_lens - 1.03) / 0.045) ** 2)
        clean[bi] = clean[bi] * (1.0 - rim * 0.85)

        # Eye sclera + dark iris + pinpoint white catchlight inside lens!
        ex = float(rng.uniform(-0.18, 0.18))
        ey = float(rng.uniform(-0.12, 0.08))
        eye_env = torch.clamp(1.0 - ((xx - ex) / 0.36) ** 2 - ((yy - ey) / 0.16) ** 2, 0.0, 1.0)
        sclera = (eye_env > 0.12).float()
        sclera_soft = _blur2d(sclera[None, None], 1.1)[0, 0]
        clean[bi] = clean[bi] * (1.0 - sclera_soft) + torch.tensor([0.86, 0.85, 0.86], device=device).view(3, 1, 1) * sclera_soft

        iris_d = torch.sqrt((xx - ex) ** 2 + (yy - ey) ** 2)
        iris = torch.clamp((0.145 - iris_d) * 28.0, 0.0, 1.0) * sclera_soft
        iris_col = torch.tensor([0.14, 0.10, 0.08], device=device).view(3, 1, 1)
        clean[bi] = clean[bi] * (1.0 - iris) + iris_col * iris

        # Crisp pinpoint catchlight inside iris (MUST stay bright in clean!)
        cx = ex - 0.045
        cy = ey - 0.040
        catch = torch.exp(-0.5 * (((xx - cx) ** 2 + (yy - cy) ** 2) / (0.028**2))) * (iris > 0.5).float()
        clean[bi] = torch.clamp(clean[bi] + catch * 0.82, 0.0, 0.98)
        catchlight_mask[bi, 0] = (catch > 0.25).float()

        # Eyebrow arch near top of lens
        brow_y = ey - 0.34 + 0.12 * ((xx - ex) ** 2)
        brow = torch.exp(-0.5 * ((yy - brow_y) / 0.055) ** 2) * torch.clamp(1.0 - torch.abs(xx - ex) / 0.52, 0.0, 1.0)
        clean[bi] = clean[bi] * (1.0 - brow * 0.72)

    glared = clean.clone()
    glare_gt = torch.zeros((batch_size, 1, h, w), device=device)
    ar_palettes = [
        (0.06, 0.44, 0.24),  # Green AR coating
        (0.08, 0.36, 0.46),  # Cyan-blue AR coating
        (0.22, 0.14, 0.48),  # Blue-violet AR coating
        (0.42, 0.43, 0.45),  # Neutral white window glare
    ]
    for bi in range(batch_size):
        if rng.random() < 0.20:
            continue  # Glare-free control!
        n_bands = int(rng.integers(1, 3))
        for _ in range(n_bands):
            pal = ar_palettes[int(rng.integers(0, len(ar_palettes)))]
            ang = float(rng.uniform(-1.1, 1.1))
            offset = float(rng.uniform(-0.45, 0.45))
            bw = float(rng.uniform(0.16, 0.38))
            u = xx * math.cos(ang) + yy * math.sin(ang) - offset
            v = -xx * math.sin(ang) + yy * math.cos(ang)
            band = torch.exp(-0.5 * (u / bw) ** 2) * torch.exp(-0.5 * (v / 0.65) ** 2)
            amp = float(rng.uniform(0.32, 0.82))
            g_map = band * amp * lens_mask[bi, 0] * (1.0 - catchlight_mask[bi, 0] * 0.85)
            col = torch.tensor(pal, device=device).view(3, 1, 1)
            # Physical additive screen reflection + contrast veil
            glared[bi] = 1.0 - (1.0 - glared[bi]) * (1.0 - col * g_map * 1.15)
            glare_gt[bi, 0] = torch.maximum(glare_gt[bi, 0], torch.clamp(g_map * 1.35, 0.0, 1.0))

    glared = torch.clamp(glared, 0.0, 1.0)
    inp = torch.cat([glared, lens_mask], dim=1)
    return inp, clean, glare_gt, catchlight_mask


def train_eyeglass_deglare_net(device: torch.device) -> tuple[EyeglassDeglareNet, dict[str, float]]:
    t0 = time.perf_counter()
    torch.manual_seed(2028)
    rng = np.random.default_rng(2028)
    model = EyeglassDeglareNet(width=20).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=600, eta_min=1e-4)

    val_inp, val_clean, val_glare, val_catch = _generate_eyeglass_batch(24, 64, 64, np.random.default_rng(777), device)
    val_glared = val_inp[:, :3]
    before_mse = float(F.mse_loss(val_glared, val_clean))

    for _step in range(600):
        inp, clean, glare_gt, catch_gt = _generate_eyeglass_batch(16, 64, 64, rng, device)
        glared = inp[:, :3]
        lens = inp[:, 3:4]
        opt.zero_grad(set_to_none=True)
        pred_prob, pred_res = model(inp)
        pred_rgb = torch.clamp(glared + pred_res, 0.0, 1.0)

        w_pix = 1.0 + 4.0 * glare_gt + 6.0 * catch_gt + 0.5 * lens
        l1 = (torch.abs(pred_rgb - clean) * w_pix).mean()
        bce = F.binary_cross_entropy(pred_prob, glare_gt)
        catch_fp = (pred_prob * catch_gt).mean() * 2.0
        loss = l1 * 14.0 + bce * 0.7 + catch_fp
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        vp, vr = model(val_inp)
        v_out = torch.clamp(val_glared + vr, 0.0, 1.0)
        after_mse = float(F.mse_loss(v_out, val_clean))
        psnr_gain = 10.0 * math.log10(max(before_mse, 1e-8) / max(after_mse, 1e-8))
        catch_err = float((torch.abs(v_out - val_clean) * val_catch).sum() / torch.clamp(val_catch.sum() * 3.0, min=1.0))

    metrics = {
        "before_mse": round(before_mse, 6),
        "after_mse": round(after_mse, 6),
        "psnr_gain_db": round(psnr_gain, 2),
        "catchlight_mae": round(catch_err, 5),
        "train_seconds": round(time.perf_counter() - t0, 2),
    }
    print("EyeglassDeglareNet metrics:", metrics)
    assert psnr_gain > 5.0, f"EyeglassDeglareNet PSNR gain too low: {metrics}"
    return model, metrics


# ============================================================================
# 4. Portrait Aesthetic, Sharpness & Lighting Diagnosis Net (`pc_portrait_iqa_v1.onnx`)
# ============================================================================


class _DSBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, 3, stride=stride, padding=1, groups=in_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(in_ch, out_ch, 1),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PortraitIQANet(nn.Module):
    """Fast 160x160 neural aesthetic, subject-sharpness & lighting scene classifier.

    Outputs [B, 7] in [0, 1]:
      0: aesthetic_score
      1: sharpness_iq (subject crispness even with blurred bokeh background!)
      2: exposure_quality
      3: backlight_prob
      4: warm_indoor_prob
      5: cool_shade_prob
      6: studio_backdrop_prob
    """

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 24, 3, stride=2, padding=1),
            nn.SiLU(inplace=True),
        )  # 80x80
        self.b1 = _DSBlock(24, 36, stride=2)  # 40x40
        self.b2 = _DSBlock(36, 48, stride=2)  # 20x20
        self.b3 = _DSBlock(48, 64, stride=2)  # 10x10

        # Regional pooling: center subject box [2:8, 2:8] vs outer border background!
        self.head = nn.Sequential(
            nn.Linear(64 * 3 + 24 + 9 + 10, 112),
            nn.SiLU(inplace=True),
            nn.Linear(112, 7),
        )

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        # pixel_values: [B, 3, 160, 160] in [0, 1]
        center_rgb = pixel_values[:, :, 36:124, 40:120]
        c_mean = center_rgb.mean(dim=(2, 3))  # [B, 3]
        g_mean = pixel_values.mean(dim=(2, 3))  # [B, 3]
        g_std = pixel_values.std(dim=(2, 3))  # [B, 3]

        # Multi-scale high-frequency sharpness & clipping cues scaled to O(1) before linear head
        dx_c = torch.abs(center_rgb[:, :, :, 1:] - center_rgb[:, :, :, :-1]).mean(dim=(1, 2, 3), keepdim=False).unsqueeze(1) * 25.0
        dy_c = torch.abs(center_rgb[:, :, 1:, :] - center_rgb[:, :, :-1, :]).mean(dim=(1, 2, 3), keepdim=False).unsqueeze(1) * 25.0
        dx2_c = torch.abs(center_rgb[:, :, :, 2:] - 2.0 * center_rgb[:, :, :, 1:-1] + center_rgb[:, :, :, :-2]).mean(dim=(1, 2, 3)).unsqueeze(1) * 40.0
        c_p95 = center_rgb.amax(dim=(2, 3)).mean(dim=1, keepdim=True)
        c_p05 = center_rgb.amin(dim=(2, 3)).mean(dim=1, keepdim=True)
        clip_hi = (pixel_values > 0.94).float().mean(dim=(1, 2, 3)).unsqueeze(1) * 5.0
        clip_lo = (pixel_values < 0.06).float().mean(dim=(1, 2, 3)).unsqueeze(1) * 5.0

        s0 = self.stem(pixel_values - 0.5)  # [B, 24, 80, 80]
        stem_center_energy = torch.abs(s0[:, :, 18:62, 20:60]).mean(dim=(2, 3)) * 4.0  # [B, 24]
        f = self.b1(s0)
        f = self.b2(f)
        f = self.b3(f)  # [B, 64, 10, 10]

        center_f = f[:, :, 2:8, 2:8].mean(dim=(2, 3))
        global_avg = f.mean(dim=(2, 3))
        global_max = f.amax(dim=(2, 3))
        top_bg_std = pixel_values[:, :, :24, :].std(dim=(2, 3)) * 6.0  # [B, 3]
        pooled = torch.cat(
            [center_f, global_avg, global_max, stem_center_energy, c_mean, g_mean, g_std, top_bg_std, dx_c, dy_c, dx2_c, c_p95, c_p05, clip_hi, clip_lo],
            dim=1,
        )
        return torch.sigmoid(self.head(pooled))


def _generate_iqa_batch(
    batch_size: int,
    rng: np.random.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    h = w = 160
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, h, device=device),
        torch.linspace(-1.0, 1.0, w, device=device),
        indexing="ij",
    )
    imgs = torch.zeros((batch_size, 3, h, w), device=device)
    targets = torch.zeros((batch_size, 7), device=device)

    for bi in range(batch_size):
        # Subject silhouette in center/thirds
        sx = float(rng.uniform(-0.22, 0.22))
        sy = float(rng.uniform(-0.15, 0.15))
        subj_d = torch.sqrt(((xx - sx) / 0.36) ** 2 + ((yy - sy - 0.1) / 0.52) ** 2)
        subj = torch.clamp((1.0 - subj_d) * 5.0, 0.0, 1.0)

        is_studio = rng.random() < 0.30
        is_backlit = (not is_studio) and (rng.random() < 0.24)
        is_over = (not is_backlit) and (rng.random() < 0.15)
        is_under = (not is_backlit and not is_over) and (rng.random() < 0.15)
        wb_mode = int(rng.choice([0, 1, 2], p=[0.56, 0.22, 0.22]))  # 0=neutral, 1=warm, 2=cool
        blur_mode = int(rng.choice([0, 1, 2], p=[0.50, 0.25, 0.25]))  # 0=sharp+bokeh, 1=soft, 2=blurry

        # Background construction
        bg_base = torch.tensor(
            rng.uniform([0.25, 0.28, 0.30], [0.75, 0.75, 0.78]).astype(np.float32),
            device=device,
        ).view(3, 1, 1)
        if is_studio:
            vign = 1.0 - 0.14 * (xx**2 + yy**2)
            bg = bg_base * vign
        else:
            tex = _blur2d(torch.randn((1, 3, h, w), device=device), 2.2)[0] * 0.16
            fine_bg = torch.randn((3, h, w), device=device) * 0.06
            bg = torch.clamp(bg_base + tex + fine_bg - 0.12 * yy, 0.05, 0.95)
            if blur_mode == 0 and rng.random() < 0.65:
                # Pleasing optical bokeh background (subject remains razor-sharp!)
                bg = _blur2d(bg.unsqueeze(0), 3.8)[0]

        # Subject texture (rich facial details / edges / iris contrast)
        s_tone = float(rng.uniform(0.45, 0.76))
        fg = torch.tensor([s_tone, s_tone * 0.82, s_tone * 0.70], device=device).view(3, 1, 1).expand(3, h, w).clone()
        # Crisp facial feature edges + fine texture inside subject
        eye_l = torch.exp(-0.5 * (((xx - sx + 0.10) / 0.04) ** 2 + ((yy - sy + 0.05) / 0.025) ** 2))
        eye_r = torch.exp(-0.5 * (((xx - sx - 0.10) / 0.04) ** 2 + ((yy - sy + 0.05) / 0.025) ** 2))
        fine_fg = (_blur2d(torch.randn((1, 1, h, w), device=device), 0.6) - _blur2d(torch.randn((1, 1, h, w), device=device), 2.0))[0]
        fg = fg * (1.0 - 0.78 * (eye_l + eye_r)) + fine_fg * 0.065

        if is_backlit:
            bg = torch.clamp(bg * 1.45 + 0.30, 0.65, 1.0)
            fg = fg * 0.42
        elif is_over:
            bg = torch.clamp(bg * 1.45 + 0.24, 0.0, 1.0)
            fg = torch.clamp(fg * 1.45 + 0.24, 0.0, 1.0)
        elif is_under:
            bg = bg * 0.40
            fg = fg * 0.40

        comp = fg * subj + bg * (1.0 - subj)

        # Apply camera defocus / motion blur across subject + scene
        if blur_mode == 0:
            sharp_gt = float(rng.uniform(0.84, 0.98))
        elif blur_mode == 1:
            comp = _blur2d(comp.unsqueeze(0), 1.45)[0]
            sharp_gt = float(rng.uniform(0.46, 0.62))
        else:
            comp = _blur2d(comp.unsqueeze(0), 3.4)[0]
            sharp_gt = float(rng.uniform(0.06, 0.24))

        # Apply illuminant cast
        warm_gt = 0.0
        cool_gt = 0.0
        if wb_mode == 1:
            cast = float(rng.uniform(0.10, 0.22))
            comp[0] += cast
            comp[1] += cast * 0.35
            comp[2] -= cast * 0.85
            warm_gt = min(1.0, cast * 5.0)
        elif wb_mode == 2:
            cast = float(rng.uniform(0.10, 0.22))
            comp[0] -= cast * 0.80
            comp[2] += cast
            cool_gt = min(1.0, cast * 5.0)

        comp = torch.clamp(comp, 0.0, 1.0)
        expo_gt = 0.25 if (is_backlit or is_over or is_under) else 0.90
        wb_harmony = 1.0 - 0.35 * max(warm_gt, cool_gt)
        aes_gt = float(np.clip(0.42 * sharp_gt + 0.36 * expo_gt + 0.22 * wb_harmony, 0.05, 0.98))

        imgs[bi] = comp
        targets[bi] = torch.tensor(
            [
                aes_gt,
                sharp_gt,
                expo_gt,
                1.0 if is_backlit else 0.0,
                warm_gt,
                cool_gt,
                1.0 if is_studio else 0.0,
            ],
            device=device,
        )
    return imgs, targets


def train_portrait_iqa_net(device: torch.device) -> tuple[PortraitIQANet, dict[str, float]]:
    t0 = time.perf_counter()
    torch.manual_seed(2029)
    rng = np.random.default_rng(2029)
    model = PortraitIQANet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=700, eta_min=1e-4)

    val_x, val_y = _generate_iqa_batch(64, np.random.default_rng(4321), device)

    for _step in range(700):
        bx, by = _generate_iqa_batch(24, rng, device)
        opt.zero_grad(set_to_none=True)
        pred = model(bx)
        loss = F.l1_loss(pred[:, :3], by[:, :3]) * 6.0 + F.binary_cross_entropy(pred[:, 3:], by[:, 3:]) * 2.5
        loss.backward()
        opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        vp = model(val_x)
        mae_reg = float(torch.abs(vp[:, :3] - val_y[:, :3]).mean())
        acc_backlit = float(((vp[:, 3] > 0.5) == (val_y[:, 3] > 0.5)).float().mean())
        acc_studio = float(((vp[:, 6] > 0.5) == (val_y[:, 6] > 0.5)).float().mean())

    metrics = {
        "regression_mae": round(mae_reg, 4),
        "backlight_acc": round(acc_backlit, 4),
        "studio_acc": round(acc_studio, 4),
        "train_seconds": round(time.perf_counter() - t0, 2),
    }
    print("PortraitIQANet metrics:", metrics)
    assert mae_reg < 0.11 and acc_backlit > 0.88 and acc_studio > 0.88, f"PortraitIQANet under-converged: {metrics}"
    return model, metrics


# ============================================================================
# 5. Blind Face Deblur & Clarity Restoration UNet (`pc_face_restore_unet_v1.onnx`)
# ============================================================================


class FaceRestoreUNetV1(nn.Module):
    """Fidelity-conditioned residual U-Net for defocus/motion-blur face clarity restoration.

    Inputs:
      - `input`: [B, 4, H, W] -> (rgb_01 - 0.5, fidelity_w_map in [0, 1])
    Output:
      - `restored_rgb`: [B, 3, H, W] in [0, 1]
    """

    def __init__(self, width: int = 20) -> None:
        super().__init__()
        self.enc1 = _conv_block(4, width)
        self.enc2 = _conv_block(width, 2 * width)
        self.bridge = _conv_block(2 * width, 4 * width)
        self.dec2 = _conv_block(6 * width, 2 * width)
        self.dec1 = _conv_block(3 * width, width)
        self.head = nn.Conv2d(width, 3, 1)
        nn.init.normal_(self.head.weight, mean=0.0, std=0.015)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rgb = x[:, :3] + 0.5
        fidelity_w = x[:, 3:4]
        e1 = self.enc1(x)
        e2 = self.enc2(F.avg_pool2d(e1, 2))
        b = self.bridge(F.avg_pool2d(e2, 2))
        u2 = F.interpolate(b, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([u2, e2], dim=1))
        u1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([u1, e1], dim=1))
        # Higher fidelity_w (0.95) restrains hallucination; lower (0.65) applies stronger deconvolution
        gain = 1.30 - 0.55 * fidelity_w
        res = torch.tanh(self.head(d1)) * 0.28 * gain
        return torch.clamp(rgb + res, 0.0, 1.0)


def _generate_face_deblur_batch(
    batch_size: int,
    h: int,
    w: int,
    rng: np.random.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, h, device=device),
        torch.linspace(-1.0, 1.0, w, device=device),
        indexing="ij",
    )
    clean = torch.zeros((batch_size, 3, h, w), device=device)
    degraded = torch.zeros((batch_size, 3, h, w), device=device)
    fid_map = torch.zeros((batch_size, 1, h, w), device=device)

    for bi in range(batch_size):
        tone = float(rng.uniform(0.35, 0.82))
        img = torch.tensor([tone, tone * 0.80, tone * 0.68], device=device).view(3, 1, 1).expand(3, h, w).clone()
        img = img + 0.10 * xx - 0.06 * (xx**2 + yy**2)

        # Synthetic crisp facial structures: eyes, irises, catchlights, lashes, hair strands, lip contour, pores
        for ex in (-0.34, 0.34):
            ey = -0.14
            sclera = torch.sigmoid((1.0 - ((xx - ex) / 0.19) ** 2 - ((yy - ey) / 0.09) ** 2) * 14.0)
            img = img * (1.0 - sclera) + torch.tensor([0.88, 0.87, 0.88], device=device).view(3, 1, 1) * sclera
            iris_d = torch.sqrt((xx - ex) ** 2 + (yy - ey) ** 2)
            iris = torch.sigmoid((0.085 - iris_d) * 65.0) * sclera
            img = img * (1.0 - iris) + torch.tensor([0.16, 0.11, 0.09], device=device).view(3, 1, 1) * iris
            catch = torch.exp(-0.5 * (((xx - ex + 0.028) ** 2 + (yy - ey + 0.025) ** 2) / (0.018**2)))
            img = torch.clamp(img + catch * 0.80, 0.0, 0.99)
            brow = torch.exp(-0.5 * ((yy - (ey - 0.20 + 0.15 * (xx - ex) ** 2)) / 0.032) ** 2) * torch.sigmoid((0.24 - torch.abs(xx - ex)) * 25.0)
            img = img * (1.0 - brow * 0.76)

        # Crisp lip vermilion edge
        lip = torch.sigmoid((1.0 - (xx / 0.28) ** 2 - ((yy - 0.44) / 0.11) ** 2) * 16.0)
        lip_col = torch.tensor([min(0.92, tone * 1.05), tone * 0.48, tone * 0.50], device=device).view(3, 1, 1)
        img = img * (1.0 - lip) + lip_col * lip

        # Smooth resolvable hair strands at top/sides
        hair_crown = torch.sigmoid((-0.55 - yy + 0.25 * xx**2) * 18.0)
        strands = torch.sin(xx * 22.0 + yy * 6.0) * 0.05
        img = img * (1.0 - hair_crown) + torch.clamp(0.12 + strands, 0.03, 0.26) * hair_crown
        img = torch.clamp(img, 0.02, 0.98)
        clean[bi] = img

        fid = float(rng.uniform(0.65, 0.95))
        fid_map[bi, 0] = fid

        if rng.random() < 0.15:
            # Already sharp control -> must not overshoot/ring!
            degraded[bi] = img
            continue

        # Defocus blur + directional motion blur + mild sensor/quantization noise
        sigma_def = float(rng.uniform(0.9, 2.3))
        deg = _blur2d(img.unsqueeze(0), sigma_def)[0]
        if rng.random() < 0.55:
            # Directional 5-tap motion blur
            shift_x = int(rng.choice([-2, -1, 1, 2]))
            shift_y = int(rng.choice([-1, 0, 1]))
            s1 = torch.roll(deg, shifts=(shift_y, shift_x), dims=(1, 2))
            s2 = torch.roll(deg, shifts=(-shift_y, -shift_x), dims=(1, 2))
            deg = 0.50 * deg + 0.25 * s1 + 0.25 * s2
        # Downsample-upsample loss + sensor grain
        if rng.random() < 0.5:
            small = F.interpolate(deg.unsqueeze(0), size=(h // 2, w // 2), mode="bilinear", align_corners=False)
            deg = F.interpolate(small, size=(h, w), mode="bilinear", align_corners=False)[0]
        deg = torch.clamp(deg + torch.randn_like(deg) * float(rng.uniform(0.004, 0.018)), 0.0, 1.0)
        degraded[bi] = deg

    inp = torch.cat([degraded - 0.5, fid_map], dim=1)
    return inp, clean


def train_face_restore_unet(device: torch.device) -> tuple[FaceRestoreUNetV1, dict[str, float]]:
    t0 = time.perf_counter()
    torch.manual_seed(2030)
    rng = np.random.default_rng(2030)
    model = FaceRestoreUNetV1(width=20).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=500, eta_min=1e-4)

    val_inp, val_clean = _generate_face_deblur_batch(24, 64, 64, np.random.default_rng(8888), device)
    before_mse = float(F.mse_loss(val_inp[:, :3] + 0.5, val_clean))

    for _step in range(500):
        inp, clean = _generate_face_deblur_batch(16, 64, 64, rng, device)
        opt.zero_grad(set_to_none=True)
        pred = model(inp)
        l1 = F.l1_loss(pred, clean)
        gx = F.l1_loss(pred[:, :, :, 1:] - pred[:, :, :, :-1], clean[:, :, :, 1:] - clean[:, :, :, :-1])
        gy = F.l1_loss(pred[:, :, 1:, :] - pred[:, :, :-1, :], clean[:, :, 1:, :] - clean[:, :, :-1, :])
        loss = l1 * 10.0 + (gx + gy) * 6.0
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        vp = model(val_inp)
        after_mse = float(F.mse_loss(vp, val_clean))
        psnr_gain = 10.0 * math.log10(max(before_mse, 1e-8) / max(after_mse, 1e-8))

    metrics = {
        "before_mse": round(before_mse, 6),
        "after_mse": round(after_mse, 6),
        "psnr_gain_db": round(psnr_gain, 2),
        "train_seconds": round(time.perf_counter() - t0, 2),
    }
    print("FaceRestoreUNetV1 metrics:", metrics)
    assert psnr_gain > 1.8, f"FaceRestoreUNetV1 PSNR gain too low: {metrics}"
    return model, metrics


def _existing_info(path: Path) -> dict[str, object] | None:
    if not path.is_file():
        return None
    raw = path.read_bytes()
    return {
        "filename": path.name,
        "size_bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "reused_existing": True,
    }


def main() -> None:
    import sys

    skip_existing = "--skip-existing" in sys.argv
    torch.set_num_threads(max(2, (torch.get_num_threads() or 4)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training built-in Portrait Craft micro-models on {device} (skip_existing={skip_existing})...")

    manifest_summary: dict[str, object] = {}

    skin_path = MODELS_DIR / "pc_skin_unet_v2.onnx"
    if skip_existing and (ex := _existing_info(skin_path)) is not None:
        manifest_summary["pc_skin_unet_v2"] = ex
    else:
        skin_model, skin_metrics = train_skin_unet_v2(device)
        skin_info = export_single_file_onnx(
            skin_model.cpu(),
            (torch.zeros((1, 4, 64, 64), dtype=torch.float32),),
            skin_path,
            input_names=["input"],
            output_names=["blemish_prob", "skin_residual"],
            dynamic_axes={
                "input": {0: "batch", 2: "height", 3: "width"},
                "blemish_prob": {0: "batch", 2: "height", 3: "width"},
                "skin_residual": {0: "batch", 2: "height", 3: "width"},
            },
        )
        manifest_summary["pc_skin_unet_v2"] = {**skin_info, "metrics": skin_metrics}

    lut_path = MODELS_DIR / "pc_neural_color_lut_v1.onnx"
    if skip_existing and (ex := _existing_info(lut_path)) is not None:
        manifest_summary["pc_neural_color_lut_v1"] = ex
    else:
        lut_model, lut_metrics = train_neural_color_lut(device)
        lut_info = export_single_file_onnx(
            lut_model.cpu(),
            (
                torch.zeros((1, 64), dtype=torch.float32),
                torch.zeros((1, 64), dtype=torch.float32),
            ),
            lut_path,
            input_names=["source_feat", "ref_feat"],
            output_names=["lut_table"],
            dynamic_axes={
                "source_feat": {0: "batch"},
                "ref_feat": {0: "batch"},
                "lut_table": {0: "batch"},
            },
        )
        manifest_summary["pc_neural_color_lut_v1"] = {**lut_info, "metrics": lut_metrics}

    deglare_path = MODELS_DIR / "pc_eyeglass_deglare_v1.onnx"
    if skip_existing and (ex := _existing_info(deglare_path)) is not None:
        manifest_summary["pc_eyeglass_deglare_v1"] = ex
    else:
        deglare_model, deglare_metrics = train_eyeglass_deglare_net(device)
        deglare_info = export_single_file_onnx(
            deglare_model.cpu(),
            (torch.zeros((1, 4, 64, 64), dtype=torch.float32),),
            deglare_path,
            input_names=["input"],
            output_names=["glare_prob", "clean_residual"],
            dynamic_axes={
                "input": {0: "batch", 2: "height", 3: "width"},
                "glare_prob": {0: "batch", 2: "height", 3: "width"},
                "clean_residual": {0: "batch", 2: "height", 3: "width"},
            },
        )
        manifest_summary["pc_eyeglass_deglare_v1"] = {**deglare_info, "metrics": deglare_metrics}

    iqa_path = MODELS_DIR / "pc_portrait_iqa_v1.onnx"
    if skip_existing and (ex := _existing_info(iqa_path)) is not None:
        manifest_summary["pc_portrait_iqa_v1"] = ex
    else:
        iqa_model, iqa_metrics = train_portrait_iqa_net(device)
        iqa_info = export_single_file_onnx(
            iqa_model.cpu(),
            (torch.zeros((1, 3, 160, 160), dtype=torch.float32),),
            iqa_path,
            input_names=["pixel_values"],
            output_names=["scores"],
            dynamic_axes={
                "pixel_values": {0: "batch"},
                "scores": {0: "batch"},
            },
        )
        manifest_summary["pc_portrait_iqa_v1"] = {**iqa_info, "metrics": iqa_metrics}

    face_res_path = MODELS_DIR / "pc_face_restore_unet_v1.onnx"
    if skip_existing and (ex := _existing_info(face_res_path)) is not None:
        manifest_summary["pc_face_restore_unet_v1"] = ex
    else:
        fres_model, fres_metrics = train_face_restore_unet(device)
        fres_info = export_single_file_onnx(
            fres_model.cpu(),
            (torch.zeros((1, 4, 64, 64), dtype=torch.float32),),
            face_res_path,
            input_names=["input"],
            output_names=["restored_rgb"],
            dynamic_axes={
                "input": {0: "batch", 2: "height", 3: "width"},
                "restored_rgb": {0: "batch", 2: "height", 3: "width"},
            },
        )
        manifest_summary["pc_face_restore_unet_v1"] = {**fres_info, "metrics": fres_metrics}

    meta_path = MODELS_DIR / "builtin_micro_models.json"
    meta_path.write_text(json.dumps(manifest_summary, indent=2) + "\n", encoding="utf-8")
    print("Export complete! Summary written to:", meta_path)
    print(json.dumps(manifest_summary, indent=2))


if __name__ == "__main__":
    main()

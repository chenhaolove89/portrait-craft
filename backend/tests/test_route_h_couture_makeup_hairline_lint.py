"""Unit & fidelity-gate tests for Route H (H1 couture makeup, H2 dark-suit lint removal, H3 hairline fluff)."""

from __future__ import annotations

import cv2
import numpy as np
from mediapipe.python.solutions.face_mesh_connections import (
    FACEMESH_LEFT_EYE,
    FACEMESH_LEFT_EYEBROW,
    FACEMESH_LEFT_IRIS,
    FACEMESH_LIPS,
    FACEMESH_RIGHT_EYE,
    FACEMESH_RIGHT_EYEBROW,
    FACEMESH_RIGHT_IRIS,
)

from portrait_craft.core.models import RetouchStrengths
from portrait_craft.retouch.clothing_lint import apply_clothing_lint_removal
from portrait_craft.retouch.demographics import FaceDemographics, adapt_strengths_for_demographics
from portrait_craft.retouch.face import FACE_OVAL
from portrait_craft.retouch.hair import refine_hair
from portrait_craft.retouch.makeup import apply_manual_makeup


def _build_synthetic_face(
    size: int = 512,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a realistic synthetic portrait crop with pores, broken brow tail, iris+pupil+catchlight, and M-hairline."""
    rng = np.random.default_rng(20261209)
    h, w = size, size
    img = np.full((h, w, 3), (218, 224, 232), dtype=np.float32)

    cx, cy = w * 0.5, h * 0.54
    fw = w * 0.48
    fh = h * 0.56

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    # Head oval skin with realistic fine pore texture (frequency ~3-5 px)
    oval_norm = ((xx - cx) / (fw * 0.52)) ** 2 + ((yy - cy) / (fh * 0.56)) ** 2
    # Extended upper forehead skull dome so M-shaped receding temple corners sit on forehead skin (not background)
    forehead_dome = ((xx - cx) / (fw * 0.54)) ** 2 + ((yy - (cy - fh * 0.14)) / (fh * 0.56)) ** 2 <= 1.0
    skin_bin = (oval_norm <= 1.0) | (forehead_dome & (yy <= cy))

    pores = rng.normal(0.0, 9.0, size=(h, w)).astype(np.float32)
    pores = cv2.GaussianBlur(pores, (0, 0), 0.72)
    # Soft 3D shading across face
    shade = 1.0 - 0.14 * np.clip(oval_norm, 0.0, 1.0)
    skin_rgb = np.stack([
        214.0 * shade + pores,
        174.0 * shade + pores * 0.85,
        152.0 * shade + pores * 0.78,
    ], axis=-1)
    img[skin_bin] = skin_rgb[skin_bin]

    # Hair crown above forehead with M-shaped receding temple corners
    hair_top = cy - fh * 0.50
    temple_recede = (fh * 0.12) * np.exp(-0.5 * ((np.abs(xx - cx) - fw * 0.28) / (fw * 0.11)) ** 2)
    hairline_y = hair_top + fh * 0.09 - temple_recede
    in_head_crown = ((xx - cx) / (fw * 0.62)) ** 2 + ((yy - (cy - fh * 0.08)) / (fh * 0.72)) ** 2 <= 1.0
    hair_region = in_head_crown & (yy < hairline_y)
    skin_mask = ((skin_bin & (~hair_region)).astype(np.uint8)) * 255
    # Dark natural warm-black hair with fine strands
    hair_tex = rng.normal(0.0, 5.0, size=(h, w)).astype(np.float32)
    img[hair_region] = np.stack([
        30.0 + hair_tex,
        24.0 + hair_tex * 0.9,
        22.0 + hair_tex * 0.85,
    ], axis=-1)[hair_region]

    # Construct full 478 FaceMesh landmarks
    lm = np.zeros((478, 2), dtype=np.float32)
    lm[:, 0] = cx
    lm[:, 1] = cy

    # Face oval ring around ellipse
    for k, idx in enumerate(FACE_OVAL):
        ang = -np.pi / 2.0 + 2.0 * np.pi * (k / len(FACE_OVAL))
        lm[idx] = [cx + fw * 0.50 * np.cos(ang), cy + fh * 0.54 * np.sin(ang)]
    lm[10] = [cx, hair_top + 18.0]
    lm[152] = [cx, cy + fh * 0.54]
    lm[234] = [cx - fw * 0.50, cy]
    lm[454] = [cx + fw * 0.50, cy]
    lm[168] = [cx, cy - fh * 0.16]
    lm[6] = [cx, cy - fh * 0.08]
    lm[197] = [cx, cy - fh * 0.01]
    lm[195] = [cx, cy + fh * 0.05]
    lm[5] = [cx, cy + fh * 0.09]
    lm[4] = [cx, cy + fh * 0.12]
    lm[2] = [cx, cy + fh * 0.16]

    # Cheekbones
    for idx, off in ((116, (-0.32, 0.06)), (123, (-0.34, 0.11)), (50, (-0.25, 0.10)), (118, (-0.24, 0.04))):
        lm[idx] = [cx + fw * off[0], cy + fh * off[1]]
    for idx, off in ((345, (0.32, 0.06)), (352, (0.34, 0.11)), (280, (0.25, 0.10)), (347, (0.24, 0.04))):
        lm[idx] = [cx + fw * off[0], cy + fh * off[1]]

    # Eyebrows: paint dense dark inner brow, sparse/broken outer tail!
    for side, brow_conns in ((-1.0, FACEMESH_RIGHT_EYEBROW), (1.0, FACEMESH_LEFT_EYEBROW)):
        brow_ids = sorted({pt for e in brow_conns for pt in e})
        inner_x = cx + side * fw * 0.08
        outer_x = cx + side * fw * 0.34
        brow_y = cy - fh * 0.24
        for k, idx in enumerate(brow_ids):
            frac = k / max(1, len(brow_ids) - 1)
            bx = inner_x + (outer_x - inner_x) * frac
            arch = -6.0 * np.sin(np.pi * frac)
            row_off = -3.5 if k % 2 == 0 else 3.5
            lm[idx] = [bx, brow_y + arch + row_off]
        # Draw dense dark hair on inner 45% of brow, leave outer 55% sparse/skin-showing
        inner_end_x = inner_x + (outer_x - inner_x) * 0.45
        x_lo, x_hi = min(inner_x, inner_end_x), max(inner_x, inner_end_x)
        brow_inner = (xx >= x_lo) & (xx <= x_hi) & (np.abs(yy - (brow_y - 3.0)) <= 4.2)
        img[brow_inner] = np.clip(img[brow_inner] * 0.26 + rng.normal(0, 6, size=(int(np.count_nonzero(brow_inner)), 3)), 18, 95)

    # Eyes: crisp white sclera + textured brown iris + pure black pupil + bright specular catchlight
    for side, eye_conns, iris_c_idx, iris_conns in (
        (-1.0, FACEMESH_RIGHT_EYE, 468, FACEMESH_RIGHT_IRIS),
        (1.0, FACEMESH_LEFT_EYE, 473, FACEMESH_LEFT_IRIS),
    ):
        ex = cx + side * fw * 0.20
        ey = cy - fh * 0.11
        eye_rx = fw * 0.115
        eye_ry = fh * 0.048
        iris_r = eye_ry * 0.88

        eye_ids = sorted({pt for e in eye_conns for pt in e})
        for k, idx in enumerate(eye_ids):
            ang = 2.0 * np.pi * (k / len(eye_ids))
            lm[idx] = [ex + eye_rx * np.cos(ang), ey + eye_ry * np.sin(ang)]
        lm[iris_c_idx] = [ex, ey]
        iris_ids = sorted({pt for e in iris_conns for pt in e})
        for k, idx in enumerate(iris_ids):
            ang = 2.0 * np.pi * (k / len(iris_ids))
            lm[idx] = [ex + iris_r * np.cos(ang), ey + iris_r * np.sin(ang)]

        in_eye = ((xx - ex) / eye_rx) ** 2 + ((yy - ey) / eye_ry) ** 2 <= 1.0
        dist_i = np.hypot(xx - ex, yy - ey)
        in_iris = in_eye & (dist_i <= iris_r)
        in_pupil = in_eye & (dist_i <= iris_r * 0.30)
        # Sclera: clean off-white
        img[in_eye] = (234.0, 232.0, 230.0)
        # Iris: dark brown with subtle radial striations
        ang_map = np.arctan2(yy - ey, xx - ex)
        striation = 6.0 * np.sin(ang_map * 18.0)
        iris_col = np.stack([78.0 + striation, 58.0 + striation * 0.7, 46.0 + striation * 0.6], axis=-1)
        img[in_iris] = iris_col[in_iris]
        # Pure black pupil
        img[in_pupil] = (8.0, 8.0, 8.0)
        # Bright crisp catchlight dot at upper-right of iris
        cl_mask = np.hypot(xx - (ex + iris_r * 0.42), yy - (ey - iris_r * 0.35)) <= max(1.6, iris_r * 0.16)
        img[cl_mask] = (252.0, 252.0, 252.0)

    # Lips + Cupid's bow anchors
    lip_ids = sorted({pt for e in FACEMESH_LIPS for pt in e})
    lip_cy = cy + fh * 0.27
    lip_rx = fw * 0.18
    lip_ry = fh * 0.065
    for k, idx in enumerate(lip_ids):
        ang = 2.0 * np.pi * (k / len(lip_ids))
        lm[idx] = [cx + lip_rx * np.cos(ang), lip_cy + lip_ry * np.sin(ang)]
    lm[0] = [cx, lip_cy - lip_ry * 0.92]
    lm[37] = [cx - lip_rx * 0.26, lip_cy - lip_ry]
    lm[267] = [cx + lip_rx * 0.26, lip_cy - lip_ry]
    in_lips = ((xx - cx) / lip_rx) ** 2 + ((yy - lip_cy) / lip_ry) ** 2 <= 1.0
    img[in_lips] = (188.0, 114.0, 118.0)

    return np.clip(np.rint(img), 0, 255).astype(np.uint8), lm, skin_mask


def test_h1_eyebrow_fill_adds_textured_fibers_not_flat_black_and_respects_protect() -> None:
    img, lm, skin_mask = _build_synthetic_face(384)
    strengths = RetouchStrengths(eyebrow_fill=0.85)
    fw = float(np.linalg.norm(lm[454] - lm[234]))

    out = apply_manual_makeup(img, lm, skin_mask, strengths, face_width=fw)

    # Sparse outer right brow tail should become noticeably darker / fuller
    brow_ids = sorted({pt for e in FACEMESH_RIGHT_EYEBROW for pt in e})
    pts = lm[brow_ids]
    x_min, x_max = int(pts[:, 0].min()), int(pts[:, 0].max())
    y_min, y_max = int(pts[:, 1].min()), int(pts[:, 1].max())
    tail_x0 = x_min
    tail_x1 = x_min + max(4, (x_max - x_min) // 2)
    tail_before = img[y_min:y_max, tail_x0:tail_x1].astype(np.float32)
    tail_after = out[y_min:y_max, tail_x0:tail_x1].astype(np.float32)

    assert float(tail_after.mean()) < float(tail_before.mean()) - 3.5
    # Must NOT paint flat solid black: minimum brightness stays realistic and internal variance remains rich
    assert float(tail_after.min()) >= 14.0
    assert float(tail_after.std()) >= 6.0

    # Protect mask must yield strictly 0.0 modification under painted area
    protect = np.zeros(img.shape[:2], dtype=np.float32)
    protect[y_min:y_max, tail_x0:tail_x1] = 1.0
    out_prot = apply_manual_makeup(img, lm, skin_mask, strengths, face_width=fw, protect_mask=protect)
    assert np.array_equal(out_prot[y_min:y_max, tail_x0:tail_x1], img[y_min:y_max, tail_x0:tail_x1])

    # Bare forehead skin strictly above the upper eyebrow arch must have ZERO spill / zero periodic oscillation
    above_y0 = max(0, y_min - 14)
    above_y1 = max(above_y0 + 4, y_min - 3)
    above_diff = np.abs(out[above_y0:above_y1, x_min:x_max].astype(np.int32) - img[above_y0:above_y1, x_min:x_max].astype(np.int32))
    assert int(above_diff.max()) == 0, f"Bare skin above upper brow arch was spilled onto: max_diff={above_diff.max()}"

    # Inside the filled eyebrow region, changes must be strictly one-sided (never brightening smooth skin into zebra waves)
    tail_signed = out[y_min:y_max, tail_x0:tail_x1].astype(np.float32).mean(axis=2) - img[y_min:y_max, tail_x0:tail_x1].astype(np.float32).mean(axis=2)
    assert float(np.percentile(tail_signed, 98)) <= 1.5, f"Detected alternating bright wave peaks on brow tail: p98={np.percentile(tail_signed, 98):.2f}"


def test_h1_iris_clarity_and_contact_lens_protects_sclera_pupil_and_catchlight() -> None:
    img, lm, skin_mask = _build_synthetic_face(384)
    fw = float(np.linalg.norm(lm[454] - lm[234]))
    strengths = RetouchStrengths(
        iris_clarity=0.85,
        contact_lens_tint=0.80,
        contact_lens_shade="amber_brown",
    )

    out = apply_manual_makeup(img, lm, skin_mask, strengths, face_width=fw)

    # Inspect right eye (center at landmark 468)
    ic = lm[468]
    iris_ids = sorted({pt for e in FACEMESH_RIGHT_IRIS for pt in e})
    ir = float(np.median(np.linalg.norm(lm[iris_ids] - ic, axis=1)))
    yy, xx = np.mgrid[0 : img.shape[0], 0 : img.shape[1]].astype(np.float32)
    dist = np.hypot(xx - ic[0], yy - ic[1])

    # 1. Mid-iris annulus should clearly shift warmer (higher R-B delta) and brighter/more detailed
    mid_ring = (dist >= ir * 0.48) & (dist <= ir * 0.78)
    # Exclude catchlight
    cl_mask = np.hypot(xx - (ic[0] + ir * 0.42), yy - (ic[1] - ir * 0.35)) <= max(2.2, ir * 0.22)
    mid_clean = mid_ring & (~cl_mask)
    warm_before = float((img[:, :, 0].astype(np.float32) - img[:, :, 2].astype(np.float32))[mid_clean].mean())
    warm_after = float((out[:, :, 0].astype(np.float32) - out[:, :, 2].astype(np.float32))[mid_clean].mean())
    assert warm_after > warm_before + 3.0

    # 2. Pure black pupil center must stay deep dark (zero gray washout)
    pupil_core = dist <= ir * 0.24
    assert float(out[pupil_core].mean()) <= float(img[pupil_core].mean()) + 1.5

    # 3. Native specular catchlight peak must remain 100% crisp and bright
    cl_center_x, cl_center_y = int(round(ic[0] + ir * 0.42)), int(round(ic[1] - ir * 0.35))
    assert float(out[cl_center_y, cl_center_x].mean()) >= 248.0

    # 4. Sclera (white of eye outside iris) must have ZERO color bleed
    eye_ids = sorted({pt for e in FACEMESH_RIGHT_EYE for pt in e})
    eye_pts = lm[eye_ids]
    sclera_x = int(round(float(eye_pts[:, 0].min()) + 3))
    sclera_y = int(round(float(ic[1])))
    assert np.max(np.abs(out[sclera_y, sclera_x].astype(np.int32) - img[sclera_y, sclera_x].astype(np.int32))) == 0


def test_h1_dewy_skin_highlight_preserves_high_freq_pores_above_0990() -> None:
    img, lm, skin_mask = _build_synthetic_face(512)
    fw = float(np.linalg.norm(lm[454] - lm[234]))
    strengths = RetouchStrengths(dewy_skin_highlight=0.90)

    out = apply_manual_makeup(img, lm, skin_mask, strengths, face_width=fw)

    # Nose tip dewdrop patch around landmark 4
    nx, ny = int(round(lm[4][0])), int(round(lm[4][1]))
    r = 18
    patch_before = img[ny - r : ny + r, nx - r : nx + r].astype(np.float32)
    patch_after = out[ny - r : ny + r, nx - r : nx + r].astype(np.float32)

    # Visible luminous lift without blown-out clipping
    assert float(patch_after.mean()) > float(patch_before.mean()) + 2.5
    assert float(patch_after.max()) < 252.0

    # High-frequency pore correlation gate: r >= 0.990
    g_before = cv2.cvtColor(patch_before.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    g_after = cv2.cvtColor(patch_after.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    hf_before = (g_before - cv2.GaussianBlur(g_before, (0, 0), 2.2)).ravel()
    hf_after = (g_after - cv2.GaussianBlur(g_after, (0, 0), 2.2)).ravel()
    pore_r = float(np.corrcoef(hf_before, hf_after)[0, 1])
    assert pore_r >= 0.990, f"Dewy highlight pore correlation too low: {pore_r:.4f}"


def test_h2_clothing_lint_removal_cleans_dandruff_and_exempts_stripes_buttons_sequins_and_protect() -> None:
    h, w = 360, 480
    rng = np.random.default_rng(77)
    base = np.full((h, w, 3), (26, 28, 32), dtype=np.float32) + rng.normal(0.0, 1.4, size=(h, w, 3)).astype(np.float32)
    img = np.clip(np.rint(base), 0, 255).astype(np.uint8)
    clothing_matte = np.ones((h, w), dtype=np.float32)

    # Zone A (left dark suit shoulder): isolated whitish dandruff specks + short thin white lint fiber
    speck_coords = [(65, 80), (92, 110), (74, 150), (118, 95)]
    for sx, sy in speck_coords:
        cv2.circle(img, (sx, sy), 2, (205, 206, 210), -1)
    cv2.line(img, (60, 195), (76, 202), (195, 196, 200), 1)

    # Zone B (top-right): fine pinstripe suit fabric (vertical light pinstripes every 7 px)
    for px in range(250, 440, 7):
        img[40:160, px : px + 2] = (92, 95, 102)

    # Zone C (bottom-right): orange suit button + dense gold sequin cluster
    cv2.circle(img, (300, 255), 11, (220, 118, 36), -1)  # orange button
    cv2.circle(img, (303, 252), 2, (250, 224, 190), -1)  # button specular
    for gy in range(215, 315, 8):
        for gx in range(360, 445, 8):
            cv2.circle(img, (gx, gy), 2, (215, 178, 96), -1)  # gold sequins

    # Zone D (bottom-left): identical white speck covered by manual protect brush!
    cv2.circle(img, (90, 275), 2, (210, 210, 212), -1)
    protect_mask = np.zeros((h, w), dtype=np.float32)
    cv2.circle(protect_mask, (90, 275), 12, 1.0, -1)

    out = apply_clothing_lint_removal(
        img,
        clothing_matte,
        strength=0.90,
        protect_mask=protect_mask,
    )

    # 1. Zone A dandruff specks & lint fiber must be decisively cleaned back toward dark suit tone
    for sx, sy in speck_coords:
        assert float(out[sy, sx].mean()) < 70.0, f"Speck at {(sx, sy)} was not removed: {out[sy, sx]}"
    assert float(out[198, 68].mean()) < 75.0, "Lint fiber was not removed"

    # 2. Zone B pinstripe suit fabric must remain 100% crisp & protected (MAE < 0.2)
    stripe_mae = float(np.mean(np.abs(out[55:145, 265:425].astype(np.float32) - img[55:145, 265:425].astype(np.float32))))
    assert stripe_mae <= 0.25, f"Pinstripe weave damaged! MAE={stripe_mae:.3f}"

    # 3. Zone C orange button + gold sequins must have ZERO false-positive damage
    btn_diff = int(np.max(np.abs(out[240:270, 285:315].astype(np.int32) - img[240:270, 285:315].astype(np.int32))))
    seq_diff = int(np.max(np.abs(out[215:315, 360:445].astype(np.int32) - img[215:315, 360:445].astype(np.int32))))
    assert btn_diff == 0, f"Suit button altered! max_diff={btn_diff}"
    assert seq_diff == 0, f"Sequin cluster altered! max_diff={seq_diff}"

    # 4. Zone D manual protect brush must have STRICT 0.0 modification
    prot_diff = int(np.max(np.abs(out[protect_mask > 0.5].astype(np.int32) - img[protect_mask > 0.5].astype(np.int32))))
    assert prot_diff == 0, f"Protect brush violated! max_diff={prot_diff}"


def test_h3_hairline_fluff_fill_softens_m_corners_without_hard_edge_or_forehead_pollution() -> None:
    img, lm, skin_mask = _build_synthetic_face(512)
    before_lm = lm.copy()

    out = refine_hair(
        img,
        lm,
        skin_mask,
        hairline_fluff_fill_strength=0.85,
    )

    # 1. Zero geometric landmark displacement (facial thirds 100% preserved)
    assert np.array_equal(lm, before_lm)

    # 2. M-temple concave corner just below hair edge should soften gently downward
    cx = int(round(lm[10][0]))
    fw = float(np.linalg.norm(lm[454] - lm[234]))
    temple_x = int(round(cx - fw * 0.28))
    # Locate hair-to-skin edge column at temple_x
    col_l = img[:, temple_x].mean(axis=1)
    edge_ys = np.where((col_l[:-1] < 80.0) & (col_l[1:] > 120.0))[0]
    assert len(edge_ys) >= 1
    ey = int(edge_ys[0]) + 1
    band_before = img[ey : ey + 5, temple_x - 8 : temple_x + 8].astype(np.float32)
    band_after = out[ey : ey + 5, temple_x - 8 : temple_x + 8].astype(np.float32)
    assert float(band_after.mean()) < float(band_before.mean()) - 2.5
    # Must NEVER paint a harsh solid black wig border: stays softly translucent
    assert float(band_after.mean()) > 85.0

    # 3. Clean lower/mid center forehead skin AND open temple skin >=10 px outside the narrow hairline edge
    # must remain strictly untouched (0 diagonal streaks / wood-grain pollution on open smooth temple skin!)
    mid_y = int(round(lm[10][1] + fw * 0.24))
    clean_patch_diff = int(
        np.max(np.abs(out[mid_y : mid_y + 12, cx - 12 : cx + 12].astype(np.int32) - img[mid_y : mid_y + 12, cx - 12 : cx + 12].astype(np.int32)))
    )
    assert clean_patch_diff == 0

    open_temple_y0 = ey + 10
    open_temple_y1 = open_temple_y0 + 16
    open_temple_diff = np.abs(
        out[open_temple_y0:open_temple_y1, temple_x - 10 : temple_x + 10].astype(np.int32)
        - img[open_temple_y0:open_temple_y1, temple_x - 10 : temple_x + 10].astype(np.int32)
    )
    assert int(open_temple_diff.max()) == 0, f"Open temple skin polluted by hairline streaks: max_diff={open_temple_diff.max()}"

    # Hairline delta must be strictly one-sided dark convergence (never alternating bright wave crests)
    band_signed = out[ey : ey + 8, temple_x - 8 : temple_x + 8].astype(np.float32).mean(axis=2) - img[ey : ey + 8, temple_x - 8 : temple_x + 8].astype(np.float32).mean(axis=2)
    assert float(np.percentile(band_signed, 98)) <= 1.2, f"Detected alternating bright wood-grain waves on hairline: p98={np.percentile(band_signed, 98):.2f}"

    # 4. Manual protect brush must guarantee strict 0.0 modification on hairline
    protect = np.zeros(img.shape[:2], dtype=np.float32)
    protect[ey - 4 : ey + 10, temple_x - 12 : temple_x + 12] = 1.0
    out_prot = refine_hair(img, lm, skin_mask, hairline_fluff_fill_strength=0.85, protect_mask=protect)
    assert np.array_equal(out_prot[ey : ey + 6, temple_x - 8 : temple_x + 8], img[ey : ey + 6, temple_x - 8 : temple_x + 8])


def test_h3_rejects_shaded_temple_skin_isolated_stray_hair_and_ambiguous_face_parsing() -> None:
    from portrait_craft.ai_runtime.vision import FaceParsingMaps

    img, lm, skin_mask = _build_synthetic_face(512)
    cx = int(round(lm[10][0]))
    fw = float(np.linalg.norm(lm[454] - lm[234]))
    temple_x = int(round(cx - fw * 0.28))
    col_l = img[:, temple_x].mean(axis=1)
    ey = int(np.where((col_l[:-1] < 80.0) & (col_l[1:] > 120.0))[0][0]) + 1

    # 1. Paint a smooth shaded temple-skin patch (~12 L* darker than mid-forehead) + isolated stray hair
    # well below the real hairline edge -> fallback branch must NEVER misclassify either as hair_solid!
    img_shaded = img.copy()
    shade_y0, shade_y1 = ey + 16, ey + 44
    shade_x0, shade_x1 = temple_x - 14, temple_x + 14
    img_shaded[shade_y0:shade_y1, shade_x0:shade_x1] = np.clip(
        img_shaded[shade_y0:shade_y1, shade_x0:shade_x1].astype(np.float32) * 0.80,
        0,
        255,
    ).astype(np.uint8)
    # Isolated 1-px dark stray hair strand across bare right temple skin
    stray_x0, stray_x1 = int(round(cx + fw * 0.16)), int(round(cx + fw * 0.36))
    stray_y = ey + 26
    cv2.line(img_shaded, (stray_x0, stray_y), (stray_x1, stray_y + 4), (26, 22, 20), 1)

    out_fallback = refine_hair(img_shaded, lm, skin_mask, hairline_fluff_fill_strength=0.90)
    shade_diff = int(
        np.max(
            np.abs(
                out_fallback[shade_y0:shade_y1, shade_x0:shade_x1].astype(np.int32)
                - img_shaded[shade_y0:shade_y1, shade_x0:shade_x1].astype(np.int32)
            )
        )
    )
    assert shade_diff == 0, f"Shaded smooth temple skin was misclassified as hair: max_diff={shade_diff}"
    stray_diff = int(
        np.max(
            np.abs(
                out_fallback[stray_y - 3 : stray_y + 8, stray_x0:stray_x1].astype(np.int32)
                - img_shaded[stray_y - 3 : stray_y + 8, stray_x0:stray_x1].astype(np.int32)
            )
        )
    )
    assert stray_diff == 0, f"Isolated stray hair on forehead was halo-painted: max_diff={stray_diff}"

    # 2. With FaceParsingMaps: ambiguous temple skin (hair=0.50, skin=0.60) must be strictly rejected
    # from hair_solid (requires hair >= 0.55 AND skin < 0.48).
    h, w = img.shape[:2]
    z = np.zeros((h, w), dtype=np.float32)
    fp_hair = (img.mean(axis=2) < 70.0).astype(np.float32)
    fp_skin = (skin_mask > 128).astype(np.float32)
    # Inject ambiguous shaded temple region with hair=0.50 & skin=0.60
    fp_hair[shade_y0:shade_y1, shade_x0:shade_x1] = 0.50
    fp_skin[shade_y0:shade_y1, shade_x0:shade_x1] = 0.60
    fp = FaceParsingMaps(
        classes_19=np.zeros((h, w), dtype=np.uint8),
        skin=fp_skin,
        eyeglass_region=z,
        eyeglass_frame=z,
        hair=fp_hair,
        makeup_protect=z,
        lips_and_brows=z,
        earrings=z,
        neck=z,
        neck_jewelry=z,
        clothing=z,
        hat=z,
        model_id="test",
    )
    out_fp = refine_hair(
        img_shaded,
        lm,
        skin_mask,
        hairline_fluff_fill_strength=0.90,
        face_parsing=fp,
    )
    fp_shade_diff = int(
        np.max(
            np.abs(
                out_fp[shade_y0:shade_y1, shade_x0:shade_x1].astype(np.int32)
                - img_shaded[shade_y0:shade_y1, shade_x0:shade_x1].astype(np.int32)
            )
        )
    )
    assert fp_shade_diff == 0, f"Ambiguous FaceParsing temple skin was stained: max_diff={fp_shade_diff}"


def test_route_h_demographics_child_and_male_safety() -> None:
    base = RetouchStrengths(
        auto_subject_adaptation=True,
        eyebrow_fill=0.8,
        iris_clarity=0.7,
        contact_lens_tint=0.6,
        dewy_skin_highlight=0.7,
        hairline_fluff_fill=0.6,
    )
    child_s = adapt_strengths_for_demographics(base, FaceDemographics(age_group="child"))
    assert child_s.eyebrow_fill == 0.0
    assert child_s.iris_clarity == 0.0
    assert child_s.contact_lens_tint == 0.0
    assert child_s.dewy_skin_highlight == 0.0
    assert child_s.hairline_fluff_fill == 0.0

    male_s = adapt_strengths_for_demographics(base, FaceDemographics(age_group="adult", gender_hint="male"))
    assert male_s.contact_lens_tint == 0.0
    assert male_s.dewy_skin_highlight == 0.0
    assert male_s.eyebrow_fill < 0.35
    assert male_s.iris_clarity < 0.45


def test_h2_exempts_herringbone_weave_silver_necklace_and_skin_collar_boundaries() -> None:
    h, w = 360, 480
    rng = np.random.default_rng(1234)
    img = np.clip(
        np.rint(np.full((h, w, 3), (28, 30, 34), dtype=np.float32) + rng.normal(0.0, 1.2, size=(h, w, 3))),
        0,
        255,
    ).astype(np.uint8)
    clothing_matte = np.ones((h, w), dtype=np.float32)

    # 1. Herringbone diagonal V-chevron weave in top-left quadrant
    for y in range(40, 165):
        for x in range(40, 210):
            col_band = (x // 12) % 2
            diag = (x + y) % 6 if col_band == 0 else (x - y) % 6
            if diag < 2:
                img[y, x] = (78, 80, 86)

    # 2. Bright silver metallic necklace bead chain (tightly clustered bright pinpoints + jewelry_mask)
    jewelry_mask = np.zeros((h, w), dtype=np.float32)
    for k in range(14):
        nx = 260 + k * 10
        ny = int(round(120 + 24 * np.sin(np.pi * k / 13.0)))
        cv2.circle(img, (nx, ny), 2, (242, 244, 248), -1)
        cv2.circle(jewelry_mask, (nx, ny), 5, 1.0, -1)

    # 3. White dress-shirt collar V-edge on bottom-left
    img[220:320, 40:140] = (238, 240, 244)

    # 4. Isolated white dandruff on clean bottom-right dark suit
    cv2.circle(img, (340, 260), 2, (206, 208, 212), -1)

    out = apply_clothing_lint_removal(
        img,
        clothing_matte,
        strength=0.95,
        jewelry_mask=jewelry_mask,
    )

    # Herringbone weave preserved untouched (MAE < 0.25)
    hb_mae = float(np.mean(np.abs(out[55:150, 55:195].astype(np.float32) - img[55:150, 55:195].astype(np.float32))))
    assert hb_mae <= 0.25, f"Herringbone weave damaged! MAE={hb_mae:.3f}"

    # Silver necklace 100% untouched
    jewel_diff = int(np.max(np.abs(out[jewelry_mask > 0.5].astype(np.int32) - img[jewelry_mask > 0.5].astype(np.int32))))
    assert jewel_diff == 0

    # White shirt collar & collar boundary untouched
    collar_diff = int(np.max(np.abs(out[220:320, 40:140].astype(np.int32) - img[220:320, 40:140].astype(np.int32))))
    assert collar_diff == 0

    # Isolated dandruff on plain dark suit cleanly removed
    assert float(out[260, 340].mean()) < 70.0


def test_route_h_end_to_end_engine_retouch_respects_all_controls_and_protect_strokes() -> None:
    from PIL import Image

    from portrait_craft.core.edit_settings import BrushStroke, EditSettings, MaskCorrections
    from portrait_craft.core.models import FaceDetectionSummary, PresetConfig
    from portrait_craft.retouch.engine import LocalRetouchEngine
    from portrait_craft.retouch.face import AnalyzedFace

    img, lm, skin_mask = _build_synthetic_face(384)
    # Add dark suit shoulder below face with isolated white dandruff speck
    img[305:384, :] = (24, 26, 30)
    cv2.circle(img, (110, 340), 2, (206, 208, 212), -1)
    cv2.circle(img, (270, 340), 2, (206, 208, 212), -1)  # protected by manual brush!
    clothing_matte = np.zeros((384, 384), dtype=np.float32)
    clothing_matte[300:384, :] = 1.0

    ys, xs = np.nonzero(skin_mask)
    face = AnalyzedFace(
        bounds=(int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1),
        landmarks=lm,
        skin_mask=skin_mask,
    )
    summary = FaceDetectionSummary(faces_detected=1, provider="test")

    preset = PresetConfig(
        name="route_h_test",
        display_name="Route H Test",
        description="End-to-end test",
        child_safe=False,
        strengths=RetouchStrengths(
            eyebrow_fill=0.75,
            iris_clarity=0.75,
            contact_lens_tint=0.65,
            contact_lens_shade="cool_ash",
            dewy_skin_highlight=0.75,
            hairline_fluff_fill=0.75,
            clothing_lint_removal=0.90,
        ),
        adjustments=EditSettings(
            mask_corrections=MaskCorrections(
                protect=[
                    BrushStroke(
                        mode="paint",
                        size=0.05,
                        feather=0.1,
                        flow=1.0,
                        points=[(270.0 / 384.0, 340.0 / 384.0)],
                    ),
                ],
            ),
        ),
    )

    engine = LocalRetouchEngine()
    res = engine.retouch(
        Image.fromarray(img, mode="RGB"),
        preset,
        summary,
        faces=[face],
        clothing_matte=clothing_matte,
    )
    out = np.asarray(res.image, dtype=np.uint8)

    # Unprotected speck on dark suit removed, protected speck 100% preserved
    assert float(out[340, 110].mean()) < 75.0
    assert np.array_equal(out[338:343, 268:273], img[338:343, 268:273])
    # Makeup layer opacity reflects active couture controls
    makeup_layers = [layer for layer in res.layers if layer.name == "Manual Makeup & Contour"]
    assert makeup_layers and makeup_layers[0].visible and makeup_layers[0].opacity >= 0.70


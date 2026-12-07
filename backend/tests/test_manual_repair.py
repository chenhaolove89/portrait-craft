import hashlib
from pathlib import Path

import numpy as np
from PIL import Image

from portrait_craft.core.edit_settings import EditSettings, RepairStroke
from portrait_craft.core.models import ComputeMode, RetouchStrengths
from portrait_craft.core.precision import read_working_srgb
from portrait_craft.core.presets import get_preset
from portrait_craft.retouch.manual_repair import apply_repairs
from portrait_craft.runtime import create_container


def test_healing_keeps_untouched_high_precision_pixels() -> None:
    rgb = np.full((61, 61, 3), 0.54321, dtype=np.float32)
    rgb[28:33, 28:33] = 0.1
    stroke = RepairStroke(kind="heal", points=[(0.5, 0.5)], size=0.25, feather=0, flow=1)
    healed = apply_repairs(rgb, [stroke])
    assert np.allclose(healed[30, 30], rgb[0, 0], atol=0.02)
    np.testing.assert_array_equal(healed[:12], rgb[:12])
    np.testing.assert_array_equal(rgb[30, 30], np.full(3, 0.1, dtype=np.float32))


def test_clone_uses_sample_offset_and_does_not_wrap_at_frame_edge() -> None:
    width = 81
    rgb = np.zeros((61, width, 3), dtype=np.float32)
    rgb[:, :16] = (0.62139, 0.40853, 0.21013)
    stroke = RepairStroke(
        kind="clone", source=(0.05, 0.5), points=[(0.75, 0.5), (0.85, 0.5)],
        size=0.25, feather=0, flow=1,
    )
    cloned = apply_repairs(rgb, [stroke])
    np.testing.assert_array_equal(cloned[30, 60], rgb[30, 4])
    np.testing.assert_array_equal(cloned[30, 68], rgb[30, 12])
    np.testing.assert_array_equal(cloned[30, 54], rgb[30, 54])
    np.testing.assert_array_equal(cloned[4], rgb[4])


async def test_manual_clone_reaches_framed_preview_and_delivery_file(tmp_path: Path) -> None:
    source = tmp_path / "source.png"
    pixels = np.full((120, 160, 3), 40, dtype=np.uint8)
    pixels[:, :58] = (150, 100, 50)
    Image.fromarray(pixels).save(source)
    original = hashlib.sha256(source.read_bytes()).digest()
    preset = get_preset("natural_family").model_copy(update={
        "create_psd": False, "create_proof": False, "export_format": "png", "export_bit_depth": 16,
        "strengths": RetouchStrengths(shadow_lift=0, highlight_recovery=0),
        "adjustments": EditSettings(repairs=[RepairStroke(
            kind="clone", source=(0.2, 0.5), points=[(0.75, 0.5)], size=0.12, feather=0, flow=1,
        )]),
    })
    preset.adjustments.framing.flip_horizontal = True
    output = tmp_path / "output"
    pipeline = create_container(read_roots=[tmp_path], write_roots=[output]).pipeline
    preview = await pipeline.render_preview_details(str(source), preset, portrait_mask="skin")
    assert preview.portrait_mask is not None
    assert preview.portrait_mask.size == preview.after.size
    result = await pipeline.process_image(source, output, preset, ComputeMode.LOCAL)
    assert result.output_export_path
    exported = read_working_srgb(Path(result.output_export_path))
    np.testing.assert_array_equal(np.asarray(preview.after), np.asarray(exported.to_image()))
    np.testing.assert_array_equal(exported.rgb[60, 40], exported.rgb[60, 127])
    assert exported.rgb[60, 40, 0] > exported.rgb[10, 40, 0] + 0.3
    assert hashlib.sha256(source.read_bytes()).digest() == original


def test_roi_clone_preserves_large_feathered_stroke_across_crop_boundary() -> None:
    width, height = 640, 480
    rng = np.random.default_rng(11)
    source = rng.uniform(0.1, 0.85, size=(height, width, 3)).astype(np.float32)
    source[:, :220, 0] = np.clip(source[:, :220, 0] + 0.15, 0.0, 1.0)
    stroke = RepairStroke(
        kind="clone",
        source=(0.15, 0.45),
        points=[(0.4, 0.4), (0.75, 0.7)],
        size=0.35,
        feather=1.0,
        flow=0.75,
    )
    full_edited = apply_repairs(source, [stroke])

    ox, oy, rw, rh = 240, 180, 160, 160
    roi_input = source[oy:oy + rh, ox:ox + rw].copy()
    roi_with_sample_source = apply_repairs(
        roi_input,
        [stroke],
        full_size=(width, height),
        origin=(ox, oy),
        sample_source=source,
    )
    roi_with_provider = apply_repairs(
        roi_input,
        [stroke],
        full_size=(width, height),
        origin=(ox, oy),
        sample_provider=lambda box, _idx: source[box[1]:box[3], box[0]:box[2]],
    )
    expected = full_edited[oy:oy + rh, ox:ox + rw]
    np.testing.assert_allclose(roi_with_sample_source, expected, atol=1e-6)
    np.testing.assert_allclose(roi_with_provider, expected, atol=1e-6)

"""Tests for Pydantic domain models and child-safe preset resolution."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from portrait_craft.core.models import (
    AgentEvent,
    BatchRequest,
    ComputeMode,
    RetouchStrengths,
)
from portrait_craft.core.presets import (
    get_preset,
    list_presets,
    parse_export_recipe,
    resolve_preset,
)


def test_builtin_presets_enforce_child_safe_defaults() -> None:
    presets = list_presets()
    names = [p.name for p in presets]
    assert names == [
        "cool_glow_portrait",
        "vivid_portrait",
        "natural_family",
        "natural_portrait",
        "child_safe",
        "backlit_warm",
        "studio_portrait",
        "commercial_portrait",
        "bridal_luminous",
        "korean_studio",
        "japanese_airy",
        "forest_fresh",
        "film_editorial",
        "vintage_hk",
        "night_neon_portrait",
        "monochrome_editorial",
    ]
    assert get_preset("cool_glow_portrait").adjustments.background.hsl["aqua"].hue > 0
    assert get_preset("vivid_portrait").look == "vivid"
    assert get_preset("natural_family").look == "natural"

    for preset in presets:
        assert preset.strengths.allow_liquify is False
        assert preset.strengths.allow_body_reshape is False
        if preset.name not in ("studio_portrait", "commercial_portrait"):
            assert preset.strengths.allow_face_reshape is False
        if preset.name != "commercial_portrait":
            assert preset.strengths.body_skin_smoothing == 0
            assert preset.strengths.body_skin_evenness == 0
        if preset.child_safe:
            assert preset.strengths.allow_face_reshape is False
            assert preset.strengths.skin_smoothing <= 0.35
            assert preset.strengths.fine_wrinkle_removal <= 0.45
            assert preset.strengths.smile_line_sculpt <= 0.45
            assert preset.strengths.skin_whitening <= 0.25
    assert [p.name for p in presets if p.child_safe] == ["child_safe"]
    studio = get_preset("studio_portrait")
    assert studio.child_safe is False
    assert studio.strengths.allow_face_reshape is True
    assert 0.10 <= studio.strengths.jaw_slim <= 0.25
    commercial = get_preset("commercial_portrait")
    assert commercial.child_safe is False
    assert commercial.strengths.allow_face_reshape is True
    assert 0.28 <= commercial.strengths.jaw_slim <= 0.50
    assert commercial.strengths.fine_wrinkle_removal > studio.strengths.fine_wrinkle_removal
    assert commercial.strengths.smile_line_sculpt > studio.strengths.smile_line_sculpt
    assert commercial.strengths.fine_wrinkle_removal >= 0.45
    assert commercial.strengths.smile_line_sculpt >= 0.30
    assert commercial.strengths.skin_smoothing > get_preset("natural_portrait").strengths.skin_smoothing

    child_safe = get_preset("child_safe")
    assert child_safe.strengths.skin_smoothing < get_preset("natural_family").strengths.skin_smoothing
    assert child_safe.strengths.preserve_texture >= 0.90

    # Verify curated commercial expansion presets have distinct editorial grading signatures
    assert get_preset("monochrome_editorial").adjustments.color.saturation == pytest.approx(-1.0)
    assert get_preset("forest_fresh").adjustments.background.hsl["green"].hue > 0
    assert get_preset("night_neon_portrait").adjustments.detail.noise_reduction >= 0.20
    assert get_preset("night_neon_portrait").adjustments.relight.preset == "soft_fill"
    assert get_preset("vintage_hk").adjustments.color_grading.shadows.saturation >= 15.0
    assert get_preset("bridal_luminous").adjustments.color.highlights <= -0.15


def test_resolve_preset_blocks_unsafe_overrides() -> None:
    with pytest.raises(ValueError, match="forbids liquify or face reshape"):
        resolve_preset("child_safe", {"allow_liquify": True})

    with pytest.raises(ValueError, match="forbids liquify or face reshape"):
        resolve_preset("child_safe", {"allow_face_reshape": True})

    with pytest.raises(ValueError, match="forbids body reshape"):
        resolve_preset("child_safe", {"allow_body_reshape": True})

    with pytest.raises(ValueError, match="skin_smoothing <="):
        resolve_preset("child_safe", {"skin_smoothing": 0.75})

    with pytest.raises(ValueError, match="skin_whitening <="):
        resolve_preset("child_safe", {"skin_whitening": 0.6})

    with pytest.raises(ValueError, match="Unknown strength override"):
        resolve_preset("natural_family", {"nonexistent": 0.5})

    for regular_name in (
        "cool_glow_portrait",
        "vivid_portrait",
        "natural_portrait",
        "natural_family",
        "backlit_warm",
    ):
        resolved = resolve_preset(
            regular_name,
            {"skin_whitening": 0.85, "skin_smoothing": 0.70, "allow_face_reshape": True},
        )
        assert resolved.strengths.skin_whitening == 0.85
        assert resolved.strengths.skin_smoothing == 0.70
        assert resolved.strengths.allow_face_reshape is True


def test_resolve_preset_applies_safe_overrides_without_mutating_builtin() -> None:
    resolved = resolve_preset(
        "backlit_warm",
        {"warmth_shift": 0.25, "shadow_lift": 0.5},
        export_format="png",
        create_psd=False,
    )
    assert resolved.strengths.warmth_shift == 0.25
    assert resolved.strengths.shadow_lift == 0.5
    assert resolved.export_format == "png"
    assert resolved.create_psd is False
    assert get_preset("backlit_warm").strengths.warmth_shift == 0.18


def test_studio_preset_allows_natural_jawline_and_safe_user_tuning() -> None:
    studio = get_preset("studio_portrait")
    assert studio.child_safe is False
    assert studio.strengths.allow_face_reshape is True

    tuned = resolve_preset(
        "studio_portrait",
        {"allow_face_reshape": False, "eye_size": 0.2},
    )
    assert tuned.strengths.allow_face_reshape is False
    assert tuned.strengths.eye_size == 0.2
    assert get_preset("studio_portrait").strengths.eye_size == 0.0


def test_model_validation_bounds() -> None:
    with pytest.raises(ValidationError):
        RetouchStrengths(skin_smoothing=1.5)
    with pytest.raises(ValidationError):
        RetouchStrengths(eye_size=1.5)

    req = BatchRequest(input_dir="in", output_dir="out")
    assert req.compute_mode == ComputeMode.LOCAL

    event = AgentEvent(event_type="assistant_delta", content="hello")
    assert event.timestamp.tzinfo is not None


def test_desktop_recipe_exchange_supports_legacy_and_single_preset_bundles() -> None:
    recipe = parse_export_recipe('{"preset": "natural_family", "export_bit_depth": 16}')
    assert recipe.export_bit_depth == 16
    bundle = json.dumps({
        "kind": "portrait-craft.preset-library",
        "version": 1,
        "presets": [{"name": "Archival", "category": "Wedding", "recipe": recipe.model_dump(mode="json")}],
    })
    assert parse_export_recipe(bundle) == recipe
    with pytest.raises(ValueError, match="exactly one preset"):
        parse_export_recipe(json.dumps({
            "kind": "portrait-craft.preset-library", "version": 1, "presets": [],
        }))
    with pytest.raises(ValueError, match="recipe object"):
        parse_export_recipe("[]")

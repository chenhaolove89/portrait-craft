"""Conservative natural-language edit proposals over the existing non-destructive recipe."""

from __future__ import annotations

import re
from typing import Any

from portrait_craft.core.edit_settings import EditSettings
from portrait_craft.core.models import ExportRecipe, RetouchStrengths
from portrait_craft.core.presets import get_preset, resolve_preset

_UNSUPPORTED_GEOMETRY = re.compile(
    r"bigger\s+eyes|enlarge\s+eyes|eyes?\s+(?:bigger|larger|wider)|"
    r"slimm?(?:er|ing)?\s+(?:face|nose|body|waist|jaw|legs?)|"
    r"(?:face|nose|body|waist|jaw|legs?)\s+slimm?(?:er|ing)?|"
    r"liquif|reshape|大眼|瘦脸|瘦身|瘦腿|瘦腰|隆鼻|液化|换装|换背景|生成式",
    re.IGNORECASE,
)


def _has(text: str, *patterns: str) -> bool:
    return any(re.search(pattern, text, re.IGNORECASE) for pattern in patterns)


def _bounded(value: float, low: float, high: float) -> float:
    return round(max(low, min(high, value)), 4)


def propose_recipe_changes(
    recipe: ExportRecipe,
    instruction: str,
    *,
    autopilot: Any = None,
) -> tuple[ExportRecipe, list[str]]:
    """Translate a bounded edit vocabulary & optional AI Auto-Pilot visual diagnosis; never reshape anatomy."""
    prompt = instruction.strip()
    if not prompt or len(prompt) > 500:
        raise ValueError("Describe the edit in 1–500 characters.")
    if _UNSUPPORTED_GEOMETRY.search(prompt):
        raise ValueError(
            "Assistant edits do not change face/body geometry or synthesize replacement content. "
            "Use the explicit adult geometry controls where available."
        )
    lower = prompt.casefold()
    base = get_preset(recipe.preset)
    strengths = {**base.strengths.model_dump(), **recipe.strength_overrides}
    settings = recipe.adjustments.model_copy(deep=True) if recipe.adjustments else EditSettings()
    color = settings.color.model_dump()
    changes: list[str] = []

    exposure_match = re.search(
        r"(?:exposure|曝光)\s*(?:to|=|设为|调整为|调到)\s*"
        r"([+-]?(?:\d+(?:\.\d+)?|\.\d+))", lower,
    )
    exposure_delta = re.search(
        r"(?:increase|decrease)\s+exposure\s+by\s+"
        r"([+-]?(?:\d+(?:\.\d+)?|\.\d+))", lower,
    )
    if exposure_match:
        color["exposure"] = _bounded(float(exposure_match.group(1)), -4, 4)
        changes.append(f"Exposure set to {color['exposure']:g} EV")
    elif exposure_delta:
        direction = 1 if lower.startswith("increase", exposure_delta.start()) else -1
        delta = direction * abs(float(exposure_delta.group(1)))
        color["exposure"] = _bounded(color["exposure"] + delta, -4, 4)
        changes.append(f"Exposure adjusted by {delta:g} EV")
    elif _has(lower, r"\bbrighten\b|\bbrighter\b|提亮|亮一点|更亮"):
        color["exposure"] = _bounded(color["exposure"] + 0.25, -4, 4)
        changes.append("Exposure +0.25 EV")
    elif _has(lower, r"\bdarken\b|\bdarker\b|压暗|暗一点|更暗"):
        color["exposure"] = _bounded(color["exposure"] - 0.25, -4, 4)
        changes.append("Exposure −0.25 EV")

    if _has(lower, r"\bwarmer\b|\bwarm\s+up\b|暖一点|更暖|偏暖"):
        color["temperature"] = _bounded(color["temperature"] + 0.12, -1, 1)
        changes.append("Warmer white balance (+0.12)")
    elif _has(lower, r"\bcooler\b|\bcool\s+down\b|冷一点|更冷|偏冷"):
        color["temperature"] = _bounded(color["temperature"] - 0.12, -1, 1)
        changes.append("Cooler white balance (−0.12)")

    if _has(lower, r"smooth(?:ing)?\s+skin|柔肤|磨皮"):
        strengths["skin_smoothing"] = _bounded(max(strengths["skin_smoothing"], 0.22), 0, 1)
        strengths["preserve_texture"] = _bounded(max(strengths["preserve_texture"], 0.92), 0, 1)
        changes.append("Texture-preserving skin smoothing")
    if _has(lower, r"neutral\s+gray|dodge\s+and\s+burn|中性灰|匀肤"):
        strengths["neutral_gray"] = _bounded(max(strengths["neutral_gray"], 0.45), 0, 1)
        changes.append("Neutral-gray local skin evening")
    if _has(lower, r"whiten\s+skin|brighten\s+skin|skin\s+whitening|美白肤色|提亮肤色|显白|冷白皮"):
        strengths["skin_whitening"] = _bounded(max(strengths["skin_whitening"], 0.25 if base.child_safe else 0.55), 0, 1)
        changes.append("ITA-adaptive skin whitening")
    if _has(lower, r"even\s+skin\s+tone|unify\s+skin|肤色统一|匀净肤色|去黄气"):
        strengths["skin_tone_unify"] = _bounded(max(strengths["skin_tone_unify"], 0.50), 0, 1)
        changes.append("Reflectance skin tone unification")
    if _has(lower, r"blemish|祛痘|去瑕疵"):
        strengths["blemish_removal"] = _bounded(max(strengths["blemish_removal"], 0.6), 0, 1)
        changes.append("Automatic small-blemish cleanup (no generative fill)")
    if _has(lower, r"eyeglass(?:es)?\s*glare|glasses\s*reflection|眼镜反光|去反光|镜片反光"):
        strengths["eyeglass_glare_removal"] = _bounded(max(strengths["eyeglass_glare_removal"], 0.65), 0, 1)
        changes.append("Neural eyeglass glare suppression")
    elif _has(lower, r"shine|oil|oily|glare|祛油光|去油光|控油"):
        strengths["shine_removal"] = _bounded(max(strengths["shine_removal"], 0.48), 0, 1)
        changes.append("Specular facial shine attenuation")
    if _has(lower, r"eye\s*bags?|dark\s*circles?|tear\s*trough|去眼袋|淡化眼袋|黑眼圈|泪沟"):
        strengths["eye_bag_removal"] = _bounded(max(strengths["eye_bag_removal"], 0.45), 0, 1)
        changes.append("Under-eye bag & dark-circle reduction")
    if _has(lower, r"wrinkle|crow.?s\s*feet|fine\s*lines?|细纹|干纹|鱼尾纹|眼下纹"):
        strengths["fine_wrinkle_removal"] = _bounded(max(strengths["fine_wrinkle_removal"], 0.42), 0, 1)
        changes.append("Fine crease & under-eye wrinkle softening")
    if _has(lower, r"nasolabial|smile\s*lines?|laugh\s*lines?|法令纹|淡化法令纹|去法令纹"):
        strengths["nasolabial_fold"] = _bounded(max(strengths["nasolabial_fold"], 0.42), 0, 1)
        changes.append("Nasolabial fold softening")
    if _has(lower, r"laugh\s*bracket|marionette|mid.?face\s*lift|括号纹|笑纹|木偶纹|面中嘭润"):
        strengths["smile_line_sculpt"] = _bounded(max(strengths["smile_line_sculpt"], 0.42), 0, 1)
        changes.append("Outer smile-bracket & mid-face sculpting")
    if _has(lower, r"whiten\s+(?:my\s+)?teeth|美白牙齿|牙齿美白"):
        strengths["teeth_whitening"] = _bounded(max(strengths["teeth_whitening"], 0.5), 0, 1)
        changes.append("Conservative teeth whitening")
    if _has(lower, r"outer\s+(?:flyaway|stray)|stray\s+hair|外轮廓碎发|背景飞丝|杂发"):
        settings.facial_details.outer_flyaway_removal = settings.facial_details.outer_flyaway_removal.model_copy(
            update={"enabled": True, "strength": _bounded(max(settings.facial_details.outer_flyaway_removal.strength, 0.55), 0, 1)}
        )
        changes.append("Outer-silhouette stray hair cleanup")
    if _has(lower, r"underarm|armpit|腋下|副乳"):
        strengths["underarm_cleanup"] = _bounded(max(strengths["underarm_cleanup"], 0.50), 0, 1)
        changes.append("Underarm shadow & tone cleanup")
    if _has(lower, r"dewrinkle|garment\s+crease|clothing\s+wrinkle|衣物去褶|衣服褶皱|去褶皱"):
        strengths["clothing_dewrinkle"] = _bounded(max(strengths["clothing_dewrinkle"], 0.42), 0, 1)
        changes.append("Garment mid-frequency crease softening")

    if _has(lower, r"(?:remove|clear|disable)\s+(?:the\s+)?background\s+blur|取消背景虚化"):
        settings.background_blur = 0
        changes.append("Background blur disabled")
    elif _has(lower, r"blur\s+(?:the\s+)?background|背景虚化"):
        settings.background_blur = 0.18 if _has(lower, r"slightly|稍微|一点") else 0.3
        changes.append(f"Optical background blur ({settings.background_blur:.0%})")
    if _has(lower, r"(?:remove|clear)\s+(?:the\s+)?lut|取消\s*lut|去掉\s*lut"):
        settings.lut = None
        changes.append("Creative LUT removed")

    if _has(lower, r"\bdenoise\b|noise\s+reduction|ai\s*降噪|去噪|降噪"):
        settings.restore = settings.restore.model_copy(
            update={"mode": "denoise", "strength": max(settings.restore.strength, 55.0)}
        )
        changes.append("AI high-ISO denoise (55%)")
    elif _has(lower, r"\bdeblur\b|去模糊|运动模糊"):
        settings.restore = settings.restore.model_copy(
            update={"mode": "deblur", "strength": max(settings.restore.strength, 55.0)}
        )
        changes.append("AI motion/focus deblur (55%)")

    if _has(lower, r"face\s+restore|sharpen\s+face|人脸清晰|修复糊脸|五官清晰"):
        settings.restore = settings.restore.model_copy(
            update={
                "face_restore_enabled": True,
                "face_restore_strength": max(settings.restore.face_restore_strength, 55.0),
            }
        )
        changes.append("AI aligned face clarity restoration")

    if _has(lower, r"\brelight\b|fill\s+light|柔光补光|人像补光|面部补光"):
        settings.relight = settings.relight.model_copy(
            update={"preset": "soft_fill", "strength": max(settings.relight.strength, 45.0)}
        )
        changes.append("3D surface-normal soft fill relighting")

    if autopilot is not None and _has(
        lower,
        r"auto\s*(?:pilot|tone|fix|optimize|enhance)|自动调色|智能调色|ai\s*诊断|智能优化|一键优化",
    ):
        color["exposure"] = _bounded(float(autopilot.exposure), -4, 4)
        color["contrast"] = _bounded(float(autopilot.contrast), -1, 1)
        color["highlights"] = _bounded(float(autopilot.highlights), -1, 1)
        color["shadows"] = _bounded(float(autopilot.shadows), -1, 1)
        color["whites"] = _bounded(float(autopilot.whites), -1, 1)
        color["blacks"] = _bounded(float(autopilot.blacks), -1, 1)
        color["temperature"] = _bounded(float(autopilot.temperature), -1, 1)
        color["tint"] = _bounded(float(autopilot.tint), -1, 1)
        changes.append(
            f"AI Auto-Pilot ({autopilot.scene_kind}): EV {color['exposure']:+g}, WB {color['temperature']:+g}"
        )

    # Explicit regex controls for dehaze & hand/neck refinement
    if _has(lower, r"\bdehaze\b|去雾|去灰雾|通透去雾"):
        settings.dehaze = _bounded(max(settings.dehaze, 38.0), -100, 100)
        changes.append("Neural atmospheric dehaze (+38%)")
    if _has(lower, r"hand\s+beautif|neck\s+wrinkle|美手|去颈纹|颈纹|指关节"):
        strengths["hand_beautify"] = _bounded(max(strengths["hand_beautify"], 0.48), 0, 1)
        strengths["neck_wrinkle_removal"] = _bounded(max(strengths["neck_wrinkle_removal"], 0.45), 0, 1)
        changes.append("21-pt HandLandmarker & NAFNet neck/hand crease refinement")

    # --- Tier-3 Bilingual Neural Semantic Edit Intent Router (`pc_intent_router_v1.onnx`) ---
    # Understands colloquial Chinese & English retouching utterances that don't match literal regex tokens
    # while strictly preserving explicit numeric overrides, explicit disables, and child-safe bounds.
    from portrait_craft.retouch.foundation_vision import get_builtin_micro_suite

    nn_probs = get_builtin_micro_suite().predict_edit_intents(prompt)
    if nn_probs is not None:
        th = 0.85
        explicit_exp = bool(
            exposure_match
            or exposure_delta
            or _has(lower, r"\bbrighten\b|\bbrighter\b|提亮|亮一点|更亮|\bdarken\b|\bdarker\b|压暗|暗一点|更暗")
        )
        if not explicit_exp:
            p_up = nn_probs.get("exposure_up", 0.0)
            p_dn = nn_probs.get("exposure_down", 0.0)
            if p_up >= th and p_up > p_dn + 0.15:
                color["exposure"] = _bounded(color["exposure"] + 0.25, -4, 4)
                changes.append("Exposure +0.25 EV (neural intent)")
            elif p_dn >= th and p_dn > p_up + 0.15:
                color["exposure"] = _bounded(color["exposure"] - 0.25, -4, 4)
                changes.append("Exposure −0.25 EV (neural intent)")

        explicit_wb = _has(lower, r"\bwarmer\b|\bwarm\s+up\b|暖一点|更暖|偏暖|\bcooler\b|\bcool\s+down\b|冷一点|更冷|偏冷")
        if not explicit_wb:
            p_w = nn_probs.get("wb_warmer", 0.0)
            p_c = nn_probs.get("wb_cooler", 0.0)
            if p_w >= th and p_w > p_c + 0.15:
                color["temperature"] = _bounded(color["temperature"] + 0.12, -1, 1)
                changes.append("Warmer white balance (+0.12)")
            elif p_c >= th and p_c > p_w + 0.15:
                color["temperature"] = _bounded(color["temperature"] - 0.12, -1, 1)
                changes.append("Cooler white balance (−0.12)")

        if nn_probs.get("skin_smooth", 0.0) >= th and "Texture-preserving skin smoothing" not in changes:
            strengths["skin_smoothing"] = _bounded(max(strengths["skin_smoothing"], 0.22), 0, 1)
            strengths["preserve_texture"] = _bounded(max(strengths["preserve_texture"], 0.92), 0, 1)
            changes.append("Texture-preserving skin smoothing")
        if nn_probs.get("neutral_gray", 0.0) >= th and "Neutral-gray local skin evening" not in changes:
            strengths["neutral_gray"] = _bounded(max(strengths["neutral_gray"], 0.45), 0, 1)
            changes.append("Neutral-gray local skin evening")
        if nn_probs.get("skin_whiten", 0.0) >= th and "ITA-adaptive skin whitening" not in changes:
            strengths["skin_whitening"] = _bounded(
                max(strengths["skin_whitening"], 0.25 if base.child_safe else 0.55), 0, 1
            )
            changes.append("ITA-adaptive skin whitening")
        if nn_probs.get("skin_unify", 0.0) >= th and "Reflectance skin tone unification" not in changes:
            strengths["skin_tone_unify"] = _bounded(max(strengths["skin_tone_unify"], 0.50), 0, 1)
            changes.append("Reflectance skin tone unification")
        if nn_probs.get("blemish_clean", 0.0) >= th and "Automatic small-blemish cleanup (no generative fill)" not in changes:
            strengths["blemish_removal"] = _bounded(max(strengths["blemish_removal"], 0.60), 0, 1)
            changes.append("Automatic small-blemish cleanup (no generative fill)")
        if nn_probs.get("eyeglass_deglare", 0.0) >= th and "Neural eyeglass glare suppression" not in changes:
            strengths["eyeglass_glare_removal"] = _bounded(max(strengths["eyeglass_glare_removal"], 0.65), 0, 1)
            changes.append("Neural eyeglass glare suppression")
        elif nn_probs.get("shine_control", 0.0) >= th and "Specular facial shine attenuation" not in changes:
            strengths["shine_removal"] = _bounded(max(strengths["shine_removal"], 0.48), 0, 1)
            changes.append("Specular facial shine attenuation")
        if nn_probs.get("eye_bag_fatigue", 0.0) >= th and "Under-eye bag & dark-circle reduction" not in changes:
            strengths["eye_bag_removal"] = _bounded(max(strengths["eye_bag_removal"], 0.45), 0, 1)
            changes.append("Under-eye bag & dark-circle reduction")
        if nn_probs.get("fine_wrinkle", 0.0) >= th and "Fine crease & under-eye wrinkle softening" not in changes:
            strengths["fine_wrinkle_removal"] = _bounded(max(strengths["fine_wrinkle_removal"], 0.42), 0, 1)
            changes.append("Fine crease & under-eye wrinkle softening")
        if nn_probs.get("nasolabial_fold", 0.0) >= th and "Nasolabial fold softening" not in changes:
            strengths["nasolabial_fold"] = _bounded(max(strengths["nasolabial_fold"], 0.42), 0, 1)
            changes.append("Nasolabial fold softening")
        if nn_probs.get("teeth_whiten", 0.0) >= th and "Conservative teeth whitening" not in changes:
            strengths["teeth_whitening"] = _bounded(max(strengths["teeth_whitening"], 0.50), 0, 1)
            changes.append("Conservative teeth whitening")
        if nn_probs.get("outer_flyaway", 0.0) >= th and "Outer-silhouette stray hair cleanup" not in changes:
            settings.facial_details.outer_flyaway_removal = settings.facial_details.outer_flyaway_removal.model_copy(
                update={
                    "enabled": True,
                    "strength": _bounded(max(settings.facial_details.outer_flyaway_removal.strength, 0.55), 0, 1),
                }
            )
            changes.append("Outer-silhouette stray hair cleanup")
        if nn_probs.get("clothing_dewrinkle", 0.0) >= th and "Garment mid-frequency crease softening" not in changes:
            strengths["clothing_dewrinkle"] = _bounded(max(strengths["clothing_dewrinkle"], 0.42), 0, 1)
            changes.append("Garment mid-frequency crease softening")
        if (
            nn_probs.get("bg_blur", 0.0) >= th
            and not _has(lower, r"(?:remove|clear|disable)\s+(?:the\s+)?background\s+blur|取消背景虚化")
            and not any("background blur" in c.lower() for c in changes)
        ):
            settings.background_blur = max(settings.background_blur, 0.28)
            changes.append(f"Optical background blur ({settings.background_blur:.0%})")
        if nn_probs.get("denoise", 0.0) >= th and not any("denoise" in c.lower() for c in changes):
            settings.restore = settings.restore.model_copy(
                update={"mode": "denoise", "strength": max(settings.restore.strength, 55.0)}
            )
            changes.append("AI high-ISO denoise (55%)")
        if nn_probs.get("deblur_face_restore", 0.0) >= th and "AI aligned face clarity restoration" not in changes:
            settings.restore = settings.restore.model_copy(
                update={
                    "face_restore_enabled": True,
                    "face_restore_strength": max(settings.restore.face_restore_strength, 55.0),
                }
            )
            changes.append("AI aligned face clarity restoration")
        if nn_probs.get("relight_fill", 0.0) >= th and "3D surface-normal soft fill relighting" not in changes:
            settings.relight = settings.relight.model_copy(
                update={"preset": "soft_fill", "strength": max(settings.relight.strength, 45.0)}
            )
            changes.append("3D surface-normal soft fill relighting")
        if nn_probs.get("dehaze_clarity", 0.0) >= th and "Neural atmospheric dehaze (+38%)" not in changes:
            settings.dehaze = _bounded(max(settings.dehaze, 38.0), -100, 100)
            changes.append("Neural atmospheric dehaze (+38%)")
        if (
            nn_probs.get("hand_neck_refine", 0.0) >= th
            and "21-pt HandLandmarker & NAFNet neck/hand crease refinement" not in changes
        ):
            strengths["hand_beautify"] = _bounded(max(strengths["hand_beautify"], 0.48), 0, 1)
            strengths["neck_wrinkle_removal"] = _bounded(max(strengths["neck_wrinkle_removal"], 0.45), 0, 1)
            changes.append("21-pt HandLandmarker & NAFNet neck/hand crease refinement")
        if (
            autopilot is not None
            and nn_probs.get("autopilot_all", 0.0) >= th
            and not any("AI Auto-Pilot" in c for c in changes)
        ):
            color["exposure"] = _bounded(float(autopilot.exposure), -4, 4)
            color["contrast"] = _bounded(float(autopilot.contrast), -1, 1)
            color["highlights"] = _bounded(float(autopilot.highlights), -1, 1)
            color["shadows"] = _bounded(float(autopilot.shadows), -1, 1)
            color["whites"] = _bounded(float(autopilot.whites), -1, 1)
            color["blacks"] = _bounded(float(autopilot.blacks), -1, 1)
            color["temperature"] = _bounded(float(autopilot.temperature), -1, 1)
            color["tint"] = _bounded(float(autopilot.tint), -1, 1)
            changes.append(
                f"AI Auto-Pilot ({autopilot.scene_kind}): EV {color['exposure']:+g}, WB {color['temperature']:+g}"
            )

    if not changes:
        raise ValueError(
            "No supported edit was recognized. Try exposure, warmth, texture-preserving skin "
            "smoothing, small-blemish cleanup, teeth whitening, background blur, or removing a LUT."
        )
    settings.color = type(settings.color).model_validate(color)
    validated_strengths = RetouchStrengths.model_validate(strengths)
    preset = resolve_preset(
        recipe.preset,
        validated_strengths.model_dump(),
        adjustments=settings,
        face_edits=recipe.face_edits,
    )
    proposal = recipe.model_copy(update={
        "strength_overrides": preset.strengths.model_dump(),
        "adjustments": preset.adjustments,
    })
    return proposal, changes

"""Conservative natural-language edit proposals over the existing non-destructive recipe."""

from __future__ import annotations

import re

from typing import Any

from portrait_craft.core.edit_settings import EditSettings
from portrait_craft.core.models import ExportRecipe, RetouchStrengths
from portrait_craft.core.presets import get_preset, resolve_preset

_UNSUPPORTED_GEOMETRY = re.compile(
    r"bigger\s+eyes|enlarge\s+eyes|slimm?(?:er|ing)?\s+(?:face|nose|body|waist)|"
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

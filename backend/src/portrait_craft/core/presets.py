"""Built-in portrait retouching presets with strict child-safe defaults."""

from __future__ import annotations

import json

from portrait_craft.core.edit_settings import (
    BackdropSettings,
    ColorAdjustments,
    ColorGradingSettings,
    ColorWheelSettings,
    DetailAdjustments,
    EditSettings,
    FacialDetailModule,
    FacialDetailSettings,
    HueBand,
    RelightSettings,
)
from portrait_craft.core.messages import Locale
from portrait_craft.core.models import (
    ArtFrameSettings,
    ComputeMode,
    ExportRecipe,
    FaceEdit,
    FilenameTemplate,
    PresetConfig,
    RetouchStrengths,
    WatermarkSettings,
)

CHILD_SAFE_MAX_SKIN_SMOOTHING = 0.35
CHILD_SAFE_MAX_WRINKLE_SCULPT = 0.45
CHILD_SAFE_MAX_WHITENING = 0.25


def mix_ai_adjustments(preset: PresetConfig) -> PresetConfig:
    """Resolve additive AI controls once at render time. Never bake offsets into stored versions."""
    settings = preset.adjustments
    skin = (settings.ai_skin or 0) / 100
    grade = settings.ai_color
    if not skin and not (grade and grade.strength):
        return preset

    strengths = preset.strengths
    if skin:
        # Leave room for pores and retain explicitly customised face overrides.
        cap = CHILD_SAFE_MAX_SKIN_SMOOTHING if preset.child_safe else 0.60
        targets = {"skin_smoothing": cap, "skin_tone_unify": 0.50, "blemish_removal": 0.80}
        boosts = {}
        for field, target in targets.items():
            value = getattr(strengths, field)
            boosts[field] = value + max(0.0, target - value) * skin
        strengths = strengths.model_copy(update=boosts)

    color = settings.color
    if grade and grade.strength:
        offsets = {}
        for field, amount in grade.model_dump(exclude={"strength"}).items():
            limit = 4.0 if field == "exposure" else 1.0
            value = getattr(color, field) + amount * grade.strength / 100
            offsets[field] = max(-limit, min(limit, value))
        color = color.model_copy(update=offsets)
    return preset.model_copy(update={
        "strengths": strengths,
        "adjustments": settings.model_copy(update={"ai_skin": None, "ai_color": None, "color": color}),
    })


def parse_export_recipe(serialized: str) -> ExportRecipe:
    """Read a legacy recipe or one preset from a desktop preset-library bundle."""
    document = json.loads(serialized)
    if isinstance(document, dict) and document.get("kind") == "portrait-craft.preset-library":
        entries = document.get("presets")
        if document.get("version") != 1 or not isinstance(entries, list) or len(entries) != 1:
            raise ValueError("The CLI accepts a version 1 library containing exactly one preset.")
        entry = entries[0]
        document = entry.get("recipe") if isinstance(entry, dict) else None
    if not isinstance(document, dict):
        raise ValueError("The preset file must contain a recipe object.")
    return ExportRecipe.model_validate(document)


def _detail_pack(
    flyaway_strength: float,
    *,
    outer_enabled: bool = False,
    outer_strength: float = 0.0,
    catchlight_enabled: bool = False,
    catchlight_strength: float = 0.10,
) -> FacialDetailSettings:
    return FacialDetailSettings(
        flyaway_removal=FacialDetailModule(enabled=True, strength=flyaway_strength),
        outer_flyaway_removal=FacialDetailModule(enabled=outer_enabled, strength=outer_strength),
        catchlight=FacialDetailModule(enabled=catchlight_enabled, strength=catchlight_strength),
    )

BUILTIN_PRESETS: dict[str, PresetConfig] = {
    "cool_glow_portrait": PresetConfig(
        name="cool_glow_portrait",
        display_name="Cool Glow Portrait",
        description="清透冷白肤调，提亮面部暗影并净澈背景冷蓝层次，适合室内棚拍与气质写真。",
        strengths=RetouchStrengths(
            skin_smoothing=0.28,
            neutral_gray=0.32,
            skin_whitening=0.25,
            skin_tone_unify=0.34,
            blemish_removal=0.60,
            shine_removal=0.38,
            eye_bag_removal=0.36,
            nasolabial_fold=0.32,
            fine_wrinkle_removal=0.34,
            smile_line_sculpt=0.28,
            under_eye_cleanup=0.26,
            dodge_burn=0.52,
            warmth_shift=0.12,
            highlight_recovery=0.25,
            shadow_lift=0.28,
            preserve_texture=0.96,
        ),
        look="vivid",
        child_safe=False,
        adjustments=EditSettings(
            subject=ColorAdjustments(exposure=0.045, shadows=0.16, highlights=-0.075),
            background=ColorAdjustments(
                hsl={
                    "aqua": HueBand(hue=8, saturation=-0.065, saturation_limit=0.66),
                    "blue": HueBand(hue=5, saturation=-0.025, saturation_limit=0.66),
                },
            ),
            detail=DetailAdjustments(sharpening=0.08, noise_reduction=0.04),
            facial_details=_detail_pack(0.16, outer_enabled=True, outer_strength=0.28),
        ),
    ),
    "vivid_portrait": PresetConfig(
        name="vivid_portrait",
        display_name="Vivid Portrait",
        description="肤色红润通透，背景层次深邃立体，适合外景人像与旅拍客片。",
        strengths=RetouchStrengths(
            skin_smoothing=0.29,
            neutral_gray=0.34,
            skin_whitening=0.25,
            skin_tone_unify=0.34,
            blemish_removal=0.60,
            shine_removal=0.40,
            eye_bag_removal=0.36,
            nasolabial_fold=0.34,
            fine_wrinkle_removal=0.36,
            smile_line_sculpt=0.30,
            under_eye_cleanup=0.26,
            dodge_burn=0.50,
            warmth_shift=0.14,
            highlight_recovery=0.25,
            shadow_lift=0.26,
            preserve_texture=0.96,
        ),
        look="vivid",
        child_safe=False,
        adjustments=EditSettings(facial_details=_detail_pack(0.18, outer_enabled=True, outer_strength=0.28)),
    ),
    "natural_family": PresetConfig(
        name="natural_family",
        display_name="Natural Family",
        description="自然暖调光影，轻柔修饰瑕疵并完整保留真实肤质，适合家庭纪实与亲子合影。",
        strengths=RetouchStrengths(
            skin_smoothing=0.22,
            neutral_gray=0.18,
            skin_whitening=0.14,
            skin_tone_unify=0.22,
            blemish_removal=0.45,
            shine_removal=0.24,
            eye_bag_removal=0.18,
            nasolabial_fold=0.14,
            fine_wrinkle_removal=0.18,
            smile_line_sculpt=0.12,
            under_eye_cleanup=0.22,
            dodge_burn=0.20,
            warmth_shift=0.08,
            highlight_recovery=0.30,
            shadow_lift=0.20,
            preserve_texture=0.90,
            allow_liquify=False,
            allow_face_reshape=False,
        ),
        child_safe=False,
        recommended_compute=ComputeMode.LOCAL,
        adjustments=EditSettings(facial_details=_detail_pack(0.18)),
    ),
    "natural_portrait": PresetConfig(
        name="natural_portrait",
        display_name="Natural Portrait",
        description="原生清透质感，轻度淡化眼周倦容与油光，保留真实毛孔与立体骨相。",
        strengths=RetouchStrengths(
            skin_smoothing=0.18,
            neutral_gray=0.20,
            skin_whitening=0.18,
            skin_tone_unify=0.26,
            blemish_removal=0.48,
            shine_removal=0.26,
            eye_bag_removal=0.24,
            nasolabial_fold=0.18,
            fine_wrinkle_removal=0.22,
            smile_line_sculpt=0.16,
            under_eye_cleanup=0.22,
            dodge_burn=0.22,
            warmth_shift=0.07,
            highlight_recovery=0.28,
            shadow_lift=0.20,
            preserve_texture=0.95,
            allow_liquify=False,
            allow_face_reshape=False,
        ),
        child_safe=False,
        recommended_compute=ComputeMode.LOCAL,
        adjustments=EditSettings(facial_details=_detail_pack(0.16)),
    ),
    "child_safe": PresetConfig(
        name="child_safe",
        display_name="Child Safe",
        description="儿童专属柔护方案：锁定美型液化并严控磨皮美白上限，守护原生肤质与童真神态。",
        strengths=RetouchStrengths(
            skin_smoothing=0.08,
            blemish_removal=0.15,
            under_eye_cleanup=0.08,
            dodge_burn=0.12,
            warmth_shift=0.05,
            highlight_recovery=0.25,
            shadow_lift=0.18,
            preserve_texture=0.95,
            allow_liquify=False,
            allow_face_reshape=False,
        ),
        child_safe=True,
        recommended_compute=ComputeMode.LOCAL,
        adjustments=EditSettings(facial_details=_detail_pack(0.10)),
    ),
    "backlit_warm": PresetConfig(
        name="backlit_warm",
        display_name="Backlit Warm",
        description="针对逆光与夕阳场景优化，柔和压回高光、提亮面部暗部，呈现温润通透肤色。",
        strengths=RetouchStrengths(
            skin_smoothing=0.24,
            neutral_gray=0.24,
            skin_whitening=0.20,
            skin_tone_unify=0.24,
            blemish_removal=0.45,
            shine_removal=0.25,
            eye_bag_removal=0.24,
            nasolabial_fold=0.18,
            fine_wrinkle_removal=0.22,
            smile_line_sculpt=0.16,
            under_eye_cleanup=0.28,
            dodge_burn=0.25,
            warmth_shift=0.18,
            highlight_recovery=0.45,
            shadow_lift=0.42,
            preserve_texture=0.88,
            allow_liquify=False,
            allow_face_reshape=False,
        ),
        child_safe=False,
        recommended_compute=ComputeMode.LOCAL,
        adjustments=EditSettings(facial_details=_detail_pack(0.16)),
    ),
    "studio_portrait": PresetConfig(
        name="studio_portrait",
        display_name="Studio Portrait",
        description="商业棚拍标准精修，均衡融合中性灰磨皮、肤色统一与自然颌线修饰，呈现杂志级质感。",
        strengths=RetouchStrengths(
            skin_smoothing=0.14,
            neutral_gray=0.36,
            skin_whitening=0.46,
            skin_tone_unify=0.58,
            blemish_removal=0.36,
            shine_removal=0.44,
            eyeglass_glare_removal=0.25,
            eye_bag_removal=0.42,
            nasolabial_fold=0.32,
            fine_wrinkle_removal=0.38,
            smile_line_sculpt=0.24,
            neck_wrinkle_removal=0.20,
            under_eye_cleanup=0.32,
            dodge_burn=0.32,
            warmth_shift=0.06,
            highlight_recovery=0.26,
            shadow_lift=0.22,
            preserve_texture=0.97,
            hair_shine=0.14,
            jaw_slim=0.18,
            allow_liquify=False,
            allow_face_reshape=True,
            auto_subject_adaptation=True,
        ),
        child_safe=False,
        recommended_compute=ComputeMode.LOCAL,
        adjustments=EditSettings(
            backdrop=BackdropSettings(cleanup_strength=0.25),
            facial_details=_detail_pack(0.16, outer_enabled=True, outer_strength=0.40),
        ),
    ),
    "commercial_portrait": PresetConfig(
        name="commercial_portrait",
        display_name="Commercial Glamour",
        description="旗舰级商业成片方案：全身肤色统一、高保真中性灰磨皮、精致妆容立体度与柔和脸型流畅修饰。",
        strengths=RetouchStrengths(
            skin_smoothing=0.38,
            neutral_gray=0.46,
            skin_whitening=0.50,
            skin_tone_unify=0.68,
            body_skin_tone=0.88,
            body_skin_smoothing=0.34,
            body_skin_evenness=0.46,
            underarm_cleanup=0.52,
            clothing_dewrinkle=0.36,
            blemish_removal=0.60,
            shine_removal=0.72,
            eyeglass_glare_removal=0.45,
            eye_bag_removal=0.58,
            nasolabial_fold=0.42,
            fine_wrinkle_removal=0.50,
            smile_line_sculpt=0.34,
            double_chin_removal=0.28,
            neck_wrinkle_removal=0.38,
            under_eye_cleanup=0.28,
            dodge_burn=0.30,
            warmth_shift=0.04,
            highlight_recovery=0.16,
            shadow_lift=0.22,
            preserve_texture=0.93,
            eye_white=0.38,
            eyebrow_detail=0.16,
            lip_color=0.34,
            blush=0.18,
            blush_shade="peach",
            aegyo_sal=0.18,
            contour=0.22,
            eye_size=0.18,
            jaw_slim=0.34,
            cheekbone_slim=0.22,
            smooth_face_contour=0.56,
            smile_lift=0.30,
            hair_part_fill=0.30,
            hair_shine=0.20,
            hair_volume=0.14,
            allow_liquify=False,
            allow_face_reshape=True,
            auto_subject_adaptation=True,
        ),
        child_safe=False,
        recommended_compute=ComputeMode.LOCAL,
        adjustments=EditSettings(
            subject=ColorAdjustments(
                exposure=0.08,
                contrast=-0.04,
                highlights=-0.10,
                shadows=0.18,
                temperature=0.025,
                tint=0.02,
                vibrance=0.11,
            ),
            background=ColorAdjustments(
                exposure=-0.08,
                contrast=0.05,
                highlights=-0.22,
                blacks=-0.03,
                vibrance=0.08,
            ),
            backdrop=BackdropSettings(cleanup_strength=0.35),
            relight=RelightSettings(
                preset="soft_fill",
                strength=26.0,
                warmth=8.0,
                shadow_lift=22.0,
                preserve_background=92.0,
            ),
            detail=DetailAdjustments(sharpening=0.10, noise_reduction=0.06, clarity=-0.04),
            facial_details=_detail_pack(
                0.18,
                outer_enabled=True,
                outer_strength=0.62,
                catchlight_enabled=True,
                catchlight_strength=0.48,
            ),
        ),
    ),
    "bridal_luminous": PresetConfig(
        name="bridal_luminous",
        display_name="Bridal Luminous",
        description="婚纱清透大片：柔滑白纱高光防过曝、全身冷白匀净肤色与优雅柔光，适合婚礼跟拍与婚纱棚拍。",
        strengths=RetouchStrengths(
            skin_smoothing=0.32,
            neutral_gray=0.42,
            skin_whitening=0.42,
            skin_tone_unify=0.58,
            body_skin_tone=0.68,
            underarm_cleanup=0.36,
            clothing_dewrinkle=0.28,
            blemish_removal=0.58,
            shine_removal=0.52,
            eye_bag_removal=0.44,
            nasolabial_fold=0.34,
            fine_wrinkle_removal=0.40,
            smile_line_sculpt=0.26,
            neck_wrinkle_removal=0.28,
            under_eye_cleanup=0.28,
            dodge_burn=0.34,
            warmth_shift=0.02,
            highlight_recovery=0.34,
            shadow_lift=0.26,
            preserve_texture=0.95,
            eye_white=0.30,
            lip_color=0.24,
            blush=0.14,
            blush_shade="rose",
            hair_shine=0.18,
            auto_subject_adaptation=True,
        ),
        look="natural",
        child_safe=False,
        recommended_compute=ComputeMode.LOCAL,
        adjustments=EditSettings(
            color=ColorAdjustments(
                exposure=0.08,
                contrast=-0.06,
                highlights=-0.22,
                shadows=0.20,
                whites=0.06,
                temperature=-0.02,
                tint=0.02,
                vibrance=0.06,
            ),
            subject=ColorAdjustments(exposure=0.05, shadows=0.14, highlights=-0.12),
            background=ColorAdjustments(
                highlights=-0.16,
                hsl={
                    "yellow": HueBand(hue=6, saturation=-0.14, lightness=0.06, saturation_limit=0.75),
                    "green": HueBand(hue=10, saturation=-0.16, lightness=0.04, saturation_limit=0.75),
                },
            ),
            relight=RelightSettings(
                preset="soft_fill",
                strength=18.0,
                warmth=4.0,
                shadow_lift=18.0,
                preserve_background=94.0,
            ),
            detail=DetailAdjustments(sharpening=0.08, noise_reduction=0.05, clarity=-0.03),
            facial_details=_detail_pack(0.18, outer_enabled=True, outer_strength=0.42),
        ),
    ),
    "korean_studio": PresetConfig(
        name="korean_studio",
        display_name="Korean Studio Cream",
        description="韩系奶油棚拍：柔嫩水光清透肌理、低饱和奶油背景与温柔水蜜桃妆感，适合室内写真与形象照。",
        strengths=RetouchStrengths(
            skin_smoothing=0.34,
            neutral_gray=0.40,
            skin_whitening=0.44,
            skin_tone_unify=0.56,
            body_skin_tone=0.52,
            blemish_removal=0.58,
            shine_removal=0.48,
            eye_bag_removal=0.46,
            nasolabial_fold=0.34,
            fine_wrinkle_removal=0.38,
            smile_line_sculpt=0.24,
            under_eye_cleanup=0.28,
            dodge_burn=0.26,
            warmth_shift=0.03,
            highlight_recovery=0.22,
            shadow_lift=0.26,
            preserve_texture=0.94,
            eye_white=0.28,
            lip_color=0.28,
            lipstick_shade="peach",
            blush=0.16,
            blush_shade="peach",
            aegyo_sal=0.14,
            dewy_skin_highlight=0.16,
            hair_shine=0.16,
            auto_subject_adaptation=True,
        ),
        look="natural",
        child_safe=False,
        recommended_compute=ComputeMode.LOCAL,
        adjustments=EditSettings(
            color=ColorAdjustments(
                exposure=0.10,
                contrast=-0.08,
                highlights=-0.12,
                shadows=0.22,
                blacks=0.05,
                temperature=0.03,
                tint=0.03,
                vibrance=0.04,
                saturation=-0.04,
            ),
            color_grading=ColorGradingSettings(
                shadows=ColorWheelSettings(hue=34.0, saturation=7.0, luminance=4.0),
                highlights=ColorWheelSettings(hue=28.0, saturation=6.0, luminance=2.0),
                blending=62.0,
            ),
            backdrop=BackdropSettings(cleanup_strength=0.30),
            detail=DetailAdjustments(sharpening=0.06, noise_reduction=0.06, clarity=-0.06),
            facial_details=_detail_pack(0.16, outer_enabled=True, outer_strength=0.38),
        ),
    ),
    "japanese_airy": PresetConfig(
        name="japanese_airy",
        display_name="Japanese Airy",
        description="日系空气感：清澈通透高调光影、青蓝暗部微染与柔和胶片颗粒，适合海边、校园与日常小清新。",
        strengths=RetouchStrengths(
            skin_smoothing=0.20,
            neutral_gray=0.24,
            skin_whitening=0.24,
            skin_tone_unify=0.30,
            blemish_removal=0.46,
            shine_removal=0.30,
            eye_bag_removal=0.26,
            nasolabial_fold=0.20,
            fine_wrinkle_removal=0.22,
            under_eye_cleanup=0.20,
            dodge_burn=0.18,
            warmth_shift=-0.02,
            highlight_recovery=0.28,
            shadow_lift=0.32,
            preserve_texture=0.96,
            lip_color=0.14,
            blush=0.10,
            blush_shade="peach",
        ),
        look="natural",
        child_safe=False,
        recommended_compute=ComputeMode.LOCAL,
        adjustments=EditSettings(
            color=ColorAdjustments(
                exposure=0.16,
                contrast=-0.14,
                highlights=-0.18,
                shadows=0.28,
                blacks=0.10,
                temperature=-0.05,
                tint=0.01,
                vibrance=0.06,
                saturation=-0.08,
                hsl={
                    "aqua": HueBand(hue=-6, saturation=0.12, lightness=0.08, saturation_limit=0.72),
                    "blue": HueBand(hue=-8, saturation=0.08, lightness=0.10, saturation_limit=0.72),
                    "green": HueBand(hue=12, saturation=-0.14, lightness=0.06, saturation_limit=0.70),
                },
            ),
            color_grading=ColorGradingSettings(
                shadows=ColorWheelSettings(hue=205.0, saturation=12.0, luminance=6.0),
                highlights=ColorWheelSettings(hue=44.0, saturation=6.0, luminance=2.0),
                blending=68.0,
            ),
            detail=DetailAdjustments(clarity=-0.08, sharpening=0.06, noise_reduction=0.04, grain=0.08),
            facial_details=_detail_pack(0.14),
        ),
    ),
    "forest_fresh": PresetConfig(
        name="forest_fresh",
        display_name="Forest Fresh",
        description="户外森系质感：把刺眼黄绿植被压为高级青墨绿，隔离树荫杂色反光，让人物肤色在林间依然洁净通透。",
        strengths=RetouchStrengths(
            skin_smoothing=0.24,
            neutral_gray=0.30,
            skin_whitening=0.28,
            skin_tone_unify=0.38,
            blemish_removal=0.52,
            shine_removal=0.36,
            eye_bag_removal=0.30,
            nasolabial_fold=0.24,
            fine_wrinkle_removal=0.26,
            under_eye_cleanup=0.22,
            dodge_burn=0.28,
            warmth_shift=0.06,
            highlight_recovery=0.28,
            shadow_lift=0.26,
            preserve_texture=0.96,
            lip_color=0.18,
            blush=0.10,
            blush_shade="apricot",
        ),
        look="natural",
        child_safe=False,
        recommended_compute=ComputeMode.LOCAL,
        adjustments=EditSettings(
            subject=ColorAdjustments(
                exposure=0.08,
                shadows=0.16,
                temperature=0.04,
                tint=0.05,
                vibrance=0.06,
            ),
            background=ColorAdjustments(
                exposure=-0.06,
                contrast=0.06,
                hsl={
                    "yellow": HueBand(hue=18, saturation=-0.24, lightness=-0.08, saturation_limit=0.75),
                    "green": HueBand(hue=22, saturation=-0.22, lightness=-0.12, saturation_limit=0.75),
                },
            ),
            color_grading=ColorGradingSettings(
                shadows=ColorWheelSettings(hue=168.0, saturation=10.0, luminance=-2.0),
                highlights=ColorWheelSettings(hue=46.0, saturation=8.0, luminance=2.0),
                blending=60.0,
            ),
            vignette_amount=-10.0,
            detail=DetailAdjustments(sharpening=0.09, noise_reduction=0.04),
            facial_details=_detail_pack(0.16),
        ),
    ),
    "film_editorial": PresetConfig(
        name="film_editorial",
        display_name="Film Editorial 400",
        description="复古胶片 Portra 质感：暖金肤色层次、微抬黑位胶片灰、细腻电影颗粒与真实骨相毛孔保留。",
        strengths=RetouchStrengths(
            skin_smoothing=0.18,
            neutral_gray=0.26,
            skin_whitening=0.12,
            skin_tone_unify=0.28,
            blemish_removal=0.46,
            shine_removal=0.34,
            eye_bag_removal=0.26,
            nasolabial_fold=0.18,
            fine_wrinkle_removal=0.20,
            under_eye_cleanup=0.18,
            dodge_burn=0.30,
            warmth_shift=0.10,
            highlight_recovery=0.32,
            shadow_lift=0.20,
            preserve_texture=0.97,
            lip_color=0.16,
        ),
        look="natural",
        child_safe=False,
        recommended_compute=ComputeMode.LOCAL,
        adjustments=EditSettings(
            color=ColorAdjustments(
                exposure=0.04,
                contrast=0.06,
                highlights=-0.18,
                shadows=0.14,
                blacks=0.12,
                temperature=0.09,
                tint=0.03,
                vibrance=0.08,
                saturation=-0.06,
                curve=[0.04, 0.25, 0.51, 0.76, 0.97],
            ),
            color_grading=ColorGradingSettings(
                shadows=ColorWheelSettings(hue=192.0, saturation=10.0, luminance=3.0),
                midtones=ColorWheelSettings(hue=36.0, saturation=8.0, luminance=0.0),
                highlights=ColorWheelSettings(hue=44.0, saturation=14.0, luminance=2.0),
                blending=65.0,
            ),
            vignette_amount=-14.0,
            detail=DetailAdjustments(clarity=0.04, sharpening=0.08, grain=0.15),
            facial_details=_detail_pack(0.14),
        ),
    ),
    "vintage_hk": PresetConfig(
        name="vintage_hk",
        display_name="Vintage HK Cinema",
        description="90 年代港风电影：青绿胶片暗调、琥珀暖光、丝绒明艳唇妆与迷人暗角氛围，适合复古街拍与情绪大片。",
        strengths=RetouchStrengths(
            skin_smoothing=0.24,
            neutral_gray=0.32,
            skin_whitening=0.16,
            skin_tone_unify=0.34,
            blemish_removal=0.52,
            shine_removal=0.40,
            eye_bag_removal=0.32,
            nasolabial_fold=0.24,
            fine_wrinkle_removal=0.28,
            under_eye_cleanup=0.22,
            dodge_burn=0.36,
            warmth_shift=0.08,
            highlight_recovery=0.26,
            shadow_lift=0.18,
            preserve_texture=0.95,
            lip_color=0.36,
            lipstick_shade="brick_red",
            lipstick_finish="matte",
            eyebrow_detail=0.16,
            contour=0.16,
        ),
        look="vivid",
        child_safe=False,
        recommended_compute=ComputeMode.LOCAL,
        adjustments=EditSettings(
            color=ColorAdjustments(
                exposure=-0.02,
                contrast=0.12,
                highlights=-0.20,
                shadows=0.12,
                blacks=0.08,
                temperature=0.08,
                tint=-0.03,
                vibrance=0.10,
                saturation=-0.04,
                hsl={
                    "red": HueBand(hue=-4, saturation=0.16, lightness=-0.04, saturation_limit=0.82),
                    "green": HueBand(hue=16, saturation=0.08, lightness=-0.08, saturation_limit=0.72),
                    "aqua": HueBand(hue=-10, saturation=0.14, lightness=-0.06, saturation_limit=0.72),
                },
            ),
            color_grading=ColorGradingSettings(
                shadows=ColorWheelSettings(hue=162.0, saturation=20.0, luminance=-3.0),
                midtones=ColorWheelSettings(hue=40.0, saturation=8.0, luminance=0.0),
                highlights=ColorWheelSettings(hue=38.0, saturation=16.0, luminance=2.0),
                blending=58.0,
            ),
            vignette_amount=-22.0,
            detail=DetailAdjustments(clarity=-0.04, sharpening=0.07, noise_reduction=0.06, grain=0.18),
            facial_details=_detail_pack(0.16),
        ),
    ),
    "night_neon_portrait": PresetConfig(
        name="night_neon_portrait",
        display_name="Night Neon Portrait",
        description="夜景氛围人像：主动高感降噪与智能柔光面部补亮，压稳街灯高光并强化霓虹冷暖层次，告别夜景发脏发灰。",
        strengths=RetouchStrengths(
            skin_smoothing=0.28,
            neutral_gray=0.36,
            skin_whitening=0.26,
            skin_tone_unify=0.42,
            blemish_removal=0.50,
            shine_removal=0.48,
            eye_bag_removal=0.38,
            nasolabial_fold=0.28,
            fine_wrinkle_removal=0.30,
            under_eye_cleanup=0.26,
            dodge_burn=0.36,
            warmth_shift=0.06,
            highlight_recovery=0.38,
            shadow_lift=0.34,
            preserve_texture=0.94,
            eye_white=0.24,
            lip_color=0.26,
            auto_subject_adaptation=True,
        ),
        look="vivid",
        child_safe=False,
        recommended_compute=ComputeMode.LOCAL,
        adjustments=EditSettings(
            subject=ColorAdjustments(
                exposure=0.14,
                highlights=-0.16,
                shadows=0.26,
                temperature=0.04,
                tint=0.03,
                vibrance=0.08,
            ),
            background=ColorAdjustments(
                exposure=-0.06,
                contrast=0.12,
                highlights=-0.28,
                blacks=-0.06,
                vibrance=0.18,
                hsl={
                    "blue": HueBand(hue=-10, saturation=0.18, lightness=-0.06, saturation_limit=0.80),
                    "aqua": HueBand(hue=-6, saturation=0.16, lightness=0.0, saturation_limit=0.80),
                },
            ),
            color_grading=ColorGradingSettings(
                shadows=ColorWheelSettings(hue=212.0, saturation=16.0, luminance=-4.0),
                highlights=ColorWheelSettings(hue=32.0, saturation=10.0, luminance=0.0),
                blending=54.0,
            ),
            relight=RelightSettings(
                preset="soft_fill",
                strength=30.0,
                warmth=10.0,
                shadow_lift=28.0,
                preserve_background=92.0,
            ),
            vignette_amount=-16.0,
            detail=DetailAdjustments(sharpening=0.09, noise_reduction=0.22),
            facial_details=_detail_pack(0.16),
        ),
    ),
    "monochrome_editorial": PresetConfig(
        name="monochrome_editorial",
        display_name="Monochrome Editorial",
        description="高级质感黑白：雕塑级银盐灰阶层次与柔和暗角，完整保留人物神态、光影骨相与肌肤微纹理。",
        strengths=RetouchStrengths(
            skin_smoothing=0.16,
            neutral_gray=0.28,
            skin_whitening=0.06,
            skin_tone_unify=0.20,
            blemish_removal=0.44,
            shine_removal=0.38,
            eye_bag_removal=0.28,
            nasolabial_fold=0.18,
            fine_wrinkle_removal=0.18,
            under_eye_cleanup=0.18,
            dodge_burn=0.42,
            warmth_shift=0.0,
            highlight_recovery=0.24,
            shadow_lift=0.16,
            preserve_texture=0.98,
        ),
        look="natural",
        child_safe=False,
        recommended_compute=ComputeMode.LOCAL,
        adjustments=EditSettings(
            color=ColorAdjustments(
                exposure=0.04,
                contrast=0.18,
                highlights=-0.10,
                shadows=0.14,
                whites=0.08,
                blacks=-0.06,
                saturation=-1.0,
                curve=[0.02, 0.22, 0.51, 0.78, 0.99],
            ),
            vignette_amount=-18.0,
            detail=DetailAdjustments(clarity=0.12, sharpening=0.12, grain=0.10),
            facial_details=_detail_pack(0.14),
        ),
    ),
}


def list_presets() -> list[PresetConfig]:
    """Return all built-in presets in deterministic order."""
    return [preset.model_copy(deep=True) for preset in BUILTIN_PRESETS.values()]


def get_preset(name: str) -> PresetConfig:
    """Look up a built-in preset by name."""
    preset = BUILTIN_PRESETS.get(name)
    if preset is None:
        valid = ", ".join(BUILTIN_PRESETS)
        raise ValueError(f"Unknown preset '{name}'. Available presets: {valid}")
    return preset.model_copy(deep=True)


def resolve_preset(
    name: str,
    overrides: dict[str, float | bool | str] | None = None,
    *,
    adjustments: EditSettings | None = None,
    face_edits: list[FaceEdit] | None = None,
    export_format: str | None = None,
    export_bit_depth: int | None = None,
    export_color_space: str | None = None,
    preserve_exif: bool | None = None,
    tiff_compression: str | None = None,
    export_quality: int | None = None,
    webp_lossless: bool | None = None,
    export_max_edge: int | None = None,
    create_psd: bool | None = None,
    create_proof: bool | None = None,
    watermark: WatermarkSettings | None = None,
    filename_template: FilenameTemplate | None = None,
    art_frame: ArtFrameSettings | None = None,
    export_before_after: bool | None = None,
    before_after_layout: str | None = None,
    locale: Locale | None = None,
) -> PresetConfig:
    """Resolve a preset with validated overrides while enforcing child-safe invariants."""
    preset = get_preset(name)
    strength_data = preset.strengths.model_dump()

    if overrides:
        unknown_keys = set(overrides) - set(strength_data)
        if unknown_keys:
            raise ValueError(f"Unknown strength override(s): {sorted(unknown_keys)}")
        strength_data.update(overrides)

    strengths = RetouchStrengths.model_validate(strength_data)

    if preset.child_safe:
        if (
            strengths.allow_liquify
            or strengths.allow_face_reshape
            or strengths.allow_body_reshape
        ):
            raise ValueError(
                f"Preset '{preset.name}' is child-safe and forbids liquify or face reshape, "
                "and forbids body reshape."
            )
        if strengths.skin_smoothing > CHILD_SAFE_MAX_SKIN_SMOOTHING:
            raise ValueError(
                f"Preset '{preset.name}' enforces skin_smoothing <= "
                f"{CHILD_SAFE_MAX_SKIN_SMOOTHING}."
            )
        if (
            strengths.fine_wrinkle_removal > CHILD_SAFE_MAX_WRINKLE_SCULPT
            or strengths.smile_line_sculpt > CHILD_SAFE_MAX_WRINKLE_SCULPT
        ):
            raise ValueError(
                f"Preset '{preset.name}' enforces fine_wrinkle_removal and smile_line_sculpt <= "
                f"{CHILD_SAFE_MAX_WRINKLE_SCULPT}."
            )
        if strengths.skin_whitening > CHILD_SAFE_MAX_WHITENING:
            raise ValueError(
                f"Preset '{preset.name}' enforces skin_whitening <= "
                f"{CHILD_SAFE_MAX_WHITENING}."
            )
        if strengths.smooth_face_contour > 0.0:
            strengths = strengths.model_copy(update={"smooth_face_contour": 0.0})

    updates: dict[str, object] = {"strengths": strengths}
    if face_edits is not None:
        indices = [edit.face_index for edit in face_edits]
        if len(indices) != len(set(indices)):
            raise ValueError("Each face_index may have only one local override.")
        if preset.child_safe and any(
            (edit.overrides.skin_smoothing or 0) > CHILD_SAFE_MAX_SKIN_SMOOTHING
            for edit in face_edits
        ):
            raise ValueError(
                f"Preset '{preset.name}' enforces per-face skin_smoothing <= "
                f"{CHILD_SAFE_MAX_SKIN_SMOOTHING}."
            )
        if preset.child_safe and any(
            max(edit.overrides.fine_wrinkle_removal or 0, edit.overrides.smile_line_sculpt or 0)
            > CHILD_SAFE_MAX_WRINKLE_SCULPT
            for edit in face_edits
        ):
            raise ValueError(
                f"Preset '{preset.name}' enforces per-face wrinkle/smile sculpt <= "
                f"{CHILD_SAFE_MAX_WRINKLE_SCULPT}."
            )
        if preset.child_safe and any(
            (edit.overrides.skin_whitening or 0) > CHILD_SAFE_MAX_WHITENING
            for edit in face_edits
        ):
            raise ValueError(
                f"Preset '{preset.name}' enforces per-face skin_whitening <= "
                f"{CHILD_SAFE_MAX_WHITENING}."
            )
        updates["face_edits"] = [edit.model_copy(deep=True) for edit in face_edits]
    if adjustments is not None:
        updates["adjustments"] = adjustments
    if export_format is not None:
        updates["export_format"] = export_format
    if export_bit_depth is not None:
        updates["export_bit_depth"] = export_bit_depth
    if export_color_space is not None:
        updates["export_color_space"] = export_color_space
    if preserve_exif is not None:
        updates["preserve_exif"] = preserve_exif
    if tiff_compression is not None:
        updates["tiff_compression"] = tiff_compression
    if export_quality is not None:
        updates["export_quality"] = export_quality
    if webp_lossless is not None:
        updates["webp_lossless"] = webp_lossless
    if export_max_edge is not None:
        updates["export_max_edge"] = export_max_edge
    if create_psd is not None:
        updates["create_psd"] = create_psd
    if create_proof is not None:
        updates["create_proof"] = create_proof
    if watermark is not None:
        updates["watermark"] = watermark
    if filename_template is not None:
        updates["filename_template"] = filename_template
    if art_frame is not None:
        updates["art_frame"] = art_frame
    if export_before_after is not None:
        updates["export_before_after"] = export_before_after
    if before_after_layout is not None:
        updates["before_after_layout"] = before_after_layout
    if locale is not None:
        updates["locale"] = locale

    return preset.model_copy(update=updates)

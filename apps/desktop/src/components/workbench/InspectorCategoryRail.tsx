import {
  Brush,
  Cpu,
  Crop,
  Layers,
  Shirt,
  SlidersHorizontal,
  Sparkles,
  UserRound,
  Wand2,
} from "lucide-react";
import {
  BODY_RESHAPE_SPECS,
  CLOTHING_RETOUCH_SPECS,
  FACE_RESHAPE_SPECS,
  MAKEUP_STRENGTH_SPECS,
  SKIN_GLOBAL_TONE_SPECS,
  SKIN_WHITENING_SPECS,
  WRINKLE_MAKEUP_SPECS,
} from "../../services/parameterRegistry";
import type { WorkbenchRecipe } from "../../types/api";

export type InspectorCategoryKey =
  | "presets"
  | "portrait"
  | "makeup"
  | "color"
  | "clothing"
  | "local"
  | "crop"
  | "generative";

export interface InspectorCategoryDef {
  key: InspectorCategoryKey;
  shortLabel: string;
  title: string;
  description: string;
}

/**
 * Extensible right-edge vertical category rail configuration.
 * Adding a new top-level editing domain only requires appending one entry here
 * and rendering its corresponding category pane, without disturbing existing categories.
 */
export const INSPECTOR_CATEGORIES: readonly InspectorCategoryDef[] = [
  { key: "presets", shortLabel: "预设", title: "风格预设", description: "V2 叠加预设与个人预设库" },
  { key: "portrait", shortLabel: "人像", title: "人像美化", description: "分人精修、磨皮祛瑕、面部与全身美型" },
  { key: "makeup", shortLabel: "妆容", title: "精致妆容", description: "口红、腮红、眼影、修容与美瞳" },
  { key: "color", shortLabel: "调色", title: "色彩调色", description: "光影曲线、HSL、三色轮、LUT 与 AI 追色" },
  { key: "clothing", shortLabel: "服饰", title: "服饰美化", description: "衣物祛褶、去毛屑与语义蒙版" },
  { key: "local", shortLabel: "局部", title: "局部精修", description: "画笔蒙版、液化、高低频、中性灰与修瑕" },
  { key: "crop", shortLabel: "构图", title: "构图与证件照", description: "裁切拉直、透视校正与 300DPI 证件照排版" },
  { key: "generative", shortLabel: "AI 工具", title: "AI 工具", description: "降噪、肤质优化、调色与局部消除" },
];

function renderCategoryIcon(key: InspectorCategoryKey) {
  switch (key) {
    case "presets":
      return <Layers size={18} aria-hidden="true" />;
    case "portrait":
      return <UserRound size={18} aria-hidden="true" />;
    case "makeup":
      return <Wand2 size={18} aria-hidden="true" />;
    case "color":
      return <SlidersHorizontal size={18} aria-hidden="true" />;
    case "clothing":
      return <Shirt size={18} aria-hidden="true" />;
    case "local":
      return <Brush size={18} aria-hidden="true" />;
    case "crop":
      return <Crop size={18} aria-hidden="true" />;
    case "generative":
      return <Sparkles size={18} aria-hidden="true" />;
  }
}

export function computeCategoryDirtyMap(
  recipe: WorkbenchRecipe,
  presetDefaults: WorkbenchRecipe,
  opts: { activeSlotSummary?: string; showClothingMask?: boolean; generativeActive?: boolean },
): Record<InspectorCategoryKey, boolean> {
  const s = recipe.strength_overrides;
  const ds = presetDefaults.strength_overrides;
  const settings = recipe.adjustments;
  const defaultSettings = presetDefaults.adjustments;

  const diffAny = (specs: ReadonlyArray<{ field: keyof typeof s; step?: number }>) =>
    specs.some(({ field, step }) => {
      const a = Number(s[field] ?? 0);
      const b = Number(ds[field] ?? 0);
      return Math.abs(a - b) > (step ?? 0.01) * 0.45;
    });

  const colorScopeDirty = (key: "color" | "subject" | "background" | "clothing"): boolean => {
    const cur = settings[key];
    const def = defaultSettings[key];
    const numFields = [
      "exposure",
      "contrast",
      "highlights",
      "shadows",
      "whites",
      "blacks",
      "temperature",
      "tint",
      "vibrance",
      "saturation",
      "black_point",
      "white_point",
      "gamma",
    ] as const;
    if (numFields.some((f) => Math.abs((cur[f] ?? 0) - (def[f] ?? 0)) > 0.005)) {
      return true;
    }
    const curveFields = ["curve", "curve_red", "curve_green", "curve_blue"] as const;
    const defaultCurve = [0, 0.25, 0.5, 0.75, 1];
    for (const cf of curveFields) {
      const a = cur[cf] ?? defaultCurve;
      const b = def[cf] ?? defaultCurve;
      if (a.some((v, idx) => Math.abs(v - (b[idx] ?? defaultCurve[idx])) > 0.002)) {
        return true;
      }
    }
    const hues = new Set([...Object.keys(cur.hsl ?? {}), ...Object.keys(def.hsl ?? {})]);
    for (const h of hues) {
      const a = cur.hsl?.[h as keyof typeof cur.hsl];
      const b = def.hsl?.[h as keyof typeof def.hsl];
      if (
        Math.abs((a?.hue ?? 0) - (b?.hue ?? 0)) > 0.01 ||
        Math.abs((a?.saturation ?? 0) - (b?.saturation ?? 0)) > 0.005 ||
        Math.abs((a?.lightness ?? 0) - (b?.lightness ?? 0)) > 0.005 ||
        Math.abs((a?.saturation_limit ?? 1) - (b?.saturation_limit ?? 1)) > 0.005
      ) {
        return true;
      }
    }
    return false;
  };

  const detailDirty =
    Math.abs((settings.detail.clarity ?? 0) - (defaultSettings.detail.clarity ?? 0)) > 0.005 ||
    Math.abs((settings.detail.sharpening ?? 0) - (defaultSettings.detail.sharpening ?? 0)) > 0.005 ||
    Math.abs((settings.detail.noise_reduction ?? 0) - (defaultSettings.detail.noise_reduction ?? 0)) > 0.005 ||
    Math.abs((settings.detail.grain ?? 0) - (defaultSettings.detail.grain ?? 0)) > 0.005;

  const gradingDirty = Boolean(
    settings.color_grading && (
      settings.color_grading.shadows.saturation > 0 ||
      Math.abs(settings.color_grading.shadows.luminance) > 0 ||
      settings.color_grading.midtones.saturation > 0 ||
      Math.abs(settings.color_grading.midtones.luminance) > 0 ||
      settings.color_grading.highlights.saturation > 0 ||
      Math.abs(settings.color_grading.highlights.luminance) > 0 ||
      settings.color_grading.blending !== (defaultSettings.color_grading?.blending ?? 50) ||
      settings.color_grading.balance !== (defaultSettings.color_grading?.balance ?? 0)
    ),
  );

  const calibrationDirty = Boolean(
    settings.camera_calibration &&
      Object.values(settings.camera_calibration).some((v) => Math.abs(v) > 0),
  );

  const defringeDirty = Boolean(
    settings.defringe && (settings.defringe.purple_amount > 0 || settings.defringe.green_amount > 0),
  );

  const relightDirty = Boolean(
    settings.relight && (
      settings.relight.preset !== "none" ||
      settings.relight.strength > 0 ||
      (settings.relight.ambient_dim ?? 0) > 0
    ),
  );

  const backdropDirty = Boolean(
    settings.backdrop && (
      settings.backdrop.cleanup_strength > 0 ||
      (settings.backdrop.edge_extend ?? 0) > 0 ||
      settings.backdrop.replace_mode !== "none"
    ),
  );

  const restoreDirty = Boolean(
    settings.restore && (settings.restore.mode !== "off" || settings.restore.face_restore_enabled),
  );

  const curCrop = settings.framing.crop_box ?? [0, 0, 1, 1];
  const defCrop = defaultSettings.framing.crop_box ?? [0, 0, 1, 1];
  const cropBoxDirty = curCrop.some((v, idx) => Math.abs(v - (defCrop[idx] ?? 0)) > 0.002);

  return {
    presets: Boolean(opts.activeSlotSummary),
    portrait:
      diffAny(SKIN_WHITENING_SPECS) ||
      diffAny(SKIN_GLOBAL_TONE_SPECS) ||
      diffAny(WRINKLE_MAKEUP_SPECS) ||
      diffAny(FACE_RESHAPE_SPECS) ||
      diffAny(BODY_RESHAPE_SPECS) ||
      recipe.face_edits.length > 0,
    makeup: diffAny(MAKEUP_STRENGTH_SPECS),
    clothing: diffAny(CLOTHING_RETOUCH_SPECS) || Boolean(opts.showClothingMask),
    color:
      colorScopeDirty("color") ||
      colorScopeDirty("subject") ||
      colorScopeDirty("background") ||
      colorScopeDirty("clothing") ||
      detailDirty ||
      gradingDirty ||
      calibrationDirty ||
      defringeDirty ||
      relightDirty ||
      backdropDirty ||
      restoreDirty ||
      Math.abs((settings.background_blur ?? 0) - (defaultSettings.background_blur ?? 0)) > 0.005 ||
      Math.abs((settings.dehaze ?? 0) - (defaultSettings.dehaze ?? 0)) > 0.5 ||
      Math.abs((settings.vignette_amount ?? 0) - (defaultSettings.vignette_amount ?? 0)) > 0.5 ||
      Boolean(settings.lut && settings.lut.strength > 0) ||
      Boolean(recipe.color_match?.reference_path?.trim()),
    local:
      settings.local_adjustments.length > 0 ||
      settings.repairs.length > 0 ||
      Object.values(settings.mask_corrections ?? {}).some((strokes) => strokes.length > 0) ||
      (settings.liquify_strokes?.length ?? 0) > 0 ||
      (settings.liquify_freeze_strokes?.length ?? 0) > 0 ||
      (settings.dodge_burn_strokes?.length ?? 0) > 0 ||
      (settings.frequency_separation?.low_strokes?.length ?? 0) > 0 ||
      (settings.frequency_separation?.high_strokes?.length ?? 0) > 0,
    crop:
      settings.framing.aspect_ratio !== defaultSettings.framing.aspect_ratio ||
      settings.framing.rotation !== defaultSettings.framing.rotation ||
      Boolean(settings.framing.flip_horizontal) !== Boolean(defaultSettings.framing.flip_horizontal) ||
      Boolean(settings.framing.flip_vertical) !== Boolean(defaultSettings.framing.flip_vertical) ||
      Math.abs((settings.framing.straighten_angle ?? 0) - (defaultSettings.framing.straighten_angle ?? 0)) > 0.05 ||
      Math.abs((settings.framing.perspective_horizontal ?? 0) - (defaultSettings.framing.perspective_horizontal ?? 0)) > 0.05 ||
      Math.abs((settings.framing.perspective_vertical ?? 0) - (defaultSettings.framing.perspective_vertical ?? 0)) > 0.05 ||
      Math.abs((settings.framing.lens_distortion ?? 0) - (defaultSettings.framing.lens_distortion ?? 0)) > 0.05 ||
      cropBoxDirty,
    generative: Boolean(settings.cleanup_id || opts.generativeActive || settings.ai_color?.strength
      || settings.ai_skin || (settings.restore?.mode === "denoise" && settings.restore.strength)),
  };
}

export interface InspectorCategoryRailProps {
  activeCategory: InspectorCategoryKey;
  dirtyMap: Record<InspectorCategoryKey, boolean>;
  onSelectCategory: (category: InspectorCategoryKey) => void;
  onOpenModelCenter?: () => void;
}

export function InspectorCategoryRail({
  activeCategory,
  dirtyMap,
  onSelectCategory,
  onOpenModelCenter,
}: InspectorCategoryRailProps) {
  return (
    <nav className="atelier-icon-rail" aria-label="精修功能分类栏" role="tablist" aria-orientation="vertical">
      <div className="atelier-icon-rail-top">
        {INSPECTOR_CATEGORIES.map((cat) => {
          const active = activeCategory === cat.key;
          const dirty = dirtyMap[cat.key];
          return (
            <button
              key={cat.key}
              type="button"
              role="tab"
              aria-selected={active}
              aria-label={cat.title}
              title={`${cat.title} · ${cat.description}`}
              className={`atelier-rail-btn ${active ? "is-active" : ""} ${dirty ? "has-changes" : ""}`}
              onClick={() => onSelectCategory(cat.key)}
            >
              <span className="atelier-rail-icon">{renderCategoryIcon(cat.key)}</span>
              <span className="atelier-rail-label">{cat.shortLabel}</span>
              {dirty && <span className="atelier-rail-dot" aria-hidden="true" />}
            </button>
          );
        })}
      </div>

      {onOpenModelCenter && (
        <div className="atelier-icon-rail-bottom">
          <button
            type="button"
            className="atelier-rail-btn is-utility"
            aria-label="AI 模型加速中心"
            title="AI 模型加速中心 · 管理 28 个本地 ONNX 加速模型"
            onClick={onOpenModelCenter}
          >
            <span className="atelier-rail-icon"><Cpu size={17} aria-hidden="true" /></span>
            <span className="atelier-rail-label">模型</span>
          </button>
        </div>
      )}
    </nav>
  );
}

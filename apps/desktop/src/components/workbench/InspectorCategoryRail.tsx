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
      Math.abs((settings.color.exposure ?? 0) - (defaultSettings.color.exposure ?? 0)) > 0.01 ||
      Math.abs((settings.color.contrast ?? 0) - (defaultSettings.color.contrast ?? 0)) > 0.01 ||
      Math.abs((settings.color.temperature ?? 0) - (defaultSettings.color.temperature ?? 0)) > 0.01 ||
      Boolean(settings.lut && settings.lut.strength > 0),
    local:
      settings.local_adjustments.length > 0 ||
      settings.repairs.length > 0 ||
      (settings.liquify_strokes?.length ?? 0) > 0 ||
      (settings.dodge_burn_strokes?.length ?? 0) > 0,
    crop:
      settings.framing.aspect_ratio !== defaultSettings.framing.aspect_ratio ||
      settings.framing.rotation !== defaultSettings.framing.rotation ||
      Math.abs((settings.framing.straighten_angle ?? 0) - (defaultSettings.framing.straighten_angle ?? 0)) > 0.05,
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

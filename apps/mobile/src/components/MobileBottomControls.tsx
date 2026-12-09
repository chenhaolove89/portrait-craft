import React, { useState } from "react";
import {
  Aperture,
  Ban,
  Brush,
  Circle,
  CircleDot,
  Contrast,
  Droplets,
  Eye,
  Feather,
  FileUp,
  Hand,
  Layers,
  Lock,
  Moon,
  Palette,
  Server,
  Sliders,
  Smile,
  Sparkles,
  Sun,
  Thermometer,
  UserCheck,
  Wand2,
} from "lucide-react";
import { relativeTempToKelvin } from "../services/mobileWebgl";
import {
  HUE_BAND_LABELS,
  HUE_BAND_ORDER,
  type HueKey,
  type MobileColorRecipe,
  type MobileComputeSource,
  type MobilePortraitStrengths,
  type MobilePreset,
  type MobileReshapeStrengths,
  type MobileSceneAiSettings,
  type PreviewFaceBox,
} from "../types/mobile";
import { MobileAdvancedAiControls } from "./MobileAdvancedAiControls";
import { PixCakeTickSlider } from "./PixCakeTickSlider";

export type ControlTab = "presets" | "light" | "color" | "portrait" | "reshape_ai";

type LightKey =
  | "exposure"
  | "contrast"
  | "highlights"
  | "shadows"
  | "whites"
  | "blacks"
  | "vignette";

type ColorBaseKey = "temperature" | "tint" | "vibrance" | "saturation";
type HslChannelKey = "hue" | "saturation" | "lightness";

interface MobileBottomControlsProps {
  activeTab: ControlTab;
  onTabChange: (tab: ControlTab) => void;
  presets: readonly MobilePreset[];
  activePresetId: string | null;
  onApplyPreset: (preset: MobilePreset) => void;
  onClearPreset?: () => void;
  onImportXmpClick: () => void;
  recipe: MobileColorRecipe;
  onChangeRecipe: (updater: (prev: MobileColorRecipe) => MobileColorRecipe) => void;
  strengths: MobilePortraitStrengths;
  onChangeStrength: (key: keyof MobilePortraitStrengths, value: number) => void;
  reshape: MobileReshapeStrengths;
  onChangeReshape: (key: keyof MobileReshapeStrengths, value: number) => void;
  sceneAi: MobileSceneAiSettings;
  onChangeSceneAi: (updater: (prev: MobileSceneAiSettings) => MobileSceneAiSettings) => void;
  onResetSection?: (section: "light" | "color" | "portrait" | "reshape" | "scene_ai") => void;
  faceRegions: PreviewFaceBox[];
  selectedFaceIndex: number | null;
  onSelectFace: (faceIndex: number | null) => void;
  onClearSelectedFaceOverrides: () => void;
  onPickColorMatchRef: () => void;
  isUploadingRef: boolean;
  computeSource: MobileComputeSource;
  homeRigConnected: boolean;
  onRequestHomeRigMode: () => void;
}

const LIGHT_ITEMS: ReadonlyArray<{
  key: LightKey;
  label: string;
  shortLabel: string;
  min: number;
  max: number;
  step: number;
  icon: React.ReactNode;
  format: (v: number) => string;
}> = [
  {
    key: "exposure",
    label: "曝光",
    shortLabel: "曝光",
    min: -3,
    max: 3,
    step: 0.05,
    icon: <Sun size={17} />,
    format: (v) => `${v >= 0 ? "+" : ""}${v.toFixed(2)} EV`,
  },
  {
    key: "contrast",
    label: "对比度",
    shortLabel: "对比度",
    min: -1,
    max: 1,
    step: 0.02,
    icon: <Contrast size={17} />,
    format: (v) => `${v > 0 ? "+" : ""}${Math.round(v * 100)}`,
  },
  {
    key: "highlights",
    label: "高光",
    shortLabel: "高光",
    min: -1,
    max: 1,
    step: 0.02,
    icon: <Sparkles size={17} />,
    format: (v) => `${v > 0 ? "+" : ""}${Math.round(v * 100)}`,
  },
  {
    key: "shadows",
    label: "阴影",
    shortLabel: "阴影",
    min: -1,
    max: 1,
    step: 0.02,
    icon: <Moon size={17} />,
    format: (v) => `${v > 0 ? "+" : ""}${Math.round(v * 100)}`,
  },
  {
    key: "whites",
    label: "白场",
    shortLabel: "白场",
    min: -1,
    max: 1,
    step: 0.02,
    icon: <Circle size={17} />,
    format: (v) => `${v > 0 ? "+" : ""}${Math.round(v * 100)}`,
  },
  {
    key: "blacks",
    label: "黑场",
    shortLabel: "黑场",
    min: -1,
    max: 1,
    step: 0.02,
    icon: <CircleDot size={17} />,
    format: (v) => `${v > 0 ? "+" : ""}${Math.round(v * 100)}`,
  },
  {
    key: "vignette",
    label: "暗角",
    shortLabel: "暗角",
    min: -100,
    max: 100,
    step: 1,
    icon: <Aperture size={17} />,
    format: (v) => `${v > 0 ? "+" : ""}${Math.round(v)}`,
  },
];

const COLOR_BASE_ITEMS: ReadonlyArray<{
  key: ColorBaseKey;
  label: string;
  shortLabel: string;
  min: number;
  max: number;
  step: number;
  variant: "default" | "temp" | "tint";
  icon: React.ReactNode;
}> = [
  {
    key: "temperature",
    label: "开尔文色温",
    shortLabel: "色温",
    min: -1,
    max: 1,
    step: 0.01,
    variant: "temp",
    icon: <Thermometer size={17} />,
  },
  {
    key: "tint",
    label: "色调 (绿/品红)",
    shortLabel: "色调",
    min: -1,
    max: 1,
    step: 0.01,
    variant: "tint",
    icon: <Droplets size={17} />,
  },
  {
    key: "vibrance",
    label: "自然饱和度",
    shortLabel: "鲜艳度",
    min: -1,
    max: 1,
    step: 0.02,
    variant: "default",
    icon: <Sparkles size={17} />,
  },
  {
    key: "saturation",
    label: "饱和度",
    shortLabel: "饱和度",
    min: -1,
    max: 1,
    step: 0.02,
    variant: "default",
    icon: <Palette size={17} />,
  },
];

const PORTRAIT_ITEMS: ReadonlyArray<{
  key: keyof MobilePortraitStrengths;
  label: string;
  shortLabel: string;
  perFaceSupported: boolean;
  icon: React.ReactNode;
}> = [
  { key: "skin_smoothing", label: "自然纹理磨皮", shortLabel: "质感磨皮", perFaceSupported: true, icon: <Sparkles size={17} /> },
  { key: "neutral_gray", label: "商业中性灰光影", shortLabel: "中性灰", perFaceSupported: true, icon: <Contrast size={17} /> },
  { key: "blemish_removal", label: "智能祛痘祛斑", shortLabel: "祛痘祛斑", perFaceSupported: true, icon: <Wand2 size={17} /> },
  { key: "skin_whitening", label: "自适应通透美白", shortLabel: "通透美白", perFaceSupported: true, icon: <Sun size={17} /> },
  { key: "eye_bag_removal", label: "淡化眼袋黑眼圈", shortLabel: "祛眼袋", perFaceSupported: true, icon: <Eye size={17} /> },
  { key: "nasolabial_fold", label: "柔化法令纹", shortLabel: "法令纹", perFaceSupported: true, icon: <Feather size={17} /> },
  { key: "teeth_whitening", label: "自然牙齿美白", shortLabel: "亮白牙齿", perFaceSupported: true, icon: <Smile size={17} /> },
  { key: "lip_wrinkle_smooth", label: "淡化干裂唇纹", shortLabel: "淡唇纹", perFaceSupported: true, icon: <Droplets size={17} /> },
  { key: "white_hair_darken", label: "白发自然转黑", shortLabel: "白发转黑", perFaceSupported: true, icon: <Brush size={17} /> },
  { key: "hand_beautify", label: "手部与指关节美肤", shortLabel: "美手", perFaceSupported: true, icon: <Hand size={17} /> },
  { key: "backdrop_edge_extend", label: "影棚背景穿帮延展", shortLabel: "背景延展", perFaceSupported: false, icon: <Layers size={17} /> },
];

export const MobileBottomControls: React.FC<MobileBottomControlsProps> = ({
  activeTab,
  onTabChange,
  presets,
  activePresetId,
  onApplyPreset,
  onClearPreset,
  onImportXmpClick,
  recipe,
  onChangeRecipe,
  strengths,
  onChangeStrength,
  reshape,
  onChangeReshape,
  sceneAi,
  onChangeSceneAi,
  onResetSection,
  faceRegions,
  selectedFaceIndex,
  onSelectFace,
  onClearSelectedFaceOverrides,
  onPickColorMatchRef,
  isUploadingRef,
  computeSource,
  homeRigConnected,
  onRequestHomeRigMode,
}) => {
  const [activeLightKey, setActiveLightKey] = useState<LightKey>("exposure");
  const [colorMode, setColorMode] = useState<"basic" | "hsl">("basic");
  const [activeColorBaseKey, setActiveColorBaseKey] = useState<ColorBaseKey>("temperature");
  const [selectedHue, setSelectedHue] = useState<HueKey>("orange");
  const [hslChannel, setHslChannel] = useState<HslChannelKey>("hue");
  const [activePortraitKey, setActivePortraitKey] =
    useState<keyof MobilePortraitStrengths>("skin_smoothing");

  const setColorField = <K extends keyof Omit<MobileColorRecipe, "hsl">>(
    key: K,
    val: MobileColorRecipe[K],
  ) => {
    onChangeRecipe((prev) => ({ ...prev, [key]: val }));
  };

  const setHslField = (field: HslChannelKey, val: number) => {
    onChangeRecipe((prev) => ({
      ...prev,
      hsl: {
        ...prev.hsl,
        [selectedHue]: {
          ...prev.hsl[selectedHue],
          [field]: val,
        },
      },
    }));
  };

  const activeLightDef =
    LIGHT_ITEMS.find((item) => item.key === activeLightKey) ?? LIGHT_ITEMS[0];
  const activeColorDef =
    COLOR_BASE_ITEMS.find((item) => item.key === activeColorBaseKey) ?? COLOR_BASE_ITEMS[0];

  const visiblePortraitItems = PORTRAIT_ITEMS.filter(
    (item) => selectedFaceIndex === null || item.perFaceSupported,
  );
  const activePortraitDef =
    visiblePortraitItems.find((item) => item.key === activePortraitKey) ??
    visiblePortraitItems[0];

  const activeBand = recipe.hsl[selectedHue];
  const kelvin = relativeTempToKelvin(recipe.temperature);

  const hasLightEdits = LIGHT_ITEMS.some((i) => Math.abs(recipe[i.key]) > 1e-4);
  const hasColorEdits =
    COLOR_BASE_ITEMS.some((i) => Math.abs(recipe[i.key]) > 1e-4) ||
    HUE_BAND_ORDER.some((k) => {
      const b = recipe.hsl[k];
      return Math.abs(b.hue) > 1e-4 || Math.abs(b.saturation) > 1e-4 || Math.abs(b.lightness) > 1e-4;
    });
  const hasPortraitEdits = PORTRAIT_ITEMS.some((i) => strengths[i.key] > 1e-4);
  const hasReshapeAiEdits =
    Object.values(reshape).some((v) => Math.abs(v) > 1e-4) ||
    (sceneAi.relightPreset !== "none" && sceneAi.relightStrength > 0) ||
    Boolean(sceneAi.colorMatchRefPath);

  const renderFaceSelectorBar = () => {
    if (faceRegions.length === 0) return null;
    return (
      <div className="pc-face-bar" role="tablist" aria-label="多人分脸选择">
        <button
          type="button"
          className={`pc-choice-pill ${selectedFaceIndex === null ? "is-active" : ""}`}
          onClick={() => onSelectFace(null)}
        >
          <UserCheck size={12} />
          <span>全员统修</span>
        </button>
        {faceRegions.map((face) => (
          <button
            key={face.face_index}
            type="button"
            className={`pc-choice-pill ${selectedFaceIndex === face.face_index ? "is-active" : ""}`}
            onClick={() => onSelectFace(face.face_index)}
          >
            <span>脸 #{face.face_index + 1}</span>
          </button>
        ))}
        {selectedFaceIndex !== null && (
          <button
            type="button"
            className="pc-link-danger"
            onClick={onClearSelectedFaceOverrides}
          >
            清空单脸
          </button>
        )}
      </div>
    );
  };

  return (
    <section className="pc-drawer" aria-label="调色与精修控制面板">
      <div className="pc-drawer-body">
        {activeTab === "presets" && (
          <div className="pc-pixcake-panel">
            <div className="pc-preset-toolbar">
              <span className="pc-panel-title">商业风格预设</span>
              <button type="button" className="pc-chip-btn" onClick={onImportXmpClick}>
                <FileUp size={13} />
                <span>导入 .xmp</span>
              </button>
            </div>
            <div className="pc-preset-strip">
              <button
                type="button"
                className={`pc-preset-card is-origin ${activePresetId === null ? "is-selected" : ""}`}
                onClick={() => onClearPreset?.()}
              >
                <span className="pc-preset-cover pc-preset-cover-origin">
                  <Ban size={18} />
                </span>
                <span className="pc-preset-name">原图</span>
              </button>
              {presets.map((preset) => {
                const selected = preset.id === activePresetId;
                return (
                  <button
                    key={preset.id}
                    type="button"
                    className={`pc-preset-card ${selected ? "is-selected" : ""}`}
                    onClick={() => onApplyPreset(preset)}
                  >
                    <span className="pc-preset-cover" style={{ background: preset.accent }}>
                      <span className="pc-preset-badge">{preset.badge}</span>
                    </span>
                    <span className="pc-preset-name">{preset.name}</span>
                  </button>
                );
              })}
            </div>
          </div>
        )}

        {activeTab === "light" && (
          <div className="pc-pixcake-panel">
            <div className="pc-pixcake-stack">
              <PixCakeTickSlider
                label={activeLightDef.label}
                value={recipe[activeLightDef.key]}
                min={activeLightDef.min}
                max={activeLightDef.max}
                step={activeLightDef.step}
                defaultValue={0}
                displayValue={activeLightDef.format(recipe[activeLightDef.key])}
                onChange={(v) => setColorField(activeLightDef.key, v)}
                sectionResetLabel={hasLightEdits && onResetSection ? "重置光影" : undefined}
                onResetSection={onResetSection ? () => onResetSection("light") : undefined}
              />
              <div className="pc-feature-strip" role="tablist" aria-label="光影参数选择">
                {LIGHT_ITEMS.map((item) => {
                  const isSelected = item.key === activeLightDef.key;
                  const isMod = Math.abs(recipe[item.key]) > 1e-4;
                  return (
                    <button
                      key={item.key}
                      type="button"
                      role="tab"
                      aria-selected={isSelected}
                      className={`pc-feature-item ${isSelected ? "is-selected" : ""} ${isMod ? "is-modified" : ""}`}
                      onClick={() => setActiveLightKey(item.key)}
                      onDoubleClick={() => setColorField(item.key, 0)}
                    >
                      <span className="pc-feature-circle">
                        {item.icon}
                        {isMod && <span className="pc-mod-dot" aria-hidden="true" />}
                      </span>
                      <span className="pc-feature-name">{item.shortLabel}</span>
                    </button>
                  );
                })}
              </div>
            </div>
          </div>
        )}

        {activeTab === "color" && (
          <div className="pc-pixcake-panel">
            <div className="pc-subtabs" role="tablist" aria-label="色彩调节子分组">
              <button
                type="button"
                role="tab"
                aria-selected={colorMode === "basic"}
                className={`pc-subtab ${colorMode === "basic" ? "is-active" : ""}`}
                onClick={() => setColorMode("basic")}
              >
                <Thermometer size={13} />
                <span>白平衡·饱和</span>
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={colorMode === "hsl"}
                className={`pc-subtab ${colorMode === "hsl" ? "is-active" : ""}`}
                onClick={() => setColorMode("hsl")}
              >
                <Palette size={13} />
                <span>8 色 HSL</span>
              </button>
            </div>

            {colorMode === "basic" ? (
              <div className="pc-pixcake-stack">
                <PixCakeTickSlider
                  label={activeColorDef.label}
                  value={recipe[activeColorDef.key]}
                  min={activeColorDef.min}
                  max={activeColorDef.max}
                  step={activeColorDef.step}
                  defaultValue={0}
                  trackVariant={activeColorDef.variant}
                  displayValue={
                    activeColorDef.key === "temperature"
                      ? `${kelvin} K`
                      : `${recipe[activeColorDef.key] > 0 ? "+" : ""}${Math.round(recipe[activeColorDef.key] * 100)}`
                  }
                  onChange={(v) => setColorField(activeColorDef.key, v)}
                  sectionResetLabel={hasColorEdits && onResetSection ? "重置色彩" : undefined}
                  onResetSection={onResetSection ? () => onResetSection("color") : undefined}
                />
                <div className="pc-feature-strip" role="tablist" aria-label="基础色彩参数">
                  {COLOR_BASE_ITEMS.map((item) => {
                    const isSelected = item.key === activeColorDef.key;
                    const isMod = Math.abs(recipe[item.key]) > 1e-4;
                    return (
                      <button
                        key={item.key}
                        type="button"
                        role="tab"
                        aria-selected={isSelected}
                        className={`pc-feature-item ${isSelected ? "is-selected" : ""} ${isMod ? "is-modified" : ""}`}
                        onClick={() => setActiveColorBaseKey(item.key)}
                        onDoubleClick={() => setColorField(item.key, 0)}
                      >
                        <span className="pc-feature-circle">
                          {item.icon}
                          {isMod && <span className="pc-mod-dot" aria-hidden="true" />}
                        </span>
                        <span className="pc-feature-name">{item.shortLabel}</span>
                      </button>
                    );
                  })}
                </div>
              </div>
            ) : (
              <div className="pc-pixcake-stack">
                <PixCakeTickSlider
                  label={`${HUE_BAND_LABELS[selectedHue].label} · ${hslChannel === "hue" ? "色相" : hslChannel === "saturation" ? "饱和度" : "明度"}`}
                  value={activeBand[hslChannel]}
                  min={hslChannel === "hue" ? -45 : -1}
                  max={hslChannel === "hue" ? 45 : 1}
                  step={hslChannel === "hue" ? 1 : 0.02}
                  defaultValue={0}
                  displayValue={
                    hslChannel === "hue"
                      ? `${activeBand.hue > 0 ? "+" : ""}${Math.round(activeBand.hue)}°`
                      : `${activeBand[hslChannel] > 0 ? "+" : ""}${Math.round(activeBand[hslChannel] * 100)}`
                  }
                  onChange={(v) => setHslField(hslChannel, v)}
                  sectionResetLabel={hasColorEdits && onResetSection ? "重置色彩" : undefined}
                  onResetSection={onResetSection ? () => onResetSection("color") : undefined}
                />

                <div className="pc-hsl-controls-row">
                  <div className="pc-inline-pill-toggle">
                    <button
                      type="button"
                      className={hslChannel === "hue" ? "is-active" : ""}
                      onClick={() => setHslChannel("hue")}
                    >
                      色相
                    </button>
                    <button
                      type="button"
                      className={hslChannel === "saturation" ? "is-active" : ""}
                      onClick={() => setHslChannel("saturation")}
                    >
                      饱和
                    </button>
                    <button
                      type="button"
                      className={hslChannel === "lightness" ? "is-active" : ""}
                      onClick={() => setHslChannel("lightness")}
                    >
                      明度
                    </button>
                  </div>

                  <div className="pc-hsl-swatches" role="tablist" aria-label="8色HSL选择">
                    {HUE_BAND_ORDER.map((bandKey) => {
                      const meta = HUE_BAND_LABELS[bandKey];
                      const active = bandKey === selectedHue;
                      const b = recipe.hsl[bandKey];
                      const bandMod =
                        Math.abs(b.hue) > 1e-4 ||
                        Math.abs(b.saturation) > 1e-4 ||
                        Math.abs(b.lightness) > 1e-4;
                      return (
                        <button
                          key={bandKey}
                          type="button"
                          role="tab"
                          aria-selected={active}
                          aria-label={`${meta.label}色`}
                          className={`pc-hsl-orb ${active ? "is-active" : ""}`}
                          onClick={() => setSelectedHue(bandKey)}
                        >
                          <span className="pc-hsl-orb-dot" style={{ background: meta.swatch }} />
                          {bandMod && <span className="pc-mod-dot" aria-hidden="true" />}
                        </button>
                      );
                    })}
                  </div>
                </div>
              </div>
            )}
          </div>
        )}

        {activeTab === "portrait" && (
          <div className="pc-pixcake-panel">
            {computeSource !== "home_rig" && (
              <div className="pc-compact-rig-bar">
                <span className="pc-compact-rig-copy">
                  {homeRigConnected ? <Server size={13} /> : <Lock size={13} />}
                  <span>
                    {homeRigConnected
                      ? "离线预调中 · 切家庭电脑显卡出满血商业磨皮"
                      : "重型 AI 精修需连接家里电脑，可先预调参数"}
                  </span>
                </span>
                <button
                  type="button"
                  className="pc-compact-rig-btn"
                  onClick={onRequestHomeRigMode}
                >
                  {homeRigConnected ? "启用电脑" : "配对"}
                </button>
              </div>
            )}

            {renderFaceSelectorBar()}

            <div className="pc-pixcake-stack">
              <PixCakeTickSlider
                label={
                  selectedFaceIndex !== null
                    ? `脸#${selectedFaceIndex + 1} · ${activePortraitDef.label}`
                    : activePortraitDef.label
                }
                value={strengths[activePortraitDef.key]}
                min={0}
                max={1}
                step={0.02}
                defaultValue={0}
                displayValue={`${Math.round(strengths[activePortraitDef.key] * 100)}%`}
                onChange={(v) => onChangeStrength(activePortraitDef.key, v)}
                sectionResetLabel={hasPortraitEdits && onResetSection ? "重置美颜" : undefined}
                onResetSection={onResetSection ? () => onResetSection("portrait") : undefined}
              />

              <div className="pc-feature-strip" role="tablist" aria-label="人像精修项目">
                {visiblePortraitItems.map((item) => {
                  const isSelected = item.key === activePortraitDef.key;
                  const isMod = strengths[item.key] > 1e-4;
                  return (
                    <button
                      key={item.key}
                      type="button"
                      role="tab"
                      aria-selected={isSelected}
                      className={`pc-feature-item ${isSelected ? "is-selected" : ""} ${isMod ? "is-modified" : ""}`}
                      onClick={() => setActivePortraitKey(item.key)}
                      onDoubleClick={() => onChangeStrength(item.key, 0)}
                    >
                      <span className="pc-feature-circle">
                        {item.icon}
                        {isMod && <span className="pc-mod-dot" aria-hidden="true" />}
                      </span>
                      <span className="pc-feature-name">{item.shortLabel}</span>
                    </button>
                  );
                })}
              </div>
            </div>
          </div>
        )}

        {activeTab === "reshape_ai" && (
          <>
            {renderFaceSelectorBar()}
            <MobileAdvancedAiControls
              computeSource={computeSource}
              homeRigConnected={homeRigConnected}
              onRequestHomeRigMode={onRequestHomeRigMode}
              selectedFaceIndex={selectedFaceIndex}
              reshape={reshape}
              onChangeReshape={onChangeReshape}
              sceneAi={sceneAi}
              onChangeSceneAi={onChangeSceneAi}
              onResetReshape={onResetSection ? () => onResetSection("reshape") : undefined}
              onResetSceneAi={onResetSection ? () => onResetSection("scene_ai") : undefined}
              onPickColorMatchRef={onPickColorMatchRef}
              isUploadingRef={isUploadingRef}
            />
          </>
        )}
      </div>

      <nav className="pc-tabbar pc-tabbar-5" aria-label="主工具栏">
        <button
          type="button"
          className={`pc-tab ${activeTab === "presets" ? "is-active" : ""}`}
          onClick={() => onTabChange("presets")}
        >
          <Sliders size={17} />
          <span>预设</span>
          {activePresetId && <span className="pc-tab-dot" />}
        </button>
        <button
          type="button"
          className={`pc-tab ${activeTab === "light" ? "is-active" : ""}`}
          onClick={() => onTabChange("light")}
        >
          <Sun size={17} />
          <span>光影</span>
          {hasLightEdits && <span className="pc-tab-dot" />}
        </button>
        <button
          type="button"
          className={`pc-tab ${activeTab === "color" ? "is-active" : ""}`}
          onClick={() => onTabChange("color")}
        >
          <Palette size={17} />
          <span>色彩</span>
          {hasColorEdits && <span className="pc-tab-dot" />}
        </button>
        <button
          type="button"
          className={`pc-tab ${activeTab === "portrait" ? "is-active" : ""}`}
          onClick={() => onTabChange("portrait")}
        >
          <Sparkles size={17} />
          <span>美颜</span>
          {(hasPortraitEdits || computeSource === "home_rig") && <span className="pc-tab-dot" />}
        </button>
        <button
          type="button"
          className={`pc-tab ${activeTab === "reshape_ai" ? "is-active" : ""}`}
          onClick={() => onTabChange("reshape_ai")}
        >
          <Wand2 size={17} />
          <span>美型·光效</span>
          {hasReshapeAiEdits && <span className="pc-tab-dot" />}
        </button>
      </nav>
    </section>
  );
};

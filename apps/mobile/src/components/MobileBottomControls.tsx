import React, { useState } from "react";
import {
  FileUp,
  Lock,
  Palette,
  Server,
  Sliders,
  Sparkles,
  Sun,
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

export type ControlTab = "presets" | "light" | "color" | "portrait" | "reshape_ai";

interface MobileBottomControlsProps {
  activeTab: ControlTab;
  onTabChange: (tab: ControlTab) => void;
  presets: readonly MobilePreset[];
  activePresetId: string | null;
  onApplyPreset: (preset: MobilePreset) => void;
  onImportXmpClick: () => void;
  recipe: MobileColorRecipe;
  onChangeRecipe: (updater: (prev: MobileColorRecipe) => MobileColorRecipe) => void;
  strengths: MobilePortraitStrengths;
  onChangeStrength: (key: keyof MobilePortraitStrengths, value: number) => void;
  reshape: MobileReshapeStrengths;
  onChangeReshape: (key: keyof MobileReshapeStrengths, value: number) => void;
  sceneAi: MobileSceneAiSettings;
  onChangeSceneAi: (updater: (prev: MobileSceneAiSettings) => MobileSceneAiSettings) => void;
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

interface SliderRowProps {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  defaultValue?: number;
  displayValue: string;
  trackClass?: string;
  onChange: (next: number) => void;
}

const SliderRow: React.FC<SliderRowProps> = ({
  label,
  value,
  min,
  max,
  step,
  defaultValue = 0,
  displayValue,
  trackClass,
  onChange,
}) => (
  <label className="pc-slider-row">
    <div className="pc-slider-header">
      <span
        className="pc-slider-label"
        onDoubleClick={() => onChange(defaultValue)}
        title="双击恢复默认"
      >
        {label}
      </span>
      <span className="pc-slider-val">{displayValue}</span>
    </div>
    <input
      type="range"
      className={`pc-range ${trackClass ?? ""}`}
      min={min}
      max={max}
      step={step}
      value={value}
      onChange={(e) => onChange(Number(e.target.value))}
    />
  </label>
);

const PORTRAIT_SLIDER_DEFS: ReadonlyArray<{
  key: keyof MobilePortraitStrengths;
  label: string;
  perFaceSupported: boolean;
}> = [
  { key: "skin_smoothing", label: "自然纹理磨皮", perFaceSupported: true },
  { key: "neutral_gray", label: "商业中性灰光影", perFaceSupported: true },
  { key: "blemish_removal", label: "智能祛痘祛斑", perFaceSupported: true },
  { key: "skin_whitening", label: "自适应通透美白", perFaceSupported: true },
  { key: "eye_bag_removal", label: "淡化眼袋黑眼圈", perFaceSupported: true },
  { key: "nasolabial_fold", label: "柔化法令纹", perFaceSupported: true },
  { key: "teeth_whitening", label: "自然牙齿美白", perFaceSupported: true },
  { key: "lip_wrinkle_smooth", label: "淡化干裂唇纹", perFaceSupported: true },
  { key: "white_hair_darken", label: "白发自然转黑", perFaceSupported: true },
  { key: "hand_beautify", label: "手部与指关节美肤", perFaceSupported: true },
  { key: "backdrop_edge_extend", label: "影棚背景穿帮延展", perFaceSupported: false },
];

export const MobileBottomControls: React.FC<MobileBottomControlsProps> = ({
  activeTab,
  onTabChange,
  presets,
  activePresetId,
  onApplyPreset,
  onImportXmpClick,
  recipe,
  onChangeRecipe,
  strengths,
  onChangeStrength,
  reshape,
  onChangeReshape,
  sceneAi,
  onChangeSceneAi,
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
  const [selectedHue, setSelectedHue] = useState<HueKey>("orange");

  const setColorField = <K extends keyof Omit<MobileColorRecipe, "hsl">>(
    key: K,
    val: MobileColorRecipe[K],
  ) => {
    onChangeRecipe((prev) => ({ ...prev, [key]: val }));
  };

  const setHslField = (field: "hue" | "saturation" | "lightness", val: number) => {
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

  const activeBand = recipe.hsl[selectedHue];
  const kelvin = relativeTempToKelvin(recipe.temperature);

  const renderFaceSelectorBar = () => {
    if (faceRegions.length === 0) return null;
    return (
      <div className="pc-face-bar" role="tablist" aria-label="多人分脸选择">
        <button
          type="button"
          className={`pc-hue-pill ${selectedFaceIndex === null ? "is-active" : ""}`}
          onClick={() => onSelectFace(null)}
        >
          <UserCheck size={12} />
          <span>全员统修</span>
        </button>
        {faceRegions.map((face) => (
          <button
            key={face.face_index}
            type="button"
            className={`pc-hue-pill ${selectedFaceIndex === face.face_index ? "is-active" : ""}`}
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
          <div className="pc-preset-panel">
            <div className="pc-preset-toolbar">
              <span className="pc-panel-title">风格预设</span>
              <button type="button" className="pc-chip-btn" onClick={onImportXmpClick}>
                <FileUp size={14} />
                <span>导入 .xmp</span>
              </button>
            </div>
            <div className="pc-preset-strip">
              {presets.map((preset) => {
                const selected = preset.id === activePresetId;
                return (
                  <button
                    key={preset.id}
                    type="button"
                    className={`pc-preset-card ${selected ? "is-selected" : ""}`}
                    onClick={() => onApplyPreset(preset)}
                  >
                    <span className="pc-preset-swatch" style={{ background: preset.accent }} />
                    <span className="pc-preset-name">{preset.name}</span>
                    <span className="pc-preset-badge">{preset.badge}</span>
                  </button>
                );
              })}
            </div>
          </div>
        )}

        {activeTab === "light" && (
          <div className="pc-slider-list">
            <SliderRow
              label="曝光"
              value={recipe.exposure}
              min={-3}
              max={3}
              step={0.05}
              displayValue={`${recipe.exposure >= 0 ? "+" : ""}${recipe.exposure.toFixed(2)} EV`}
              onChange={(v) => setColorField("exposure", v)}
            />
            <SliderRow
              label="对比度"
              value={recipe.contrast}
              min={-1}
              max={1}
              step={0.02}
              displayValue={`${Math.round(recipe.contrast * 100)}`}
              onChange={(v) => setColorField("contrast", v)}
            />
            <SliderRow
              label="高光"
              value={recipe.highlights}
              min={-1}
              max={1}
              step={0.02}
              displayValue={`${Math.round(recipe.highlights * 100)}`}
              onChange={(v) => setColorField("highlights", v)}
            />
            <SliderRow
              label="阴影"
              value={recipe.shadows}
              min={-1}
              max={1}
              step={0.02}
              displayValue={`${Math.round(recipe.shadows * 100)}`}
              onChange={(v) => setColorField("shadows", v)}
            />
            <SliderRow
              label="白场"
              value={recipe.whites}
              min={-1}
              max={1}
              step={0.02}
              displayValue={`${Math.round(recipe.whites * 100)}`}
              onChange={(v) => setColorField("whites", v)}
            />
            <SliderRow
              label="黑场"
              value={recipe.blacks}
              min={-1}
              max={1}
              step={0.02}
              displayValue={`${Math.round(recipe.blacks * 100)}`}
              onChange={(v) => setColorField("blacks", v)}
            />
            <SliderRow
              label="暗角"
              value={recipe.vignette}
              min={-100}
              max={100}
              step={1}
              displayValue={`${Math.round(recipe.vignette)}`}
              onChange={(v) => setColorField("vignette", v)}
            />
          </div>
        )}

        {activeTab === "color" && (
          <div className="pc-slider-list">
            <SliderRow
              label="开尔文色温"
              value={recipe.temperature}
              min={-1}
              max={1}
              step={0.01}
              displayValue={`${kelvin} K`}
              trackClass="pc-range-temp"
              onChange={(v) => setColorField("temperature", v)}
            />
            <SliderRow
              label="色调 (绿/品红)"
              value={recipe.tint}
              min={-1}
              max={1}
              step={0.01}
              displayValue={`${Math.round(recipe.tint * 100)}`}
              trackClass="pc-range-tint"
              onChange={(v) => setColorField("tint", v)}
            />
            <SliderRow
              label="自然饱和度"
              value={recipe.vibrance}
              min={-1}
              max={1}
              step={0.02}
              displayValue={`${Math.round(recipe.vibrance * 100)}`}
              onChange={(v) => setColorField("vibrance", v)}
            />
            <SliderRow
              label="饱和度"
              value={recipe.saturation}
              min={-1}
              max={1}
              step={0.02}
              displayValue={`${Math.round(recipe.saturation * 100)}`}
              onChange={(v) => setColorField("saturation", v)}
            />

            <div className="pc-hsl-block">
              <div className="pc-hsl-pills" role="tablist" aria-label="8色HSL选择">
                {HUE_BAND_ORDER.map((bandKey) => {
                  const meta = HUE_BAND_LABELS[bandKey];
                  const active = bandKey === selectedHue;
                  return (
                    <button
                      key={bandKey}
                      type="button"
                      className={`pc-hue-pill ${active ? "is-active" : ""}`}
                      onClick={() => setSelectedHue(bandKey)}
                    >
                      <span className="pc-hue-dot" style={{ background: meta.swatch }} />
                      <span>{meta.label}</span>
                    </button>
                  );
                })}
              </div>
              <SliderRow
                label={`${HUE_BAND_LABELS[selectedHue].label} · 色相`}
                value={activeBand.hue}
                min={-45}
                max={45}
                step={1}
                displayValue={`${Math.round(activeBand.hue)}°`}
                onChange={(v) => setHslField("hue", v)}
              />
              <SliderRow
                label={`${HUE_BAND_LABELS[selectedHue].label} · 饱和度`}
                value={activeBand.saturation}
                min={-1}
                max={1}
                step={0.02}
                displayValue={`${Math.round(activeBand.saturation * 100)}`}
                onChange={(v) => setHslField("saturation", v)}
              />
              <SliderRow
                label={`${HUE_BAND_LABELS[selectedHue].label} · 明度`}
                value={activeBand.lightness}
                min={-1}
                max={1}
                step={0.02}
                displayValue={`${Math.round(activeBand.lightness * 100)}`}
                onChange={(v) => setHslField("lightness", v)}
              />
            </div>
          </div>
        )}

        {activeTab === "portrait" && (
          <div className="pc-portrait-panel">
            {computeSource !== "home_rig" && (
              <div className="pc-home-banner">
                <div className="pc-home-banner-text">
                  {homeRigConnected ? <Server size={16} /> : <Lock size={16} />}
                  <div>
                    <strong>
                      {homeRigConnected
                        ? "当前处于离线调色模式"
                        : "重型 AI 精修需连接家里电脑"}
                    </strong>
                    <p>
                      {homeRigConnected
                        ? "切换至家庭电脑算力，立即由家中显卡运行人像全套精修。"
                        : "参数可先预调，连上家里 PC 后一键把照片发回家中显卡满血渲染。"}
                    </p>
                  </div>
                </div>
                <button
                  type="button"
                  className="pc-btn pc-btn-accent pc-btn-sm"
                  onClick={onRequestHomeRigMode}
                >
                  {homeRigConnected ? "启用家庭算力" : "立即配对"}
                </button>
              </div>
            )}

            {renderFaceSelectorBar()}

            <div className="pc-slider-list">
              {PORTRAIT_SLIDER_DEFS.filter(
                (item) => selectedFaceIndex === null || item.perFaceSupported,
              ).map((item) => (
                <SliderRow
                  key={item.key}
                  label={
                    selectedFaceIndex !== null
                      ? `脸#${selectedFaceIndex + 1} · ${item.label}`
                      : item.label
                  }
                  value={strengths[item.key]}
                  min={0}
                  max={1}
                  step={0.02}
                  displayValue={`${Math.round(strengths[item.key] * 100)}%`}
                  onChange={(v) => onChangeStrength(item.key, v)}
                />
              ))}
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
        </button>
        <button
          type="button"
          className={`pc-tab ${activeTab === "light" ? "is-active" : ""}`}
          onClick={() => onTabChange("light")}
        >
          <Sun size={17} />
          <span>光影</span>
        </button>
        <button
          type="button"
          className={`pc-tab ${activeTab === "color" ? "is-active" : ""}`}
          onClick={() => onTabChange("color")}
        >
          <Palette size={17} />
          <span>色彩</span>
        </button>
        <button
          type="button"
          className={`pc-tab ${activeTab === "portrait" ? "is-active" : ""}`}
          onClick={() => onTabChange("portrait")}
        >
          <Sparkles size={17} />
          <span>美颜</span>
          {computeSource === "home_rig" && <span className="pc-tab-dot" />}
        </button>
        <button
          type="button"
          className={`pc-tab ${activeTab === "reshape_ai" ? "is-active" : ""}`}
          onClick={() => onTabChange("reshape_ai")}
        >
          <Wand2 size={17} />
          <span>美型·光效</span>
        </button>
      </nav>
    </section>
  );
};

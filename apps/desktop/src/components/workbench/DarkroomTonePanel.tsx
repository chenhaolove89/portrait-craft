import { useEffect, useRef, useState } from "react";
import { Aperture, Cpu, Pipette, Sparkles } from "lucide-react";
import { fetchAutoLensProfile } from "../../services/client";
import { formatKelvinLabel } from "../../services/kelvinScale";
import { BACKDROP_SWATCHES } from "../../services/parameterRegistry";
import type { PortraitRangeSpec } from "../../services/parameterRegistry";
import {
  defaultBackdropSettings,
  defaultCameraCalibration,
  defaultColorGrading,
  defaultDefringe,
} from "../../services/recipes";
import { ColorGradingWheels } from "../ColorGradingWheels";
import { OpticalSlider } from "../OpticalSlider";
import { ToneCurveEditor } from "../ToneCurveEditor";
import { CollapsibleDetails } from "./CollapsibleDetails";
import { DarkroomAiEnhancePanels } from "./DarkroomAiEnhancePanels";
import type {
  AccelerationStatus,
  BackdropReplaceMode,
  BackdropSettings,
  CameraCalibrationSettings,
  ColorAdjustments,
  ColorGradingSettings,
  DefringeSettings,
  DetailAdjustments,
  Framing,
  LensProfileMatch,
  WorkbenchRecipe,
} from "../../types/api";

export type DarkroomColorScope = "color" | "subject" | "background" | "clothing";
type NumberField<T> = { [K in keyof T]-?: T[K] extends number ? K : never }[keyof T];

const TONE: PortraitRangeSpec<NumberField<ColorAdjustments>>[] = [
  { field: "exposure", label: "曝光 (EV)", min: -4, max: 4, step: 0.05, scale: 1 },
  { field: "contrast", label: "对比度", min: -1, max: 1 },
  { field: "highlights", label: "高光", min: -1, max: 1 },
  { field: "shadows", label: "阴影", min: -1, max: 1 },
  { field: "whites", label: "白色色阶", min: -1, max: 1 },
  { field: "blacks", label: "黑色色阶", min: -1, max: 1 },
];

const LEVELS: PortraitRangeSpec<NumberField<ColorAdjustments>>[] = [
  { field: "black_point", label: "黑点", min: 0, max: 0.45 },
  { field: "white_point", label: "白点", min: 0.55, max: 1, defaultValue: 1 },
  { field: "gamma", label: "伽马", min: 0.5, max: 2, scale: 1, defaultValue: 1 },
];

const COLOR: PortraitRangeSpec<NumberField<ColorAdjustments>>[] = [
  { field: "temperature", label: "色温", min: -1, max: 1 },
  { field: "tint", label: "色调", min: -1, max: 1 },
  { field: "vibrance", label: "自然饱和度", min: -1, max: 1 },
  { field: "saturation", label: "饱和度", min: -1, max: 1 },
];

const DETAIL: PortraitRangeSpec<keyof DetailAdjustments>[] = [
  { field: "clarity", label: "清晰度", min: -1, max: 1 },
  { field: "sharpening", label: "锐化", min: 0, max: 1 },
  { field: "noise_reduction", label: "降噪", min: 0, max: 1 },
  { field: "grain", label: "胶片颗粒", min: 0, max: 1 },
];

export interface DarkroomTonePanelProps {
  recipe: WorkbenchRecipe;
  presetDefaults: WorkbenchRecipe;
  scope: DarkroomColorScope;
  histogram?: number[];
  previewReady: boolean;
  wbEyedropperActive: boolean;
  onToggleWbEyedropper?: () => void;
  autoPilotBusy?: boolean;
  onRunAutoPilot?: () => void;
  autoLensProfile?: LensProfileMatch | null;
  inputPath?: string;
  activeVirtualCopyId?: string;
  cropMode?: boolean;
  draftFraming?: Framing | null;
  onDraftFramingChange?: (framing: Framing) => void;
  onNotice?: (message: string) => void;
  acceleration: AccelerationStatus | null;
  relightGizmoVisible?: boolean;
  onToggleRelightGizmo?: (visible: boolean) => void;
  onOpenModelCenter?: () => void;
  onChange: (recipe: WorkbenchRecipe, label?: string) => void;
  updateColor: (partial: Partial<ColorAdjustments>, label?: string) => void;
  updateFraming: (partial: Partial<Framing>, label?: string) => void;
  scopeDisabled?: boolean;
}

export function DarkroomTonePanel({
  recipe,
  presetDefaults,
  scope,
  histogram,
  previewReady,
  wbEyedropperActive,
  onToggleWbEyedropper,
  autoPilotBusy = false,
  onRunAutoPilot,
  autoLensProfile = null,
  inputPath,
  activeVirtualCopyId,
  cropMode = false,
  draftFraming = null,
  onDraftFramingChange,
  onNotice,
  acceleration,
  relightGizmoVisible = false,
  onToggleRelightGizmo,
  onOpenModelCenter,
  onChange,
  updateColor,
  updateFraming,
  scopeDisabled = false,
}: DarkroomTonePanelProps) {
  const settings = recipe.adjustments;
  const defaultSettings = presetDefaults.adjustments;
  const activeFraming = cropMode && draftFraming ? draftFraming : settings.framing;
  const color = settings[scope];
  const defaultColor = defaultSettings[scope];
  const depthModelMissing = acceleration !== null && !acceleration.slots?.depth?.installed;

  const [lensBusy, setLensBusy] = useState(false);
  const lensAbortRef = useRef<AbortController | null>(null);
  const latestLensRef = useRef({
    inputPath,
    activeVirtualCopyId,
    recipe,
    cropMode,
    draftFraming,
    onDraftFramingChange,
    onChange,
    onNotice,
  });
  latestLensRef.current = {
    inputPath,
    activeVirtualCopyId,
    recipe,
    cropMode,
    draftFraming,
    onDraftFramingChange,
    onChange,
    onNotice,
  };

  useEffect(() => {
    return () => {
      lensAbortRef.current?.abort();
      lensAbortRef.current = null;
      setLensBusy(false);
    };
  }, [inputPath, activeVirtualCopyId]);

  const colorSliders = (specs: PortraitRangeSpec<NumberField<ColorAdjustments>>[]) =>
    specs.map(({ field, label, ...range }) => {
      const displayLabel =
        field === "temperature" && scope === "color"
          ? `${label} (${formatKelvinLabel(color.temperature)})`
          : label;
      return (
        <OpticalSlider
          key={field}
          {...range}
          label={displayLabel}
          disabled={scopeDisabled}
          capLabel={scopeDisabled && scope === "clothing" ? "未检出衣物" : undefined}
          capTitle={scopeDisabled && scope === "clothing" ? "当前照片未检出衣物区域，衣物分区调色暂不可用" : undefined}
          defaultValue={defaultColor[field]}
          value={color[field]}
          onChange={(value) => updateColor({ [field]: value }, label)}
        />
      );
    });

  async function applyAutoLensCorrection() {
    const reqPath = inputPath;
    const reqCopyId = activeVirtualCopyId;
    let target: LensProfileMatch | null = autoLensProfile;
    if ((!target || !target.matched) && reqPath) {
      lensAbortRef.current?.abort();
      const controller = new AbortController();
      lensAbortRef.current = controller;
      setLensBusy(true);
      try {
        const res = await fetchAutoLensProfile(reqPath, controller.signal);
        const cur = latestLensRef.current;
        if (
          controller.signal.aborted ||
          cur.inputPath !== reqPath ||
          cur.activeVirtualCopyId !== reqCopyId
        ) {
          return;
        }
        target = res.profile;
      } catch (problem) {
        if (controller.signal.aborted) return;
        latestLensRef.current.onNotice?.(problem instanceof Error ? problem.message : "读取镜头 EXIF 标定失败。");
        return;
      } finally {
        if (lensAbortRef.current === controller) {
          lensAbortRef.current = null;
          setLensBusy(false);
        }
      }
    }
    const current = latestLensRef.current;
    if ((reqPath && current.inputPath !== reqPath) || current.activeVirtualCopyId !== reqCopyId) {
      return;
    }
    if (!target || !target.matched) {
      current.onNotice?.("当前照片未包含镜头型号或焦段 EXIF，无法执行自动镜头标定。");
      return;
    }
    const activeSettings = current.recipe.adjustments;
    const activeDefringe = { ...defaultDefringe(), ...(activeSettings.defringe ?? {}) };
    const nextDistortion = Math.round(target.lens_distortion);
    if (current.cropMode && current.onDraftFramingChange) {
      current.onDraftFramingChange({
        ...(current.draftFraming ?? activeSettings.framing),
        lens_distortion: nextDistortion,
      });
    }
    current.onChange(
      {
        ...current.recipe,
        adjustments: {
          ...activeSettings,
          ...(current.cropMode && current.onDraftFramingChange
            ? {}
            : { framing: { ...activeSettings.framing, lens_distortion: nextDistortion } }),
          vignette_amount: Math.round(target.vignette_amount),
          vignette_midpoint: Math.round(target.vignette_midpoint),
          vignette_feather: Math.round(target.vignette_feather),
          defringe: {
            ...activeDefringe,
            purple_amount: Math.round(target.purple_defringe),
            green_amount: Math.round(target.green_defringe),
          },
        },
      },
      `EXIF 自动镜头校正 (${target.profile_name})`,
    );
    current.onNotice?.(
      `已套用「${target.profile_name}」光学标定：畸变 ${target.lens_distortion > 0 ? "+" : ""}${nextDistortion} · 暗角 +${Math.round(target.vignette_amount)} · 去紫边 ${Math.round(target.purple_defringe)}`,
    );
  }

  const backdrop: BackdropSettings = {
    ...defaultBackdropSettings(),
    ...(settings.backdrop ?? {}),
  };
  const defaultBackdrop: BackdropSettings = {
    ...defaultBackdropSettings(),
    ...(defaultSettings.backdrop ?? {}),
  };
  const updateBackdrop = (patch: Partial<BackdropSettings>, label: string) =>
    onChange(
      {
        ...recipe,
        adjustments: { ...settings, backdrop: { ...backdrop, ...patch } },
      },
      label,
    );
  const hasBackdrop =
    backdrop.cleanup_strength > 0 ||
    (backdrop.edge_extend ?? 0) > 0 ||
    backdrop.replace_mode !== "none";

  const colorGrading: ColorGradingSettings = settings.color_grading ?? defaultColorGrading();
  const defaultGrading = defaultSettings.color_grading ?? defaultColorGrading();
  const calibration: CameraCalibrationSettings = settings.camera_calibration ?? defaultCameraCalibration();
  const defaultCal = defaultSettings.camera_calibration ?? defaultCameraCalibration();
  const defringe: DefringeSettings = settings.defringe ?? defaultDefringe();
  const defaultDef = defaultSettings.defringe ?? defaultDefringe();
  const updateCalibration = (patch: Partial<CameraCalibrationSettings>, label: string) =>
    onChange({
      ...recipe,
      adjustments: { ...settings, camera_calibration: { ...calibration, ...patch } },
    }, label);
  const updateDefringe = (patch: Partial<DefringeSettings>, label: string) => {
    const merged: DefringeSettings = { ...defringe, ...patch };
    if (merged.purple_hue_low > merged.purple_hue_high) {
      if ("purple_hue_low" in patch) merged.purple_hue_high = merged.purple_hue_low;
      else merged.purple_hue_low = merged.purple_hue_high;
    }
    if (merged.green_hue_low > merged.green_hue_high) {
      if ("green_hue_low" in patch) merged.green_hue_high = merged.green_hue_low;
      else merged.green_hue_low = merged.green_hue_high;
    }
    onChange({
      ...recipe,
      adjustments: { ...settings, defringe: merged },
    }, label);
  };
  const hasCal = Object.values(calibration).some((v) => Math.abs(v) > 0);
  const calDirty = (Object.keys(defaultCal) as Array<keyof CameraCalibrationSettings>).some(
    (key) => Math.abs((calibration[key] ?? 0) - (defaultCal[key] ?? 0)) > 0.5,
  );
  const hasLens =
    Math.abs(activeFraming.lens_distortion ?? 0) > 0 ||
    defringe.purple_amount > 0 ||
    defringe.green_amount > 0;
  const defringeDirty =
    Math.abs(defringe.purple_amount - defaultDef.purple_amount) > 0.5 ||
    Math.abs(defringe.green_amount - defaultDef.green_amount) > 0.5 ||
    ((defringe.purple_amount > 0.5 || defaultDef.purple_amount > 0.5) && (
      Math.abs(defringe.purple_hue_low - defaultDef.purple_hue_low) > 0.5 ||
      Math.abs(defringe.purple_hue_high - defaultDef.purple_hue_high) > 0.5
    )) ||
    ((defringe.green_amount > 0.5 || defaultDef.green_amount > 0.5) && (
      Math.abs(defringe.green_hue_low - defaultDef.green_hue_low) > 0.5 ||
      Math.abs(defringe.green_hue_high - defaultDef.green_hue_high) > 0.5
    ));
  const defaultLensDistortion = defaultSettings.framing.lens_distortion ?? 0;
  const lensDirty =
    Math.abs((activeFraming.lens_distortion ?? 0) - defaultLensDistortion) > 0.05 ||
    defringeDirty;
  const hasGrading =
    colorGrading.shadows.saturation > 0 ||
    Math.abs(colorGrading.shadows.luminance) > 0 ||
    colorGrading.midtones.saturation > 0 ||
    Math.abs(colorGrading.midtones.luminance) > 0 ||
    colorGrading.highlights.saturation > 0 ||
    Math.abs(colorGrading.highlights.luminance) > 0;

  return (
    <div className="slider-stack">
      {scope === "background" && (
        <>
          <OpticalSlider
            label="景深背景虚化"
            min={0}
            max={1}
            defaultValue={defaultSettings.background_blur}
            value={settings.background_blur}
            onChange={(value) => onChange({ ...recipe, adjustments: { ...settings, background_blur: value } }, "背景虚化")}
          />
          <div className="ai-depth-panel">
            <div className="ai-depth-panel-head">
              <span className="ai-depth-panel-title">
                <Cpu size={12} aria-hidden="true" /> 3D 景深引擎
              </span>
              {acceleration?.slots?.depth?.installed ? (
                <span className="ai-mini-badge ready">
                  {acceleration.slots.depth.active_model_name || "3D 深度图就绪"}
                </span>
              ) : (
                <button
                  type="button"
                  className="link-btn ai-inline-link"
                  onClick={onOpenModelCenter}
                >
                  安装 Depth V2 3D 散景
                </button>
              )}
            </div>
            <div className="edit-tabs ai-engine-mode-tabs" role="group" aria-label="背景虚化模式">
              <button
                type="button"
                disabled={depthModelMissing}
                title={depthModelMissing ? "需先在 AI 模型中心安装 Depth V2 3D 散景模型" : undefined}
                aria-pressed={(settings.background_blur_mode ?? "depth_3d") === "depth_3d"}
                onClick={() =>
                  onChange(
                    { ...recipe, adjustments: { ...settings, background_blur_mode: "depth_3d" } },
                    "切换 3D 光学景深",
                  )
                }
              >
                3D 光学景深
              </button>
              <button
                type="button"
                aria-pressed={settings.background_blur_mode === "gaussian_2d"}
                onClick={() =>
                  onChange(
                    { ...recipe, adjustments: { ...settings, background_blur_mode: "gaussian_2d" } },
                    "切换 2D 保护虚化",
                  )
                }
              >
                2D 保护虚化
              </button>
            </div>
            {(settings.background_blur_mode ?? "depth_3d") === "depth_3d" && (
              <>
                <label className="field-check ai-depth-autofocus">
                  <input
                    type="checkbox"
                    disabled={depthModelMissing}
                    checked={settings.depth_auto_focus ?? true}
                    onChange={(event) =>
                      onChange(
                        {
                          ...recipe,
                          adjustments: { ...settings, depth_auto_focus: event.target.checked },
                        },
                        event.target.checked ? "开启自动追焦主体" : "改为手动焦平面",
                      )
                    }
                  />
                  <span>自动追焦人像主体（关可手调焦平面）</span>
                </label>
                <OpticalSlider
                  label="焦平面深度"
                  min={0}
                  max={1}
                  step={0.01}
                  defaultValue={defaultSettings.depth_focal_plane ?? 0.78}
                  disabled={depthModelMissing || (settings.depth_auto_focus ?? true)}
                  capLabel={depthModelMissing ? "需安装 Depth V2" : undefined}
                  capTitle={depthModelMissing ? "需先在 AI 模型中心安装 Depth V2 3D 景深模型后启用" : undefined}
                  value={settings.depth_focal_plane ?? 0.78}
                  onChange={(value) =>
                    onChange(
                      { ...recipe, adjustments: { ...settings, depth_focal_plane: value } },
                      "调整焦平面深度",
                    )
                  }
                />
                <OpticalSlider
                  label="光圈渐进散景"
                  min={0}
                  max={1}
                  step={0.01}
                  defaultValue={defaultSettings.depth_aperture ?? 0.65}
                  disabled={depthModelMissing}
                  capLabel={depthModelMissing ? "需安装 Depth V2" : undefined}
                  capTitle={depthModelMissing ? "需先在 AI 模型中心安装 Depth V2 3D 景深模型后启用" : undefined}
                  value={settings.depth_aperture ?? 0.65}
                  onChange={(value) =>
                    onChange(
                      { ...recipe, adjustments: { ...settings, depth_aperture: value } },
                      "调整光圈渐进强度",
                    )
                  }
                />
              </>
            )}
          </div>
          <CollapsibleDetails
            className="edit-subdetails"
            autoOpen={hasBackdrop}
            summary="纯净背景与智能换底"
          >
            <div className="slider-stack">
              <OpticalSlider
                label="背景祛瑕疵匀净"
                min={0}
                max={1}
                step={0.01}
                defaultValue={defaultBackdrop.cleanup_strength}
                disabled={backdrop.replace_mode !== "none"}
                value={backdrop.cleanup_strength}
                hint="仅「保持原背」模式生效：自动清理纯色背景布脚印、褶皱与局部暗斑"
                onChange={(value) => updateBackdrop({ cleanup_strength: value }, "背景祛瑕疵匀净")}
              />
              <OpticalSlider
                label="背景穿帮自动延展"
                min={0}
                max={1}
                step={0.01}
                defaultValue={defaultBackdrop.edge_extend ?? 0}
                disabled={backdrop.replace_mode !== "none"}
                value={backdrop.edge_extend ?? 0}
                hint="仅「保持原背」模式生效：保留现场自然布光，沿原背景延展补全边缘穿帮与杂物"
                onChange={(value) => updateBackdrop({ edge_extend: value }, "背景穿帮自动延展")}
              />
              <div className="edit-tabs" role="group" aria-label="背景替换模式">
                {([
                  ["none", "保持原背"],
                  ["solid", "纯色净背"],
                  ["studio_gradient", "影棚渐变"],
                ] as const satisfies ReadonlyArray<[BackdropReplaceMode, string]>).map(([mode, label]) => (
                  <button
                    key={mode}
                    type="button"
                    aria-pressed={backdrop.replace_mode === mode}
                    onClick={() => updateBackdrop({ replace_mode: mode }, `背景替换：${label}`)}
                  >
                    {label}
                  </button>
                ))}
              </div>
              {backdrop.replace_mode !== "none" && (
                <>
                  <div className="makeup-shade-row" role="group" aria-label="背景目标色板">
                    <span className="makeup-shade-label">背景颜色</span>
                    <div className="makeup-shade-chips">
                      {BACKDROP_SWATCHES.map((swatch) => (
                        <button
                          key={swatch.color}
                          type="button"
                          className={`makeup-shade-chip ${backdrop.replace_color.toUpperCase() === swatch.color ? "active" : ""}`}
                          aria-pressed={backdrop.replace_color.toUpperCase() === swatch.color}
                          onClick={() => updateBackdrop({ replace_color: swatch.color }, `背景色：${swatch.label}`)}
                        >
                          <span className="shade-swatch-dot" style={{ backgroundColor: swatch.color }} aria-hidden="true" />
                          <span>{swatch.label}</span>
                        </button>
                      ))}
                      <label className="makeup-shade-chip" title="自定义背景十六进制颜色">
                        <input
                          type="color"
                          aria-label="自定义背景颜色"
                          value={backdrop.replace_color}
                          onChange={(event) => updateBackdrop({ replace_color: event.target.value.toUpperCase() }, "自定义背景颜色")}
                          style={{ width: 16, height: 16, border: "none", padding: 0, background: "transparent" }}
                        />
                        <span className="mono">{backdrop.replace_color}</span>
                      </label>
                    </div>
                  </div>
                  {backdrop.replace_mode === "studio_gradient" && (
                    <OpticalSlider
                      label="影棚四周渐变暗角"
                      min={0}
                      max={1}
                      step={0.01}
                      defaultValue={defaultBackdrop.gradient_edge_darken}
                      value={backdrop.gradient_edge_darken}
                      onChange={(value) => updateBackdrop({ gradient_edge_darken: value }, "影棚背景渐变暗角")}
                    />
                  )}
                  <OpticalSlider
                    label="发丝边缘去色溢"
                    min={0}
                    max={1}
                    step={0.01}
                    defaultValue={defaultBackdrop.decontaminate_edges}
                    value={backdrop.decontaminate_edges}
                    hint="消除换背后发丝和肩线残留的旧背景边缘偏色"
                    onChange={(value) => updateBackdrop({ decontaminate_edges: value }, "换背发丝去色溢")}
                  />
                  <OpticalSlider
                    label="边缘环境光融合"
                    min={0}
                    max={1}
                    step={0.01}
                    defaultValue={defaultBackdrop.edge_match_strength}
                    value={backdrop.edge_match_strength}
                    onChange={(value) => updateBackdrop({ edge_match_strength: value }, "换背边缘环境光融合")}
                  />
                </>
              )}
            </div>
          </CollapsibleDetails>
        </>
      )}
      {colorSliders(TONE)}
      {scope === "color" && (onToggleWbEyedropper || onRunAutoPilot) && (
        <div className="wb-eyedropper-row">
          <span className="wb-eyedropper-label">智能影调 / 白平衡</span>
          <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
            {onRunAutoPilot && (
              <button
                type="button"
                className="btn btn-xs btn-glass"
                disabled={autoPilotBusy}
                title="AI 自动分析逆光、曝光与人脸肤色锚定白平衡"
                onClick={onRunAutoPilot}
              >
                <Sparkles size={12} aria-hidden="true" />
                {autoPilotBusy ? "分析中…" : "AI 智能初修"}
              </button>
            )}
            {onToggleWbEyedropper && (
              <button
                type="button"
                className={`btn btn-xs ${wbEyedropperActive ? "btn-accent" : "btn-glass"}`}
                aria-pressed={wbEyedropperActive}
                disabled={!previewReady}
                title="点击画面中的中性灰或白色区域校准色温与色调 (快捷键 I)"
                onClick={onToggleWbEyedropper}
              >
                <Pipette size={12} aria-hidden="true" />
                {wbEyedropperActive ? "请在画布点选灰/白点…" : "白平衡吸管"}
              </button>
            )}
          </div>
        </div>
      )}
      {colorSliders(COLOR)}
      <details className="edit-subdetails">
        <summary>色阶与 RGB 四通道曲线</summary>
        <div className="slider-stack">
          <ToneCurveEditor
            color={color}
            defaultColor={defaultColor}
            histogram={scope === "color" ? histogram : undefined}
            onChange={updateColor}
          />
          {colorSliders(LEVELS)}
        </div>
      </details>
      {scope === "color" && (
        <>
          <CollapsibleDetails
            className="edit-subdetails"
            autoOpen={hasGrading}
            summary="颜色分级三色轮（Color Grading）"
          >
            <ColorGradingWheels
              value={colorGrading}
              defaultValue={defaultGrading}
              onChange={(next, label) =>
                onChange({ ...recipe, adjustments: { ...settings, color_grading: next } }, label)
              }
            />
          </CollapsibleDetails>

          <CollapsibleDetails
            className="edit-subdetails"
            autoOpen={hasCal || calDirty}
            summary="相机三原色校准（Camera Calibration）"
          >
            <div className="slider-stack">
              <div className="pro-panel-subhead">
                <span>线性三原色矩阵 · 保持白点中性</span>
                <button
                  type="button"
                  className="link-btn"
                  disabled={!calDirty}
                  onClick={() =>
                    onChange({
                      ...recipe,
                      adjustments: { ...settings, camera_calibration: { ...defaultCal } },
                    }, "复位相机三原色校准")
                  }
                >
                  复位
                </button>
              </div>
              <OpticalSlider
                label="阴影色调"
                min={-100}
                max={100}
                step={1}
                scale={1}
                defaultValue={defaultCal.shadow_tint}
                value={calibration.shadow_tint}
                hint="负值偏绿，正值偏洋红"
                onChange={(v) => updateCalibration({ shadow_tint: Math.round(v) }, "相机校准·阴影色调")}
              />
              <OpticalSlider
                label="红原色 · 色相"
                min={-100}
                max={100}
                step={1}
                scale={1}
                defaultValue={defaultCal.red_hue}
                value={calibration.red_hue}
                onChange={(v) => updateCalibration({ red_hue: Math.round(v) }, "相机校准·红原色色相")}
              />
              <OpticalSlider
                label="红原色 · 饱和度"
                min={-100}
                max={100}
                step={1}
                scale={1}
                defaultValue={defaultCal.red_saturation}
                value={calibration.red_saturation}
                onChange={(v) => updateCalibration({ red_saturation: Math.round(v) }, "相机校准·红原色饱和度")}
              />
              <OpticalSlider
                label="绿原色 · 色相"
                min={-100}
                max={100}
                step={1}
                scale={1}
                defaultValue={defaultCal.green_hue}
                value={calibration.green_hue}
                onChange={(v) => updateCalibration({ green_hue: Math.round(v) }, "相机校准·绿原色色相")}
              />
              <OpticalSlider
                label="绿原色 · 饱和度"
                min={-100}
                max={100}
                step={1}
                scale={1}
                defaultValue={defaultCal.green_saturation}
                value={calibration.green_saturation}
                onChange={(v) => updateCalibration({ green_saturation: Math.round(v) }, "相机校准·绿原色饱和度")}
              />
              <OpticalSlider
                label="蓝原色 · 色相"
                min={-100}
                max={100}
                step={1}
                scale={1}
                defaultValue={defaultCal.blue_hue}
                value={calibration.blue_hue}
                hint="负值往青调靠拢（经典青橙与通透肤色核心）"
                onChange={(v) => updateCalibration({ blue_hue: Math.round(v) }, "相机校准·蓝原色色相")}
              />
              <OpticalSlider
                label="蓝原色 · 饱和度"
                min={-100}
                max={100}
                step={1}
                scale={1}
                defaultValue={defaultCal.blue_saturation}
                value={calibration.blue_saturation}
                onChange={(v) => updateCalibration({ blue_saturation: Math.round(v) }, "相机校准·蓝原色饱和度")}
              />
            </div>
          </CollapsibleDetails>

          <CollapsibleDetails
            className="edit-subdetails"
            autoOpen={hasLens || lensDirty}
            summary="镜头光学与去紫边 / 绿边（Lens）"
          >
            <div className="slider-stack">
              <div className="pro-panel-subhead">
                <span>
                  {autoLensProfile?.matched
                    ? `EXIF：${autoLensProfile.profile_name}`
                    : "单次逆映射零黑角 · 仅高反差边缘去色差"}
                </span>
                <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
                  <button
                    type="button"
                    className="btn btn-xs btn-glass"
                    disabled={lensBusy || (!autoLensProfile?.matched && !inputPath)}
                    title={
                      autoLensProfile?.matched
                        ? `根据 EXIF 自动补偿「${autoLensProfile.profile_name}」畸变、光学暗角与紫绿边`
                        : "根据 EXIF 镜头型号或焦段自动补偿畸变、光学暗角与色差"
                    }
                    onClick={() => void applyAutoLensCorrection()}
                  >
                    <Aperture size={11} aria-hidden="true" />
                    {lensBusy ? "标定中…" : "EXIF 自动镜头校正"}
                  </button>
                  <button
                    type="button"
                    className="link-btn"
                    disabled={!lensDirty}
                    onClick={() => {
                      if (cropMode && onDraftFramingChange) {
                        onDraftFramingChange({
                          ...(draftFraming ?? settings.framing),
                          lens_distortion: defaultLensDistortion,
                        });
                        if (defringeDirty) {
                          onChange({
                            ...recipe,
                            adjustments: {
                              ...settings,
                              defringe: { ...defaultDef },
                            },
                          }, "复位镜头去色差");
                        }
                        return;
                      }
                      onChange({
                        ...recipe,
                        adjustments: {
                          ...settings,
                          framing: { ...settings.framing, lens_distortion: defaultLensDistortion },
                          defringe: { ...defaultDef },
                        },
                      }, "复位镜头光学与去色差");
                    }}
                  >
                    复位
                  </button>
                </div>
              </div>
              <OpticalSlider
                label="镜头径向畸变"
                min={-100}
                max={100}
                step={1}
                scale={1}
                defaultValue={defaultSettings.framing.lens_distortion ?? 0}
                value={activeFraming.lens_distortion ?? 0}
                hint="正值校正桶形畸变，负值校正枕形畸变（自动防黑角裁剪）"
                onChange={(v) => updateFraming({ lens_distortion: Math.round(v) }, "镜头径向畸变")}
              />
              <OpticalSlider
                label="逆光去紫边"
                min={0}
                max={100}
                step={1}
                scale={1}
                defaultValue={defaultDef.purple_amount}
                value={defringe.purple_amount}
                hint="仅作用于逆光发丝/镜框等高对比强边缘，不误伤紫色衣物或口红"
                onChange={(v) => updateDefringe({ purple_amount: Math.round(v) }, "镜头·去紫边")}
              />
              {defringe.purple_amount > 0 && (
                <div className="defringe-hue-pair">
                  <OpticalSlider
                    label="紫边色相低 (°)"
                    min={220}
                    max={330}
                    step={1}
                    scale={1}
                    suffix="°"
                    defaultValue={defaultDef.purple_hue_low}
                    value={defringe.purple_hue_low}
                    onChange={(v) => updateDefringe({ purple_hue_low: Math.round(v) }, "紫边色相下界")}
                  />
                  <OpticalSlider
                    label="紫边色相高 (°)"
                    min={260}
                    max={360}
                    step={1}
                    scale={1}
                    suffix="°"
                    defaultValue={defaultDef.purple_hue_high}
                    value={defringe.purple_hue_high}
                    onChange={(v) => updateDefringe({ purple_hue_high: Math.round(v) }, "紫边色相上界")}
                  />
                </div>
              )}
              <OpticalSlider
                label="逆光去绿边"
                min={0}
                max={100}
                step={1}
                scale={1}
                defaultValue={defaultDef.green_amount}
                value={defringe.green_amount}
                hint="仅作用于高对比边缘青绿溢出，不误伤绿色植被"
                onChange={(v) => updateDefringe({ green_amount: Math.round(v) }, "镜头·去绿边")}
              />
              {defringe.green_amount > 0 && (
                <div className="defringe-hue-pair">
                  <OpticalSlider
                    label="绿边色相低 (°)"
                    min={60}
                    max={150}
                    step={1}
                    scale={1}
                    suffix="°"
                    defaultValue={defaultDef.green_hue_low}
                    value={defringe.green_hue_low}
                    onChange={(v) => updateDefringe({ green_hue_low: Math.round(v) }, "绿边色相下界")}
                  />
                  <OpticalSlider
                    label="绿边色相高 (°)"
                    min={100}
                    max={200}
                    step={1}
                    scale={1}
                    suffix="°"
                    defaultValue={defaultDef.green_hue_high}
                    value={defringe.green_hue_high}
                    onChange={(v) => updateDefringe({ green_hue_high: Math.round(v) }, "绿边色相上界")}
                  />
                </div>
              )}
            </div>
          </CollapsibleDetails>

          <details className="edit-subdetails">
            <summary>去雾与暗角（Vignette & Dehaze）</summary>
            <div className="slider-stack">
              <OpticalSlider
                label="去雾 (Dehaze)"
                min={-100}
                max={100}
                step={1}
                scale={1}
                defaultValue={defaultSettings.dehaze ?? 0}
                value={settings.dehaze ?? 0}
                onChange={(value) => onChange({
                  ...recipe,
                  adjustments: { ...settings, dehaze: Math.round(value) },
                }, "全局去雾")}
              />
              <OpticalSlider
                label="暗角强度"
                min={-100}
                max={100}
                step={1}
                scale={1}
                defaultValue={defaultSettings.vignette_amount ?? 0}
                value={settings.vignette_amount ?? 0}
                onChange={(value) => onChange({
                  ...recipe,
                  adjustments: { ...settings, vignette_amount: Math.round(value) },
                }, "暗角强度")}
              />
              <OpticalSlider
                label="暗角中点"
                min={0}
                max={100}
                step={1}
                scale={1}
                defaultValue={defaultSettings.vignette_midpoint ?? 50}
                value={settings.vignette_midpoint ?? 50}
                onChange={(value) => onChange({
                  ...recipe,
                  adjustments: { ...settings, vignette_midpoint: Math.round(value) },
                }, "暗角中点")}
              />
              <OpticalSlider
                label="暗角羽化"
                min={0}
                max={100}
                step={1}
                scale={1}
                defaultValue={defaultSettings.vignette_feather ?? 50}
                value={settings.vignette_feather ?? 50}
                onChange={(value) => onChange({
                  ...recipe,
                  adjustments: { ...settings, vignette_feather: Math.round(value) },
                }, "暗角羽化")}
              />
            </div>
          </details>

          <details className="edit-subdetails">
            <summary>画质细节（清晰/锐化/降噪/颗粒）</summary>
            <div className="slider-stack">
              {DETAIL.map(({ field, ...range }) => (
                <OpticalSlider
                  key={field}
                  {...range}
                  defaultValue={defaultSettings.detail[field]}
                  value={settings.detail[field]}
                  onChange={(value) => onChange({
                    ...recipe, adjustments: { ...settings, detail: { ...settings.detail, [field]: value } },
                  }, range.label)}
                />
              ))}
            </div>
          </details>

          <DarkroomAiEnhancePanels
            recipe={recipe}
            presetDefaults={presetDefaults}
            acceleration={acceleration}
            cropMode={cropMode}
            draftFraming={draftFraming}
            relightGizmoVisible={relightGizmoVisible}
            onToggleRelightGizmo={onToggleRelightGizmo}
            onOpenModelCenter={onOpenModelCenter}
            onChange={onChange}
          />
        </>
      )}
    </div>
  );
}

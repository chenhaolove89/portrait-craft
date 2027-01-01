import { historyMessage, type HistoryLabel } from "../../i18n/history";
import { tr } from "../../i18n";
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
  { field: "exposure", get label() { return tr("localBrushControls.exposureEv"); }, min: -4, max: 4, step: 0.05, scale: 1 },
  { field: "contrast", get label() { return tr("localBrushControls.contrast"); }, min: -1, max: 1 },
  { field: "highlights", get label() { return tr("centerViewport.highlights"); }, min: -1, max: 1 },
  { field: "shadows", get label() { return tr("centerViewport.shadows"); }, min: -1, max: 1 },
  { field: "whites", get label() { return tr("localBrushControls.whites"); }, min: -1, max: 1 },
  { field: "blacks", get label() { return tr("localBrushControls.blacks"); }, min: -1, max: 1 },
];

const LEVELS: PortraitRangeSpec<NumberField<ColorAdjustments>>[] = [
  { field: "black_point", get label() { return tr("darkroomTonePanel.blackPoint"); }, min: 0, max: 0.45 },
  { field: "white_point", get label() { return tr("darkroomTonePanel.whitePoint"); }, min: 0.55, max: 1, defaultValue: 1 },
  { field: "gamma", get label() { return tr("darkroomTonePanel.gamma"); }, min: 0.5, max: 2, scale: 1, defaultValue: 1 },
];

const COLOR: PortraitRangeSpec<NumberField<ColorAdjustments>>[] = [
  { field: "temperature", get label() { return tr("localBrushControls.temperature"); }, min: -1, max: 1 },
  { field: "tint", get label() { return tr("localBrushControls.tint"); }, min: -1, max: 1 },
  { field: "vibrance", get label() { return tr("darkroomTonePanel.vibrance"); }, min: -1, max: 1 },
  { field: "saturation", get label() { return tr("colorGradingWheels.saturation"); }, min: -1, max: 1 },
];

const DETAIL: PortraitRangeSpec<keyof DetailAdjustments>[] = [
  { field: "clarity", get label() { return tr("darkroomTonePanel.clarity"); }, min: -1, max: 1 },
  { field: "sharpening", get label() { return tr("darkroomTonePanel.sharpening"); }, min: 0, max: 1 },
  { field: "noise_reduction", get label() { return tr("darkroomTonePanel.noiseReduction"); }, min: 0, max: 1 },
  { field: "grain", get label() { return tr("darkroomTonePanel.filmGrain"); }, min: 0, max: 1 },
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
  onChange: (recipe: WorkbenchRecipe, label?: HistoryLabel) => void;
  updateColor: (partial: Partial<ColorAdjustments>, label?: HistoryLabel) => void;
  updateFraming: (partial: Partial<Framing>, label?: HistoryLabel) => void;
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
          capLabel={scopeDisabled && scope === "clothing" ? tr("editWorkbench.noClothing") : undefined}
          capTitle={scopeDisabled && scope === "clothing" ? tr("darkroomTonePanel.noClothingDetectedClothingAdjustmentsUnavailable") : undefined}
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
        latestLensRef.current.onNotice?.(problem instanceof Error ? problem.message : tr("darkroomTonePanel.couldNotReadLensExif"));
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
      current.onNotice?.(tr("darkroomTonePanel.missingLensModelOrFocalLength"));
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
      tr("darkroomTonePanel.exifLensCorrection", { profile_name: target.profile_name }),
    );
    current.onNotice?.(
      tr("darkroomTonePanel.appliedDistortionVignettePurpleFringe", { profile_name: target.profile_name, value: target.lens_distortion > 0 ? "+" : "", nextDistortion, value4: Math.round(target.vignette_amount), value5: Math.round(target.purple_defringe) }),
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
  const updateBackdrop = (patch: Partial<BackdropSettings>, label: HistoryLabel) =>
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
            label={tr("darkroomTonePanel.depthBlur")}
            min={0}
            max={1}
            defaultValue={defaultSettings.background_blur}
            value={settings.background_blur}
            onChange={(value) => onChange({ ...recipe, adjustments: { ...settings, background_blur: value } }, tr("darkroomTonePanel.backgroundBlur"))}
          />
          <div className="ai-depth-panel">
            <div className="ai-depth-panel-head">
              <span className="ai-depth-panel-title">
                <Cpu size={12} aria-hidden="true" /> {tr("darkroomTonePanel.3dDepthEngine")}
              </span>
              {acceleration?.slots?.depth?.installed ? (
                <span className="ai-mini-badge ready">
                  {acceleration.slots.depth.active_model_name || tr("darkroomTonePanel.depthMapReady")}
                </span>
              ) : (
                <button
                  type="button"
                  className="link-btn ai-inline-link"
                  onClick={onOpenModelCenter}
                >
                  {tr("darkroomTonePanel.installDepthV2Bokeh")}
                </button>
              )}
            </div>
            <div className="edit-tabs ai-engine-mode-tabs" role="group" aria-label={tr("darkroomTonePanel.backgroundBlurMode")}>
              <button
                type="button"
                disabled={depthModelMissing}
                title={depthModelMissing ? tr("darkroomTonePanel.installDepthV2BokehInAi") : undefined}
                aria-pressed={(settings.background_blur_mode ?? "depth_3d") === "depth_3d"}
                onClick={() =>
                  onChange(
                    { ...recipe, adjustments: { ...settings, background_blur_mode: "depth_3d" } },
                    tr("darkroomTonePanel.use3dOpticalBlur"),
                  )
                }
              >
                {tr("darkroomTonePanel.3dOpticalBlur")}
              </button>
              <button
                type="button"
                aria-pressed={settings.background_blur_mode === "gaussian_2d"}
                onClick={() =>
                  onChange(
                    { ...recipe, adjustments: { ...settings, background_blur_mode: "gaussian_2d" } },
                    tr("darkroomTonePanel.useProtected2dBlur"),
                  )
                }
              >
                {tr("darkroomTonePanel.2dProtectedBlur")}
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
                        event.target.checked ? tr("darkroomTonePanel.enableSubjectTracking") : tr("darkroomTonePanel.useManualFocusPlane"),
                      )
                    }
                  />
                  <span>{tr("darkroomTonePanel.trackFacesTurnOffForManual")}</span>
                </label>
                <OpticalSlider
                  label={tr("darkroomTonePanel.focalDepth")}
                  min={0}
                  max={1}
                  step={0.01}
                  defaultValue={defaultSettings.depth_focal_plane ?? 0.78}
                  disabled={depthModelMissing || (settings.depth_auto_focus ?? true)}
                  capLabel={depthModelMissing ? tr("darkroomAiEnhancePanels.requiresDepthV2") : undefined}
                  capTitle={depthModelMissing ? tr("darkroomTonePanel.installDepthV2InAiModel") : undefined}
                  value={settings.depth_focal_plane ?? 0.78}
                  onChange={(value) =>
                    onChange(
                      { ...recipe, adjustments: { ...settings, depth_focal_plane: value } },
                      tr("darkroomTonePanel.adjustFocalDepth"),
                    )
                  }
                />
                <OpticalSlider
                  label={tr("darkroomTonePanel.progressiveBokeh")}
                  min={0}
                  max={1}
                  step={0.01}
                  defaultValue={defaultSettings.depth_aperture ?? 0.65}
                  disabled={depthModelMissing}
                  capLabel={depthModelMissing ? tr("darkroomAiEnhancePanels.requiresDepthV2") : undefined}
                  capTitle={depthModelMissing ? tr("darkroomTonePanel.installDepthV2InAiModel") : undefined}
                  value={settings.depth_aperture ?? 0.65}
                  onChange={(value) =>
                    onChange(
                      { ...recipe, adjustments: { ...settings, depth_aperture: value } },
                      tr("darkroomTonePanel.adjustApertureFalloff"),
                    )
                  }
                />
              </>
            )}
          </div>
          <CollapsibleDetails
            className="edit-subdetails"
            autoOpen={hasBackdrop}
            summary={tr("darkroomTonePanel.cleanAndReplaceBackdrop")}
          >
            <div className="slider-stack">
              <OpticalSlider
                label={tr("darkroomTonePanel.cleanBackground")}
                min={0}
                max={1}
                step={0.01}
                defaultValue={defaultBackdrop.cleanup_strength}
                disabled={backdrop.replace_mode !== "none"}
                value={backdrop.cleanup_strength}
                hint={tr("darkroomTonePanel.originalBackdropOnlyRemoveFootprintsCreases")}
                onChange={(value) => updateBackdrop({ cleanup_strength: value }, tr("darkroomTonePanel.cleanBackground"))}
              />
              <OpticalSlider
                label={tr("darkroomTonePanel.extendBackdrop")}
                min={0}
                max={1}
                step={0.01}
                defaultValue={defaultBackdrop.edge_extend ?? 0}
                disabled={backdrop.replace_mode !== "none"}
                value={backdrop.edge_extend ?? 0}
                hint={tr("darkroomTonePanel.originalBackdropOnlyPreserveLightingWhile")}
                onChange={(value) => updateBackdrop({ edge_extend: value }, tr("darkroomTonePanel.extendBackdrop"))}
              />
              <div className="edit-tabs" role="group" aria-label={tr("darkroomTonePanel.replacementMode")}>
                {([
                  ["none", tr("idPhotoPanel.keepOriginal")],
                  ["solid", tr("darkroomTonePanel.solidColor")],
                  ["studio_gradient", tr("darkroomTonePanel.studioGradient")],
                ] as const satisfies ReadonlyArray<[BackdropReplaceMode, string]>).map(([mode, label]) => (
                  <button
                    key={mode}
                    type="button"
                    aria-pressed={backdrop.replace_mode === mode}
                    onClick={() => updateBackdrop({ replace_mode: mode }, historyMessage("darkroomTonePanel.backdrop", { label }))}
                  >
                    {label}
                  </button>
                ))}
              </div>
              {backdrop.replace_mode !== "none" && (
                <>
                  <div className="makeup-shade-row" role="group" aria-label={tr("darkroomTonePanel.backgroundPalette")}>
                    <span className="makeup-shade-label">{tr("darkroomTonePanel.backgroundColor")}</span>
                    <div className="makeup-shade-chips">
                      {BACKDROP_SWATCHES.map((swatch) => (
                        <button
                          key={swatch.color}
                          type="button"
                          className={`makeup-shade-chip ${backdrop.replace_color.toUpperCase() === swatch.color ? "active" : ""}`}
                          aria-pressed={backdrop.replace_color.toUpperCase() === swatch.color}
                          onClick={() => updateBackdrop({ replace_color: swatch.color }, historyMessage("darkroomTonePanel.background", { label: swatch.label }))}
                        >
                          <span className="shade-swatch-dot" style={{ backgroundColor: swatch.color }} aria-hidden="true" />
                          <span>{swatch.label}</span>
                        </button>
                      ))}
                      <label className="makeup-shade-chip" title={tr("darkroomTonePanel.hexColor")}>
                        <input
                          type="color"
                          aria-label={tr("darkroomTonePanel.customBackgroundColor")}
                          value={backdrop.replace_color}
                          onChange={(event) => updateBackdrop({ replace_color: event.target.value.toUpperCase() }, tr("darkroomTonePanel.customBackgroundColor"))}
                          style={{ width: 16, height: 16, border: "none", padding: 0, background: "transparent" }}
                        />
                        <span className="mono">{backdrop.replace_color}</span>
                      </label>
                    </div>
                  </div>
                  {backdrop.replace_mode === "studio_gradient" && (
                    <OpticalSlider
                      label={tr("darkroomTonePanel.studioVignette")}
                      min={0}
                      max={1}
                      step={0.01}
                      defaultValue={defaultBackdrop.gradient_edge_darken}
                      value={backdrop.gradient_edge_darken}
                      onChange={(value) => updateBackdrop({ gradient_edge_darken: value }, tr("darkroomTonePanel.backdropVignette"))}
                    />
                  )}
                  <OpticalSlider
                    label={tr("darkroomTonePanel.hairDespill")}
                    min={0}
                    max={1}
                    step={0.01}
                    defaultValue={defaultBackdrop.decontaminate_edges}
                    value={backdrop.decontaminate_edges}
                    hint={tr("darkroomTonePanel.removeOldBackgroundColorFromHair")}
                    onChange={(value) => updateBackdrop({ decontaminate_edges: value }, tr("darkroomTonePanel.removeHairColorSpill"))}
                  />
                  <OpticalSlider
                    label={tr("darkroomTonePanel.blendAmbientLight")}
                    min={0}
                    max={1}
                    step={0.01}
                    defaultValue={defaultBackdrop.edge_match_strength}
                    value={backdrop.edge_match_strength}
                    onChange={(value) => updateBackdrop({ edge_match_strength: value }, tr("darkroomTonePanel.blendLightAtBackdropEdges"))}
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
          <span className="wb-eyedropper-label">{tr("darkroomTonePanel.autoToneWb")}</span>
          <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
            {onRunAutoPilot && (
              <button
                type="button"
                className="btn btn-xs btn-glass"
                disabled={autoPilotBusy}
                title={tr("darkroomTonePanel.analyzeBacklightAndExposureUseSkin")}
                onClick={onRunAutoPilot}
              >
                <Sparkles size={12} aria-hidden="true" />
                {autoPilotBusy ? tr("editWorkbench.analyzing") : tr("app.aiFirstPass")}
              </button>
            )}
            {onToggleWbEyedropper && (
              <button
                type="button"
                className={`btn btn-xs ${wbEyedropperActive ? "btn-accent" : "btn-glass"}`}
                aria-pressed={wbEyedropperActive}
                disabled={!previewReady}
                title={tr("darkroomTonePanel.clickNeutralGrayOrWhiteTo")}
                onClick={onToggleWbEyedropper}
              >
                <Pipette size={12} aria-hidden="true" />
                {wbEyedropperActive ? tr("darkroomTonePanel.pickGrayOrWhite") : tr("centerViewport.whiteBalancePicker")}
              </button>
            )}
          </div>
        </div>
      )}
      {colorSliders(COLOR)}
      <details className="edit-subdetails">
        <summary>{tr("darkroomTonePanel.levelsAndRgbCurves")}</summary>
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
            summary={tr("darkroomTonePanel.colorGrading")}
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
            summary={tr("darkroomTonePanel.cameraCalibration")}
          >
            <div className="slider-stack">
              <div className="pro-panel-subhead">
                <span>{tr("darkroomTonePanel.linearRgbMatrixNeutralWhite")}</span>
                <button
                  type="button"
                  className="link-btn"
                  disabled={!calDirty}
                  onClick={() =>
                    onChange({
                      ...recipe,
                      adjustments: { ...settings, camera_calibration: { ...defaultCal } },
                    }, tr("darkroomTonePanel.resetCameraPrimaries"))
                  }
                >
                  {tr("colorGradingWheels.reset")}
                </button>
              </div>
              <OpticalSlider
                label={tr("darkroomTonePanel.shadowTint")}
                min={-100}
                max={100}
                step={1}
                scale={1}
                defaultValue={defaultCal.shadow_tint}
                value={calibration.shadow_tint}
                hint={tr("darkroomTonePanel.negativeForGreenPositiveForMagenta")}
                onChange={(v) => updateCalibration({ shadow_tint: Math.round(v) }, tr("darkroomTonePanel.calibrationShadowTint"))}
              />
              <OpticalSlider
                label={tr("darkroomTonePanel.redHue")}
                min={-100}
                max={100}
                step={1}
                scale={1}
                defaultValue={defaultCal.red_hue}
                value={calibration.red_hue}
                onChange={(v) => updateCalibration({ red_hue: Math.round(v) }, tr("darkroomTonePanel.calibrationRedHue"))}
              />
              <OpticalSlider
                label={tr("darkroomTonePanel.redSaturation")}
                min={-100}
                max={100}
                step={1}
                scale={1}
                defaultValue={defaultCal.red_saturation}
                value={calibration.red_saturation}
                onChange={(v) => updateCalibration({ red_saturation: Math.round(v) }, tr("darkroomTonePanel.calibrationRedSaturation"))}
              />
              <OpticalSlider
                label={tr("darkroomTonePanel.greenHue")}
                min={-100}
                max={100}
                step={1}
                scale={1}
                defaultValue={defaultCal.green_hue}
                value={calibration.green_hue}
                onChange={(v) => updateCalibration({ green_hue: Math.round(v) }, tr("darkroomTonePanel.calibrationGreenHue"))}
              />
              <OpticalSlider
                label={tr("darkroomTonePanel.greenSaturation")}
                min={-100}
                max={100}
                step={1}
                scale={1}
                defaultValue={defaultCal.green_saturation}
                value={calibration.green_saturation}
                onChange={(v) => updateCalibration({ green_saturation: Math.round(v) }, tr("darkroomTonePanel.calibrationGreenSaturation"))}
              />
              <OpticalSlider
                label={tr("darkroomTonePanel.blueHue")}
                min={-100}
                max={100}
                step={1}
                scale={1}
                defaultValue={defaultCal.blue_hue}
                value={calibration.blue_hue}
                hint={tr("darkroomTonePanel.negativeShiftsTowardCyanForTeal")}
                onChange={(v) => updateCalibration({ blue_hue: Math.round(v) }, tr("darkroomTonePanel.calibrationBlueHue"))}
              />
              <OpticalSlider
                label={tr("darkroomTonePanel.blueSaturation")}
                min={-100}
                max={100}
                step={1}
                scale={1}
                defaultValue={defaultCal.blue_saturation}
                value={calibration.blue_saturation}
                onChange={(v) => updateCalibration({ blue_saturation: Math.round(v) }, tr("darkroomTonePanel.calibrationBlueSaturation"))}
              />
            </div>
          </CollapsibleDetails>

          <CollapsibleDetails
            className="edit-subdetails"
            autoOpen={hasLens || lensDirty}
            summary={tr("darkroomTonePanel.lensAndDefringe")}
          >
            <div className="slider-stack">
              <div className="pro-panel-subhead">
                <span>
                  {autoLensProfile?.matched
                    ? `EXIF：${autoLensProfile.profile_name}`
                    : tr("darkroomTonePanel.singleRemapPreventsBlackCornersDefringe")}
                </span>
                <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
                  <button
                    type="button"
                    className="btn btn-xs btn-glass"
                    disabled={lensBusy || (!autoLensProfile?.matched && !inputPath)}
                    title={
                      autoLensProfile?.matched
                        ? tr("darkroomTonePanel.useExifForDistortionVignetteAnd", { profile_name: autoLensProfile.profile_name })
                        : tr("darkroomTonePanel.useExifLensOrFocalLength")
                    }
                    onClick={() => void applyAutoLensCorrection()}
                  >
                    <Aperture size={11} aria-hidden="true" />
                    {lensBusy ? tr("darkroomTonePanel.calibrating") : tr("darkroomTonePanel.autoLensCorrection")}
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
                          }, tr("darkroomTonePanel.resetDefringe"));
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
                      }, tr("darkroomTonePanel.resetOpticsAndDefringe"));
                    }}
                  >
                    {tr("colorGradingWheels.reset")}
                  </button>
                </div>
              </div>
              <OpticalSlider
                label={tr("darkroomTonePanel.radialDistortion")}
                min={-100}
                max={100}
                step={1}
                scale={1}
                defaultValue={defaultSettings.framing.lens_distortion ?? 0}
                value={activeFraming.lens_distortion ?? 0}
                hint={tr("darkroomTonePanel.positiveForBarrelNegativeForPincushion")}
                onChange={(v) => updateFraming({ lens_distortion: Math.round(v) }, tr("darkroomTonePanel.radialDistortion"))}
              />
              <OpticalSlider
                label={tr("darkroomTonePanel.removePurpleFringe")}
                min={0}
                max={100}
                step={1}
                scale={1}
                defaultValue={defaultDef.purple_amount}
                value={defringe.purple_amount}
                hint={tr("darkroomTonePanel.targetsHighContrastHairAndGlasses")}
                onChange={(v) => updateDefringe({ purple_amount: Math.round(v) }, tr("darkroomTonePanel.lensPurpleFringe"))}
              />
              {defringe.purple_amount > 0 && (
                <div className="defringe-hue-pair">
                  <OpticalSlider
                    label={tr("darkroomTonePanel.purpleMin")}
                    min={220}
                    max={330}
                    step={1}
                    scale={1}
                    suffix="°"
                    defaultValue={defaultDef.purple_hue_low}
                    value={defringe.purple_hue_low}
                    onChange={(v) => updateDefringe({ purple_hue_low: Math.round(v) }, tr("darkroomTonePanel.purpleLowerBound"))}
                  />
                  <OpticalSlider
                    label={tr("darkroomTonePanel.purpleMax")}
                    min={260}
                    max={360}
                    step={1}
                    scale={1}
                    suffix="°"
                    defaultValue={defaultDef.purple_hue_high}
                    value={defringe.purple_hue_high}
                    onChange={(v) => updateDefringe({ purple_hue_high: Math.round(v) }, tr("darkroomTonePanel.purpleUpperBound"))}
                  />
                </div>
              )}
              <OpticalSlider
                label={tr("darkroomTonePanel.removeGreenFringe")}
                min={0}
                max={100}
                step={1}
                scale={1}
                defaultValue={defaultDef.green_amount}
                value={defringe.green_amount}
                hint={tr("darkroomTonePanel.targetsGreenSpillOnHighContrast")}
                onChange={(v) => updateDefringe({ green_amount: Math.round(v) }, tr("darkroomTonePanel.lensGreenFringe"))}
              />
              {defringe.green_amount > 0 && (
                <div className="defringe-hue-pair">
                  <OpticalSlider
                    label={tr("darkroomTonePanel.greenMin")}
                    min={60}
                    max={150}
                    step={1}
                    scale={1}
                    suffix="°"
                    defaultValue={defaultDef.green_hue_low}
                    value={defringe.green_hue_low}
                    onChange={(v) => updateDefringe({ green_hue_low: Math.round(v) }, tr("darkroomTonePanel.greenLowerBound"))}
                  />
                  <OpticalSlider
                    label={tr("darkroomTonePanel.greenMax")}
                    min={100}
                    max={200}
                    step={1}
                    scale={1}
                    suffix="°"
                    defaultValue={defaultDef.green_hue_high}
                    value={defringe.green_hue_high}
                    onChange={(v) => updateDefringe({ green_hue_high: Math.round(v) }, tr("darkroomTonePanel.greenUpperBound"))}
                  />
                </div>
              )}
            </div>
          </CollapsibleDetails>

          <details className="edit-subdetails">
            <summary>{tr("darkroomTonePanel.vignetteAndDehaze")}</summary>
            <div className="slider-stack">
              <OpticalSlider
                label={tr("darkroomTonePanel.dehaze")}
                min={-100}
                max={100}
                step={1}
                scale={1}
                defaultValue={defaultSettings.dehaze ?? 0}
                value={settings.dehaze ?? 0}
                onChange={(value) => onChange({
                  ...recipe,
                  adjustments: { ...settings, dehaze: Math.round(value) },
                }, tr("darkroomTonePanel.globalDehaze"))}
              />
              <OpticalSlider
                label={tr("darkroomTonePanel.vignetteStrength")}
                min={-100}
                max={100}
                step={1}
                scale={1}
                defaultValue={defaultSettings.vignette_amount ?? 0}
                value={settings.vignette_amount ?? 0}
                onChange={(value) => onChange({
                  ...recipe,
                  adjustments: { ...settings, vignette_amount: Math.round(value) },
                }, tr("darkroomTonePanel.vignetteStrength"))}
              />
              <OpticalSlider
                label={tr("darkroomTonePanel.vignetteMidpoint")}
                min={0}
                max={100}
                step={1}
                scale={1}
                defaultValue={defaultSettings.vignette_midpoint ?? 50}
                value={settings.vignette_midpoint ?? 50}
                onChange={(value) => onChange({
                  ...recipe,
                  adjustments: { ...settings, vignette_midpoint: Math.round(value) },
                }, tr("darkroomTonePanel.vignetteMidpoint"))}
              />
              <OpticalSlider
                label={tr("darkroomTonePanel.vignetteFeather")}
                min={0}
                max={100}
                step={1}
                scale={1}
                defaultValue={defaultSettings.vignette_feather ?? 50}
                value={settings.vignette_feather ?? 50}
                onChange={(value) => onChange({
                  ...recipe,
                  adjustments: { ...settings, vignette_feather: Math.round(value) },
                }, tr("darkroomTonePanel.vignetteFeather"))}
              />
            </div>
          </details>

          <details className="edit-subdetails">
            <summary>{tr("darkroomTonePanel.detailClaritySharpeningNoiseAndGrain")}</summary>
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

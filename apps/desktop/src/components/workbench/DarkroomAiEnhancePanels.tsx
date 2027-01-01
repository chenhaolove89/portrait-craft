import { tr } from "../../i18n";
import { useState } from "react";
import { Sun, Sparkles } from "lucide-react";
import {
  isRelightDual3DMode,
  presetVirtualLights,
  RELIGHT_GEL_SWATCHES,
  RELIGHT_MODIFIERS,
  RELIGHT_PRESETS,
  RESTORE_MODES,
} from "../../services/parameterRegistry";
import { defaultRelightSettings, defaultRestoreSettings } from "../../services/recipes";
import { normalizeFraming } from "../../services/framing";
import { OpticalSlider } from "../OpticalSlider";
import { CollapsibleDetails } from "./CollapsibleDetails";
import type {
  AccelerationStatus,
  Framing,
  RelightSettings,
  RestoreSettings,
  VirtualLightSource,
  WorkbenchRecipe,
} from "../../types/api";

export interface DarkroomAiEnhancePanelsProps {
  recipe: WorkbenchRecipe;
  presetDefaults?: WorkbenchRecipe;
  acceleration: AccelerationStatus | null;
  cropMode?: boolean;
  draftFraming?: Framing | null;
  relightGizmoVisible?: boolean;
  onToggleRelightGizmo?: (visible: boolean) => void;
  onOpenModelCenter?: () => void;
  onChange: (recipe: WorkbenchRecipe, label?: string) => void;
}

export function DarkroomAiEnhancePanels({
  recipe,
  presetDefaults,
  acceleration,
  cropMode = false,
  draftFraming = null,
  relightGizmoVisible = false,
  onToggleRelightGizmo,
  onOpenModelCenter,
  onChange,
}: DarkroomAiEnhancePanelsProps) {
  const [activeLightTab, setActiveLightTab] = useState<"key" | "rim">("key");
  const settings = recipe.adjustments;

  const relight: RelightSettings = {
    ...defaultRelightSettings(),
    ...(settings.relight ?? {}),
  };
  const defaultRelight: RelightSettings = {
    ...defaultRelightSettings(),
    ...(presetDefaults?.adjustments.relight ?? {}),
  };
  const relightSlot = acceleration?.slots?.relight;
  const presetLights = presetVirtualLights(relight.preset);
  const keyLight: VirtualLightSource = relight.key_light ?? presetLights.key;
  const rimLight: VirtualLightSource = relight.rim_light ?? presetLights.rim;
  const currentLight: VirtualLightSource = activeLightTab === "key" ? keyLight : rimLight;
  const defaultLights = presetVirtualLights(
    defaultRelight.preset !== "none" ? defaultRelight.preset : relight.preset,
  );
  const defaultKeyLight: VirtualLightSource = defaultRelight.key_light ?? defaultLights.key;
  const defaultRimLight: VirtualLightSource = defaultRelight.rim_light ?? defaultLights.rim;
  const currentLightDefault: VirtualLightSource =
    activeLightTab === "key" ? defaultKeyLight : defaultRimLight;

  const updateRelight = (
    patch: Partial<RelightSettings>,
    label: string,
    confirmCropDraft = false,
  ) => {
    const nextRelight: RelightSettings = { ...relight, ...patch };
    if (nextRelight.preset !== "custom") {
      if (nextRelight.key_light == null) delete nextRelight.key_light;
      if (nextRelight.rim_light == null) delete nextRelight.rim_light;
    }
    onChange(
      {
        ...recipe,
        adjustments: {
          ...settings,
          ...(confirmCropDraft && cropMode && draftFraming
            ? { framing: normalizeFraming(draftFraming) }
            : {}),
          relight: nextRelight,
        },
      },
      label,
    );
  };

  const updateLight = (
    slot: "key" | "rim",
    patch: Partial<VirtualLightSource>,
    label: string,
  ) => {
    const nextKey = slot === "key" ? { ...keyLight, ...patch } : { ...keyLight };
    const nextRim = slot === "rim" ? { ...rimLight, ...patch } : { ...rimLight };
    updateRelight(
      {
        preset: "custom",
        strength: relight.strength > 0 ? relight.strength : 85,
        key_light: nextKey,
        rim_light: nextRim,
      },
      label,
    );
  };

  const restore: RestoreSettings = {
    ...defaultRestoreSettings(),
    ...(settings.restore ?? {}),
  };
  const defaultRestore: RestoreSettings = {
    ...defaultRestoreSettings(),
    ...(presetDefaults?.adjustments.restore ?? {}),
  };
  const restoreSlot = acceleration?.slots?.restore;
  const updateRestore = (patch: Partial<RestoreSettings>, label: string) =>
    onChange(
      {
        ...recipe,
        adjustments: { ...settings, restore: { ...restore, ...patch } },
      },
      label,
    );

  return (
    <>
      <CollapsibleDetails
        className="edit-subdetails ai-v42-panel"
        autoOpen={relight.preset !== "none"}
        summary={tr("darkroomAiEnhancePanels.3dFillKeepSkinTexture")}
      >
        <div className="ai-v42-box">
          <div className="ai-v42-head">
            <span>{tr("darkroomAiEnhancePanels.virtualStudioAndFlash")}</span>
            <button
              type="button"
              className={`ai-mini-badge ${relightSlot?.installed ? "ready" : "fallback"}`}
              onClick={onOpenModelCenter}
              title={tr("darkroomAiEnhancePanels.manage3dNormalsAndRelightingModels")}
            >
              {relightSlot?.installed
                ? tr("darkroomAiEnhancePanels.ready", { value: relightSlot.active_model_name ?? tr("darkroomAiEnhancePanels.3dNormalsOnnx") })
                : tr("darkroomAiEnhancePanels.depthNormalsEngine")}
            </button>
          </div>
          <div className="ai-relight-pills" role="group" aria-label={tr("darkroomAiEnhancePanels.aiLightPositions")}>
            {RELIGHT_PRESETS.map((item) => {
              const active = relight.preset === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  className={`btn btn-xs ${active ? "btn-accent" : "btn-glass"}`}
                  aria-pressed={active}
                  title={item.hint}
                  onClick={() => {
                    if (item.id === "none") {
                      onToggleRelightGizmo?.(false);
                      updateRelight(
                        {
                          preset: "none",
                          strength: 0,
                          ambient_dim: 0,
                          key_light: null,
                          rim_light: null,
                        },
                        tr("darkroomAiEnhancePanels.disable3dRelighting"),
                      );
                    } else if (item.id === "custom") {
                      const initLights = presetVirtualLights(
                        relight.preset === "none" ? "softbox_key" : relight.preset,
                      );
                      onToggleRelightGizmo?.(true);
                      updateRelight(
                        {
                          preset: "custom",
                          strength: relight.strength > 0 ? relight.strength : 85,
                          key_light: relight.key_light ?? initLights.key,
                          rim_light: relight.rim_light ?? initLights.rim,
                        },
                        tr("darkroomAiEnhancePanels.enableTwoMovable3dLights"),
                        true,
                      );
                    } else {
                      updateRelight(
                        {
                          preset: item.id,
                          strength: relight.strength > 0 ? relight.strength : 62,
                          ambient_dim:
                            item.id === "direct_flash"
                              ? (relight.ambient_dim && relight.ambient_dim > 0 ? relight.ambient_dim : 35)
                              : 0,
                          key_light: null,
                          rim_light: null,
                        },
                        tr("darkroomAiEnhancePanels.studioRelight", { label: item.label }),
                      );
                    }
                  }}
                >
                  {item.label}
                </button>
              );
            })}
          </div>

          {relight.preset !== "none" && onToggleRelightGizmo && (
            <div className="relight-gizmo-toggle-row">
              <button
                type="button"
                className={`btn btn-xs ${relightGizmoVisible ? "btn-accent" : "btn-glass"}`}
                aria-pressed={relightGizmoVisible}
                onClick={() => onToggleRelightGizmo(!relightGizmoVisible)}
              >
                <Sun size={12} aria-hidden="true" />
                {relightGizmoVisible ? tr("darkroomAiEnhancePanels.hideLightHandles") : tr("darkroomAiEnhancePanels.drag3dLightsOnCanvas")}
              </button>
              <span className="relight-gizmo-tip">{tr("darkroomAiEnhancePanels.dragToPositionScrollForZ")}</span>
            </div>
          )}

          <div className="slider-stack">
            <OpticalSlider
              label={tr("darkroomAiEnhancePanels.overallIntensity")}
              min={0}
              max={100}
              step={1}
              scale={1}
              defaultValue={defaultRelight.strength}
              disabled={relight.preset === "none"}
              value={relight.strength}
              onChange={(value) =>
                updateRelight({ strength: Math.round(value) }, tr("darkroomAiEnhancePanels.aiRelightStrength"))
              }
            />
            <OpticalSlider
              label={tr("darkroomAiEnhancePanels.globalWarmth")}
              min={-100}
              max={100}
              step={1}
              scale={1}
              defaultValue={defaultRelight.warmth}
              disabled={relight.preset === "none"}
              value={relight.warmth}
              onChange={(value) =>
                updateRelight({ warmth: Math.round(value) }, tr("darkroomAiEnhancePanels.aiRelightTemperature"))
              }
            />
            <OpticalSlider
              label={tr("darkroomAiEnhancePanels.softShadowFill")}
              min={0}
              max={100}
              step={1}
              scale={1}
              defaultValue={defaultRelight.shadow_lift}
              disabled={relight.preset === "none"}
              value={relight.shadow_lift}
              onChange={(value) =>
                updateRelight({ shadow_lift: Math.round(value) }, tr("darkroomAiEnhancePanels.aiShadowFill"))
              }
            />
            <OpticalSlider
              label={tr("darkroomAiEnhancePanels.isolateBackground")}
              min={0}
              max={100}
              step={1}
              scale={1}
              defaultValue={defaultRelight.preserve_background}
              disabled={relight.preset === "none"}
              value={relight.preserve_background}
              hint={tr("darkroomAiEnhancePanels.protectBackgroundLightingUsingTheHair")}
              onChange={(value) =>
                updateRelight(
                  { preserve_background: Math.round(value) },
                  tr("darkroomAiEnhancePanels.aiBackgroundIsolation"),
                )
              }
            />
            <OpticalSlider
              label={tr("darkroomAiEnhancePanels.dimAmbientLight")}
              min={0}
              max={100}
              step={1}
              scale={1}
              defaultValue={defaultRelight.ambient_dim ?? 0}
              disabled={relight.preset === "none"}
              value={relight.ambient_dim ?? 0}
              hint={tr("darkroomAiEnhancePanels.simulateFastShutterFlashToDarken")}
              onChange={(value) =>
                updateRelight(
                  { ambient_dim: Math.round(value) },
                  tr("darkroomAiEnhancePanels.ambientReduction"),
                )
              }
            />
            <OpticalSlider
              label={tr("darkroomAiEnhancePanels.microshadowContrast")}
              min={0}
              max={100}
              step={1}
              scale={1}
              defaultValue={defaultRelight.shadow_contrast ?? 35}
              disabled={!isRelightDual3DMode(relight) || (acceleration !== null && !acceleration.slots?.depth?.installed)}
              capLabel={acceleration !== null && !acceleration.slots?.depth?.installed ? tr("darkroomAiEnhancePanels.requiresDepthV2") : undefined}
              capTitle={acceleration !== null && !acceleration.slots?.depth?.installed ? tr("darkroomAiEnhancePanels.installDepthV2InAiModel") : undefined}
              value={relight.shadow_contrast ?? 35}
              hint={tr("darkroomAiEnhancePanels.3dOrDualLightsOnlyRay")}
              onChange={(value) =>
                updateRelight(
                  { shadow_contrast: Math.round(value) },
                  tr("darkroomAiEnhancePanels.depthShadowContrast"),
                )
              }
            />
          </div>

          {relight.preset !== "none" && (
            <div className="relight-dual-box">
              <div className="edit-tabs relight-slot-tabs" role="group" aria-label={tr("darkroomAiEnhancePanels.selectA3dLight")}>
                <button
                  type="button"
                  aria-pressed={activeLightTab === "key"}
                  onClick={() => setActiveLightTab("key")}
                >
                  <Sun size={12} aria-hidden="true" /> {tr("darkroomAiEnhancePanels.key")}{keyLight.enabled ? `${Math.round(keyLight.intensity)}%` : tr("relightGizmoOverlay.off")})
                </button>
                <button
                  type="button"
                  aria-pressed={activeLightTab === "rim"}
                  onClick={() => setActiveLightTab("rim")}
                >
                  <Sparkles size={12} aria-hidden="true" /> {tr("darkroomAiEnhancePanels.rimFill")}{rimLight.enabled ? `${Math.round(rimLight.intensity)}%` : tr("relightGizmoOverlay.off")})
                </button>
              </div>

              <div className="relight-slot-head">
                <label className="ai-depth-check">
                  <input
                    type="checkbox"
                    checked={currentLight.enabled}
                    onChange={(event) =>
                      updateLight(
                        activeLightTab,
                        { enabled: event.target.checked },
                        `${event.target.checked ? tr("darkroomAiEnhancePanels.on") : tr("firstRunModelSetupDialog.close")} 3D ${activeLightTab === "key" ? tr("relightGizmoOverlay.keyLight") : tr("relightGizmoOverlay.rimFill")}`,
                      )
                    }
                  />
                  <span>{tr("presetStackPanel.enable")}{activeLightTab === "key" ? tr("relightGizmoOverlay.keyLight") : tr("darkroomAiEnhancePanels.rimFill2")}</span>
                </label>
                <span className="relight-coord-chip tnum">
                  {tr("darkroomAiEnhancePanels.positionX")} {Math.round(currentLight.x * 100)}% · Y {Math.round(currentLight.y * 100)}%
                </span>
              </div>

              <div className="ai-relight-pills" role="group" aria-label={tr("darkroomAiEnhancePanels.lightModifier")}>
                {RELIGHT_MODIFIERS.map((mod) => {
                  const activeMod = (currentLight.modifier ?? currentLightDefault.modifier ?? "softbox") === mod.id;
                  return (
                    <button
                      key={mod.id}
                      type="button"
                      className={`btn btn-xs ${activeMod ? "btn-accent" : "btn-glass"}`}
                      aria-pressed={activeMod}
                      disabled={!currentLight.enabled}
                      title={mod.hint}
                      onClick={() =>
                        updateLight(
                          activeLightTab,
                          { modifier: mod.id },
                          tr("darkroomAiEnhancePanels.modifier", { label: mod.label }),
                        )
                      }
                    >
                      {mod.label}
                    </button>
                  );
                })}
              </div>

              <div className="slider-stack">
                <OpticalSlider
                  label={activeLightTab === "key" ? tr("darkroomAiEnhancePanels.keyStrength") : tr("darkroomAiEnhancePanels.rimFillStrength")}
                  min={0}
                  max={100}
                  step={1}
                  scale={1}
                  defaultValue={currentLightDefault.intensity}
                  disabled={!currentLight.enabled}
                  value={currentLight.intensity}
                  onChange={(value) =>
                    updateLight(
                      activeLightTab,
                      { intensity: Math.round(value) },
                      tr("darkroomAiEnhancePanels.intensity", { value: activeLightTab === "key" ? tr("relightGizmoOverlay.keyLight") : tr("darkroomAiEnhancePanels.rim") }),
                    )
                  }
                />
                <OpticalSlider
                  label={tr("darkroomAiEnhancePanels.softness")}
                  min={0}
                  max={100}
                  step={1}
                  scale={1}
                  defaultValue={currentLightDefault.softness ?? 55}
                  disabled={!currentLight.enabled}
                  value={currentLight.softness ?? currentLightDefault.softness ?? 55}
                  hint={tr("darkroomAiEnhancePanels.lowForHardFlashHighFor")}
                  onChange={(value) =>
                    updateLight(
                      activeLightTab,
                      { softness: Math.round(value) },
                      tr("darkroomAiEnhancePanels.softness2", { value: activeLightTab === "key" ? tr("relightGizmoOverlay.keyLight") : tr("darkroomAiEnhancePanels.rim") }),
                    )
                  }
                />
                <OpticalSlider
                  label={tr("darkroomAiEnhancePanels.skinSheen")}
                  min={0}
                  max={100}
                  step={1}
                  scale={1}
                  defaultValue={currentLightDefault.specular ?? 28}
                  disabled={!currentLight.enabled}
                  value={currentLight.specular ?? currentLightDefault.specular ?? 28}
                  hint={tr("darkroomAiEnhancePanels.addSheenToTheNoseAnd")}
                  onChange={(value) =>
                    updateLight(
                      activeLightTab,
                      { specular: Math.round(value) },
                      tr("darkroomAiEnhancePanels.sheen", { value: activeLightTab === "key" ? tr("relightGizmoOverlay.keyLight") : tr("darkroomAiEnhancePanels.rim") }),
                    )
                  }
                />
                <OpticalSlider
                  label={tr("darkroomAiEnhancePanels.depthElevationZ")}
                  min={0.05}
                  max={1.5}
                  step={0.01}
                  scale={1}
                  defaultValue={currentLightDefault.z}
                  disabled={!currentLight.enabled}
                  value={currentLight.z}
                  hint={tr("darkroomAiEnhancePanels.lowerForSideAndRimLighting")}
                  onChange={(value) =>
                    updateLight(
                      activeLightTab,
                      { z: Math.round(value * 100) / 100 },
                      tr("darkroomAiEnhancePanels.depth", { value: activeLightTab === "key" ? tr("relightGizmoOverlay.keyLight") : tr("darkroomAiEnhancePanels.rim") }),
                    )
                  }
                />
                <OpticalSlider
                  label={tr("darkroomAiEnhancePanels.beamAngle")}
                  min={15}
                  max={120}
                  step={1}
                  scale={1}
                  defaultValue={currentLightDefault.cone_angle}
                  disabled={!currentLight.enabled}
                  value={currentLight.cone_angle}
                  hint={tr("darkroomAiEnhancePanels.smallForANarrowSpotLarge")}
                  onChange={(value) =>
                    updateLight(
                      activeLightTab,
                      { cone_angle: Math.round(value) },
                      tr("darkroomAiEnhancePanels.beamAngle2", { value: activeLightTab === "key" ? tr("relightGizmoOverlay.keyLight") : tr("darkroomAiEnhancePanels.rim") }),
                    )
                  }
                />
                <OpticalSlider
                  label={tr("darkroomAiEnhancePanels.falloffRange")}
                  min={0}
                  max={100}
                  step={1}
                  scale={1}
                  defaultValue={currentLightDefault.falloff}
                  disabled={!currentLight.enabled}
                  value={currentLight.falloff}
                  onChange={(value) =>
                    updateLight(
                      activeLightTab,
                      { falloff: Math.round(value) },
                      tr("darkroomAiEnhancePanels.falloff", { value: activeLightTab === "key" ? tr("relightGizmoOverlay.keyLight") : tr("darkroomAiEnhancePanels.rim") }),
                    )
                  }
                />
                <OpticalSlider
                  label={tr("darkroomAiEnhancePanels.lightTemperature")}
                  min={-100}
                  max={100}
                  step={1}
                  scale={1}
                  defaultValue={currentLightDefault.warmth}
                  disabled={!currentLight.enabled}
                  value={currentLight.warmth}
                  onChange={(value) =>
                    updateLight(
                      activeLightTab,
                      { warmth: Math.round(value) },
                      tr("darkroomAiEnhancePanels.temperature", { value: activeLightTab === "key" ? tr("relightGizmoOverlay.keyLight") : tr("darkroomAiEnhancePanels.rim") }),
                    )
                  }
                />
                <OpticalSlider
                  label={tr("darkroomAiEnhancePanels.cyanMagentaTint")}
                  min={-100}
                  max={100}
                  step={1}
                  scale={1}
                  defaultValue={currentLightDefault.tint}
                  disabled={!currentLight.enabled}
                  value={currentLight.tint}
                  onChange={(value) =>
                    updateLight(
                      activeLightTab,
                      { tint: Math.round(value) },
                      tr("darkroomAiEnhancePanels.tint", { value: activeLightTab === "key" ? tr("relightGizmoOverlay.keyLight") : tr("darkroomAiEnhancePanels.rim") }),
                    )
                  }
                />
              </div>

              <div className="relight-gel-row" role="group" aria-label={tr("darkroomAiEnhancePanels.studioGelPresets")}>
                <span className="relight-gel-label">{tr("darkroomAiEnhancePanels.gel")}</span>
                <div className="relight-gel-swatches">
                  {RELIGHT_GEL_SWATCHES.map((swatch) => {
                    const active =
                      (swatch.color === null && !currentLight.color_hex) ||
                      (swatch.color !== null &&
                        currentLight.color_hex?.toUpperCase() === swatch.color.toUpperCase());
                    return (
                      <button
                        key={swatch.label}
                        type="button"
                        className={`relight-gel-dot ${active ? "active" : ""}`}
                        aria-label={tr("darkroomAiEnhancePanels.gel2", { label: swatch.label })}
                        aria-pressed={active}
                        disabled={!currentLight.enabled}
                        title={swatch.label}
                        style={{ backgroundColor: swatch.preview }}
                        onClick={() =>
                          updateLight(
                            activeLightTab,
                            { color_hex: swatch.color },
                            tr("darkroomAiEnhancePanels.gel3", { value: activeLightTab === "key" ? tr("relightGizmoOverlay.keyLight") : tr("darkroomAiEnhancePanels.rim"), label: swatch.label }),
                          )
                        }
                      />
                    );
                  })}
                </div>
              </div>
            </div>
          )}
        </div>
      </CollapsibleDetails>

      <CollapsibleDetails
        className="edit-subdetails ai-v42-panel"
        autoOpen={restore.mode !== "off" || restore.face_restore_enabled}
        summary={tr("darkroomAiEnhancePanels.aiRestoration")}
      >
        <div className="ai-v42-box">
          <div className="ai-v42-head">
            <span>{tr("darkroomAiEnhancePanels.denoiseDeblur")}</span>
            <button
              type="button"
              className={`ai-mini-badge ${restoreSlot?.installed ? "ready" : "fallback"}`}
              onClick={onOpenModelCenter}
              title={tr("darkroomAiEnhancePanels.manageScunetNafnetTiledModels")}
            >
              {restoreSlot?.installed
                ? tr("darkroomAiEnhancePanels.ready", { value: restoreSlot.active_model_name ?? tr("darkroomAiEnhancePanels.tiledOnnx") })
                : tr("darkroomAiEnhancePanels.guidedDenoiseFallback")}
            </button>
          </div>
          <div className="ai-restore-mode-row" role="group" aria-label={tr("darkroomAiEnhancePanels.tiledEnhancementMode")}>
            {RESTORE_MODES.map((opt) => {
              const active = restore.mode === opt.id;
              return (
                <button
                  key={opt.id}
                  type="button"
                  className={`btn btn-xs ${active ? "btn-accent" : "btn-glass"}`}
                  aria-pressed={active}
                  onClick={() => {
                    if (opt.id === "off") {
                      updateRestore({ mode: "off", strength: 0 }, tr("darkroomAiEnhancePanels.disableTiledAiRestoration"));
                    } else {
                      updateRestore(
                        {
                          mode: opt.id,
                          strength: restore.strength > 0 ? restore.strength : 60,
                        },
                        tr("darkroomAiEnhancePanels.enable", { label: opt.label }),
                      );
                    }
                  }}
                >
                  {opt.label}
                </button>
              );
            })}
          </div>
          <div className="slider-stack">
            <OpticalSlider
              label={tr("darkroomAiEnhancePanels.denoiseDeblurStrength")}
              min={0}
              max={100}
              step={1}
              scale={1}
              defaultValue={defaultRestore.strength}
              disabled={restore.mode === "off"}
              value={restore.strength}
              onChange={(value) =>
                updateRestore({ strength: Math.round(value) }, tr("darkroomAiEnhancePanels.aiRestorationStrength"))
              }
            />
            <OpticalSlider
              label={tr("darkroomAiEnhancePanels.preserveSkinTexture")}
              min={0}
              max={100}
              step={1}
              scale={1}
              defaultValue={defaultRestore.detail_preserve}
              disabled={restore.mode !== "denoise"}
              value={restore.detail_preserve}
              hint={tr("darkroomAiEnhancePanels.highIsoModeOnlyBlendFine")}
              onChange={(value) =>
                updateRestore({ detail_preserve: Math.round(value) }, tr("darkroomAiEnhancePanels.detailRetention"))
              }
            />
          </div>

          <div className="ai-v42-divider" />

          <div className="ai-v42-head">
            <span>{tr("darkroomAiEnhancePanels.restoreBlurryFaces")}</span>
            <span className="ai-mini-badge ready">{tr("darkroomAiEnhancePanels.enhanceOriginalDetail")}</span>
          </div>
          <label className="ai-depth-check">
            <input
              type="checkbox"
              checked={restore.face_restore_enabled}
              onChange={(event) =>
                updateRestore(
                  {
                    face_restore_enabled: event.target.checked,
                    ...(event.target.checked && restore.face_restore_strength <= 0
                      ? { face_restore_strength: defaultRestore.face_restore_strength || 65 }
                      : {}),
                  },
                  event.target.checked
                    ? tr("darkroomAiEnhancePanels.enableFaceRecovery")
                    : tr("darkroomAiEnhancePanels.disableFaceRecovery"),
                )
              }
            />
            <span>{tr("darkroomAiEnhancePanels.enhanceFacialDetail")}</span>
          </label>
          <p className="ai-v42-hint">
            {tr("darkroomAiEnhancePanels.useForBlurryOutOfFocus")}
          </p>
          <div className="slider-stack">
            <OpticalSlider
              label={tr("darkroomAiEnhancePanels.fidelity")}
              min={0.65}
              max={0.95}
              step={0.01}
              scale={1}
              defaultValue={defaultRestore.face_restore_fidelity}
              disabled={!restore.face_restore_enabled}
              value={restore.face_restore_fidelity}
              hint={tr("darkroomAiEnhancePanels.higherValuesRetainMoreOriginalFacial")}
              onChange={(value) =>
                updateRestore(
                  { face_restore_fidelity: Math.round(value * 100) / 100 },
                  tr("darkroomAiEnhancePanels.adjustFidelity"),
                )
              }
            />
            <OpticalSlider
              label={tr("darkroomAiEnhancePanels.faceRecoveryBlend")}
              min={0}
              max={100}
              step={1}
              scale={1}
              defaultValue={defaultRestore.face_restore_strength}
              disabled={!restore.face_restore_enabled}
              value={restore.face_restore_strength}
              onChange={(value) =>
                updateRestore(
                  { face_restore_strength: Math.round(value) },
                  tr("darkroomAiEnhancePanels.adjustFaceRecovery"),
                )
              }
            />
          </div>
        </div>
      </CollapsibleDetails>
    </>
  );
}

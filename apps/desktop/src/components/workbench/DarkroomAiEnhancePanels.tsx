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

  const isDualInteractive =
    relight.preset !== "none" &&
    (relight.preset === "custom" || relight.key_light != null || relight.rim_light != null);

  return (
    <>
      <CollapsibleDetails
        className="edit-subdetails ai-v42-panel"
        autoOpen={relight.preset !== "none"}
        summary="3D 立体补光（保留原生肤质）"
      >
        <div className="ai-v42-box">
          <div className="ai-v42-head">
            <span>物理棚拍 / 闪光灯 3D 虚拟布光</span>
            <button
              type="button"
              className={`ai-mini-badge ${relightSlot?.installed ? "ready" : "fallback"}`}
              onClick={onOpenModelCenter}
              title="点击打开 AI 模型中心管理 3D 法线/重打光模型"
            >
              {relightSlot?.installed
                ? `${relightSlot.active_model_name ?? "3D 法线 ONNX"} 就绪`
                : "深度物理法线引擎"}
            </button>
          </div>
          <div className="ai-relight-pills" role="group" aria-label="AI 重打光光位预设">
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
                        "关闭 AI 3D 重打光",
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
                        "开启 3D 自由双光源追光",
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
                        `物理棚拍重打光：${item.label}`,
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
                onClick={() => {
                  const nextVisible = !relightGizmoVisible;
                  onToggleRelightGizmo(nextVisible);
                  if (nextVisible && !isDualInteractive) {
                    const initLights = presetVirtualLights(relight.preset);
                    updateRelight(
                      {
                        preset: "custom",
                        strength: relight.strength > 0 ? relight.strength : 80,
                        key_light: initLights.key,
                        rim_light: initLights.rim,
                      },
                      "画布显示 3D 双光源追光手柄",
                      true,
                    );
                  }
                }}
              >
                <Sun size={12} aria-hidden="true" />
                {relightGizmoVisible ? "隐藏画布 3D 追光手柄" : "画布拖拽 3D 光源定位"}
              </button>
              <span className="relight-gizmo-tip">拖拽定位 · 滚轮调深度 Z</span>
            </div>
          )}

          <div className="slider-stack">
            <OpticalSlider
              label="总光效强度"
              min={0}
              max={100}
              step={1}
              scale={1}
              defaultValue={defaultRelight.strength}
              disabled={relight.preset === "none"}
              value={relight.strength}
              onChange={(value) =>
                updateRelight({ strength: Math.round(value) }, "AI 重打光强度")
              }
            />
            <OpticalSlider
              label="全局冷暖色温"
              min={-100}
              max={100}
              step={1}
              scale={1}
              defaultValue={defaultRelight.warmth}
              disabled={relight.preset === "none"}
              value={relight.warmth}
              onChange={(value) =>
                updateRelight({ warmth: Math.round(value) }, "AI 重打光色温")
              }
            />
            <OpticalSlider
              label="暗部柔和补光"
              min={0}
              max={100}
              step={1}
              scale={1}
              defaultValue={defaultRelight.shadow_lift}
              disabled={relight.preset === "none"}
              value={relight.shadow_lift}
              onChange={(value) =>
                updateRelight({ shadow_lift: Math.round(value) }, "AI 重打光暗部补光")
              }
            />
            <OpticalSlider
              label="背景隔离保护"
              min={0}
              max={100}
              step={1}
              scale={1}
              defaultValue={defaultRelight.preserve_background}
              disabled={relight.preset === "none"}
              value={relight.preserve_background}
              hint="复用发丝主体抠图与 3D 深度保护背景不偏光"
              onChange={(value) =>
                updateRelight(
                  { preserve_background: Math.round(value) },
                  "AI 重打光背景隔离",
                )
              }
            />
            <OpticalSlider
              label="环境压暗（闪光压背景）"
              min={0}
              max={100}
              step={1}
              scale={1}
              defaultValue={defaultRelight.ambient_dim ?? 0}
              disabled={relight.preset === "none"}
              value={relight.ambient_dim ?? 0}
              hint="模拟机顶闪光灯高速快门压暗远景环境光，突出主体立体感"
              onChange={(value) =>
                updateRelight(
                  { ambient_dim: Math.round(value) },
                  "物理重打光环境压暗",
                )
              }
            />
            <OpticalSlider
              label="深度微阴影反差"
              min={0}
              max={100}
              step={1}
              scale={1}
              defaultValue={defaultRelight.shadow_contrast ?? 35}
              disabled={!isRelightDual3DMode(relight)}
              value={relight.shadow_contrast ?? 35}
              hint="仅 3D 物理灯/双灯追光模式生效：基于 3D 深度射线步进计算面颊与背景方向性微阴影"
              onChange={(value) =>
                updateRelight(
                  { shadow_contrast: Math.round(value) },
                  "物理重打光深度阴影反差",
                )
              }
            />
          </div>

          {relight.preset !== "none" && (
            <div className="relight-dual-box">
              <div className="edit-tabs relight-slot-tabs" role="group" aria-label="选择编辑的 3D 虚拟光源">
                <button
                  type="button"
                  aria-pressed={activeLightTab === "key"}
                  onClick={() => setActiveLightTab("key")}
                >
                  <Sun size={12} aria-hidden="true" /> 主光 ({keyLight.enabled ? `${Math.round(keyLight.intensity)}%` : "关"})
                </button>
                <button
                  type="button"
                  aria-pressed={activeLightTab === "rim"}
                  onClick={() => setActiveLightTab("rim")}
                >
                  <Sparkles size={12} aria-hidden="true" /> 轮廓/辅光 ({rimLight.enabled ? `${Math.round(rimLight.intensity)}%` : "关"})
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
                        `${event.target.checked ? "开启" : "关闭"} 3D ${activeLightTab === "key" ? "主光" : "轮廓/辅光"}`,
                      )
                    }
                  />
                  <span>启用{activeLightTab === "key" ? "主光" : "轮廓 / 辅光"}</span>
                </label>
                <span className="relight-coord-chip tnum">
                  方位 X {Math.round(currentLight.x * 100)}% · Y {Math.round(currentLight.y * 100)}%
                </span>
              </div>

              <div className="ai-relight-pills" role="group" aria-label="灯具塑光罩形状">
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
                          `切换灯具塑光罩：${mod.label}`,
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
                  label={activeLightTab === "key" ? "主光强度" : "轮廓/辅光强度"}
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
                      `调整 3D ${activeLightTab === "key" ? "主光" : "轮廓光"}强度`,
                    )
                  }
                />
                <OpticalSlider
                  label="光线柔硬度"
                  min={0}
                  max={100}
                  step={1}
                  scale={1}
                  defaultValue={currentLightDefault.softness ?? 55}
                  disabled={!currentLight.enabled}
                  value={currentLight.softness ?? currentLightDefault.softness ?? 55}
                  hint="低值偏机顶氙气硬光（反差强），高值偏大型八角柔光箱（明暗柔和包裹）"
                  onChange={(value) =>
                    updateLight(
                      activeLightTab,
                      { softness: Math.round(value) },
                      `调整 3D ${activeLightTab === "key" ? "主光" : "轮廓光"}柔硬度`,
                    )
                  }
                />
                <OpticalSlider
                  label="肌肤高光光泽"
                  min={0}
                  max={100}
                  step={1}
                  scale={1}
                  defaultValue={currentLightDefault.specular ?? 28}
                  disabled={!currentLight.enabled}
                  value={currentLight.specular ?? currentLightDefault.specular ?? 28}
                  hint="低频物理微表面高光，提升鼻梁与颧骨立体水光质感（不破坏原生毛孔）"
                  onChange={(value) =>
                    updateLight(
                      activeLightTab,
                      { specular: Math.round(value) },
                      `调整 3D ${activeLightTab === "key" ? "主光" : "轮廓光"}高光光泽`,
                    )
                  }
                />
                <OpticalSlider
                  label="3D 深度 / 仰角 (Z)"
                  min={0.05}
                  max={1.5}
                  step={0.01}
                  scale={1}
                  defaultValue={currentLightDefault.z}
                  disabled={!currentLight.enabled}
                  value={currentLight.z}
                  hint="越小越贴近侧逆轮廓光，越大越偏正前方柔光"
                  onChange={(value) =>
                    updateLight(
                      activeLightTab,
                      { z: Math.round(value * 100) / 100 },
                      `调整 3D ${activeLightTab === "key" ? "主光" : "轮廓光"}深度`,
                    )
                  }
                />
                <OpticalSlider
                  label="聚光锥角 (°)"
                  min={15}
                  max={120}
                  step={1}
                  scale={1}
                  defaultValue={currentLightDefault.cone_angle}
                  disabled={!currentLight.enabled}
                  value={currentLight.cone_angle}
                  hint="小锥角如束光筒聚光，大锥角如影棚八角柔光箱"
                  onChange={(value) =>
                    updateLight(
                      activeLightTab,
                      { cone_angle: Math.round(value) },
                      `调整 3D ${activeLightTab === "key" ? "主光" : "轮廓光"}锥角`,
                    )
                  }
                />
                <OpticalSlider
                  label="空间衰减范围"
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
                      `调整 3D ${activeLightTab === "key" ? "主光" : "轮廓光"}空间衰减`,
                    )
                  }
                />
                <OpticalSlider
                  label="单灯冷暖色温"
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
                      `调整 3D ${activeLightTab === "key" ? "主光" : "轮廓光"}色温`,
                    )
                  }
                />
                <OpticalSlider
                  label="单灯青 / 洋红色偏"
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
                      `调整 3D ${activeLightTab === "key" ? "主光" : "轮廓光"}色调`,
                    )
                  }
                />
              </div>

              <div className="relight-gel-row" role="group" aria-label="棚拍色光片快捷预设">
                <span className="relight-gel-label">色光片</span>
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
                        aria-label={`色光片：${swatch.label}`}
                        aria-pressed={active}
                        disabled={!currentLight.enabled}
                        title={swatch.label}
                        style={{ backgroundColor: swatch.preview }}
                        onClick={() =>
                          updateLight(
                            activeLightTab,
                            { color_hex: swatch.color },
                            `${activeLightTab === "key" ? "主光" : "轮廓光"}色光片：${swatch.label}`,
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
        summary="AI 画质修复（降噪 / 清晰化）"
      >
        <div className="ai-v42-box">
          <div className="ai-v42-head">
            <span>智能降噪 / 去模糊</span>
            <button
              type="button"
              className={`ai-mini-badge ${restoreSlot?.installed ? "ready" : "fallback"}`}
              onClick={onOpenModelCenter}
              title="点击打开 AI 模型中心管理 SCUNet / NAFNet 分块模型"
            >
              {restoreSlot?.installed
                ? `${restoreSlot.active_model_name ?? "Tiled ONNX"} 就绪`
                : "引导保真降噪回退"}
            </button>
          </div>
          <div className="ai-restore-mode-row" role="group" aria-label="AI 分块画质增强模式">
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
                      updateRestore({ mode: "off", strength: 0 }, "关闭 AI 分块画质挽救");
                    } else {
                      updateRestore(
                        {
                          mode: opt.id,
                          strength: restore.strength > 0 ? restore.strength : 60,
                        },
                        `开启 ${opt.label}`,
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
              label="去噪 / 去模糊强度"
              min={0}
              max={100}
              step={1}
              scale={1}
              defaultValue={defaultRestore.strength}
              disabled={restore.mode === "off"}
              value={restore.strength}
              onChange={(value) =>
                updateRestore({ strength: Math.round(value) }, "AI 画质挽救强度")
              }
            />
            <OpticalSlider
              label="皮肤微颗粒保护"
              min={0}
              max={100}
              step={1}
              scale={1}
              defaultValue={defaultRestore.detail_preserve}
              disabled={restore.mode !== "denoise"}
              value={restore.detail_preserve}
              hint="仅 AI 高感降噪模式生效：按比例回注高频微结构，避免降噪涂抹发蜡"
              onChange={(value) =>
                updateRestore({ detail_preserve: Math.round(value) }, "AI 细节保护比例")
              }
            />
          </div>

          <div className="ai-v42-divider" />

          <div className="ai-v42-head">
            <span>模糊人脸清晰化</span>
            <span className="ai-mini-badge ready">原图细节增强</span>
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
                    ? "开启 人脸清晰化"
                    : "关闭 人脸清晰化",
                )
              }
            />
            <span>增强面部细节</span>
          </label>
          <p className="ai-v42-hint">
            仅推荐模糊、轻度跑焦或微信低清压缩图开启；清晰原片建议关闭以保持 100% 原生像素。
          </p>
          <div className="slider-stack">
            <OpticalSlider
              label="原貌保真度"
              min={0.65}
              max={0.95}
              step={0.01}
              scale={1}
              defaultValue={defaultRestore.face_restore_fidelity}
              disabled={!restore.face_restore_enabled}
              value={restore.face_restore_fidelity}
              hint="数值越高越贴近本人真实五官特征"
              onChange={(value) =>
                updateRestore(
                  { face_restore_fidelity: Math.round(value * 100) / 100 },
                  "调整原貌保真度",
                )
              }
            />
            <OpticalSlider
              label="人脸挽救混合强度"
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
                  "调整糊片人脸挽救强度",
                )
              }
            />
          </div>
        </div>
      </CollapsibleDetails>
    </>
  );
}

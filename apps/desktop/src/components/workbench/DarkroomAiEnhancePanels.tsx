import { RELIGHT_PRESETS, RESTORE_MODES } from "../../services/parameterRegistry";
import { defaultRelightSettings, defaultRestoreSettings } from "../../services/recipes";
import { OpticalSlider } from "../OpticalSlider";
import type {
  AccelerationStatus,
  RelightSettings,
  RestoreSettings,
  WorkbenchRecipe,
} from "../../types/api";

export interface DarkroomAiEnhancePanelsProps {
  recipe: WorkbenchRecipe;
  acceleration: AccelerationStatus | null;
  onOpenModelCenter?: () => void;
  onChange: (recipe: WorkbenchRecipe, label?: string) => void;
}

export function DarkroomAiEnhancePanels({
  recipe,
  acceleration,
  onOpenModelCenter,
  onChange,
}: DarkroomAiEnhancePanelsProps) {
  const settings = recipe.adjustments;

  const relight: RelightSettings = {
    ...defaultRelightSettings(),
    ...(settings.relight ?? {}),
  };
  const defaultRelight = defaultRelightSettings();
  const relightSlot = acceleration?.slots?.relight;
  const updateRelight = (patch: Partial<RelightSettings>, label: string) =>
    onChange(
      {
        ...recipe,
        adjustments: { ...settings, relight: { ...relight, ...patch } },
      },
      label,
    );

  const restore: RestoreSettings = {
    ...defaultRestoreSettings(),
    ...(settings.restore ?? {}),
  };
  const defaultRestore = defaultRestoreSettings();
  const restoreSlot = acceleration?.slots?.restore;
  const faceRestoreSlot = acceleration?.slots?.face_restore;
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
      <details
        className="edit-subdetails ai-v42-panel"
        open={relight.preset !== "none"}
      >
        <summary>AI 低频重打光（100% 保留毛孔）</summary>
        <div className="ai-v42-box">
          <div className="ai-v42-head">
            <span>低频光照比值场</span>
            <button
              type="button"
              className={`ai-mini-badge ${relightSlot?.installed ? "ready" : "fallback"}`}
              onClick={onOpenModelCenter}
              title="点击打开 AI 模型中心管理 3D 法线/重打光模型"
            >
              {relightSlot?.installed
                ? `${relightSlot.active_model_name ?? "3D 法线 ONNX"} 就绪`
                : "Depth 物理法线回退"}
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
                      updateRelight({ preset: "none", strength: 0 }, "关闭 AI 低频重打光");
                    } else {
                      updateRelight(
                        {
                          preset: item.id,
                          strength: relight.strength > 0 ? relight.strength : 55,
                        },
                        `AI 低频重打光：${item.label}`,
                      );
                    }
                  }}
                >
                  {item.label}
                </button>
              );
            })}
          </div>
          <div className="slider-stack">
            <OpticalSlider
              label="光效强度"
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
              label="冷暖色温"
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
              hint="复用 BiRefNet 发丝抠图与 3D Depth 保护背景不偏光"
              onChange={(value) =>
                updateRelight(
                  { preserve_background: Math.round(value) },
                  "AI 重打光背景隔离",
                )
              }
            />
          </div>
        </div>
      </details>

      <details
        className="edit-subdetails ai-v42-panel"
        open={restore.mode !== "off" || restore.face_restore_enabled}
      >
        <summary>AI 高保真画质挽救（去噪 / 糊片）</summary>
        <div className="ai-v42-box">
          <div className="ai-v42-head">
            <span>动态分块去噪 / 去模糊</span>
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
              disabled={restore.mode === "off"}
              value={restore.detail_preserve}
              hint="按比例回注高频微结构，避免降噪涂抹发蜡"
              onChange={(value) =>
                updateRestore({ detail_preserve: Math.round(value) }, "AI 细节保护比例")
              }
            />
          </div>

          <div className="ai-v42-divider" />

          <div className="ai-v42-head">
            <span>糊片 / 微信低清人脸挽救</span>
            <button
              type="button"
              className={`ai-mini-badge ${faceRestoreSlot?.installed ? "ready" : "fallback"}`}
              onClick={onOpenModelCenter}
              title="点击打开 AI 模型中心管理 CodeFormer ONNX"
            >
              {faceRestoreSlot?.installed ? "CodeFormer 就绪" : "清晰度温和回退"}
            </button>
          </div>
          <label className="ai-depth-check">
            <input
              type="checkbox"
              checked={restore.face_restore_enabled}
              onChange={(event) =>
                updateRestore(
                  { face_restore_enabled: event.target.checked },
                  event.target.checked
                    ? "开启 CodeFormer 糊片人脸挽救"
                    : "关闭 CodeFormer 糊片人脸挽救",
                )
              }
            />
            <span>启用糊片人脸按需挽救（默认关闭）</span>
          </label>
          <p className="ai-v42-hint">
            仅推荐模糊、轻度跑焦或微信低清压缩图开启；清晰原片建议关闭以保持 100% 原生像素。
          </p>
          <div className="slider-stack">
            <OpticalSlider
              label="高保真防换脸权重 (w)"
              min={0.65}
              max={0.95}
              step={0.01}
              scale={1}
              defaultValue={defaultRestore.face_restore_fidelity}
              disabled={!restore.face_restore_enabled}
              value={restore.face_restore_fidelity}
              hint="越高越忠实原貌（默认 0.80 防换脸）"
              onChange={(value) =>
                updateRestore(
                  { face_restore_fidelity: Math.round(value * 100) / 100 },
                  "调整 CodeFormer 高保真权重 w",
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
      </details>
    </>
  );
}

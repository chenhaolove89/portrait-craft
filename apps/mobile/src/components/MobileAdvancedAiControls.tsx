import React, { useState } from "react";
import {
  Eraser,
  ImagePlus,
  Lightbulb,
  Lock,
  Palette,
  Server,
  Trash2,
  Undo2,
} from "lucide-react";
import type {
  MobileComputeSource,
  MobileSceneAiSettings,
  RelightPresetId,
} from "../types/mobile";
import { PixCakeTickSlider } from "./PixCakeTickSlider";

export type EffectsSubMode = "heal" | "relight" | "color_match";

interface MobileAdvancedAiControlsProps {
  computeSource: MobileComputeSource;
  homeRigConnected: boolean;
  onRequestHomeRigMode: () => void;
  sceneAi: MobileSceneAiSettings;
  onChangeSceneAi: (updater: (prev: MobileSceneAiSettings) => MobileSceneAiSettings) => void;
  onResetSceneAi?: () => void;
  onPickColorMatchRef: () => void;
  isUploadingRef: boolean;
  spotHealActive: boolean;
  spotBrushSize: number;
  repairsCount: number;
  onToggleSpotHeal: () => void;
  onChangeSpotBrushSize: (size: number) => void;
  onUndoRepairStroke: () => void;
}

const RELIGHT_PRESETS: ReadonlyArray<{ id: RelightPresetId; label: string }> = [
  { id: "none", label: "关闭" },
  { id: "direct_flash", label: "机顶直闪" },
  { id: "softbox_key", label: "柔光箱" },
  { id: "octabox_beauty", label: "八角主光" },
  { id: "rim_contour", label: "条形轮廓" },
  { id: "ring_fill", label: "环形眼神光" },
  { id: "soft_fill", label: "柔光" },
  { id: "studio_left", label: "左主光" },
  { id: "studio_right", label: "右轮廓" },
  { id: "top_rim", label: "顶发丝" },
  { id: "warm_sunset", label: "暖逆光" },
];

export const MobileAdvancedAiControls: React.FC<MobileAdvancedAiControlsProps> = ({
  computeSource,
  homeRigConnected,
  onRequestHomeRigMode,
  sceneAi,
  onChangeSceneAi,
  onResetSceneAi,
  onPickColorMatchRef,
  isUploadingRef,
  spotHealActive,
  spotBrushSize,
  repairsCount,
  onToggleSpotHeal,
  onChangeSpotBrushSize,
  onUndoRepairStroke,
}) => {
  const [subMode, setSubMode] = useState<EffectsSubMode>("heal");
  const [relightParam, setRelightParam] = useState<"strength" | "warmth">("strength");

  const relightActive = sceneAi.relightPreset !== "none" && sceneAi.relightStrength > 0;
  const colorMatchActive = Boolean(sceneAi.colorMatchRefPath);

  return (
    <div className="pc-pixcake-panel">
      <div className="pc-subbar-row">
        <div className="pc-subtabs" role="tablist" aria-label="光效与局部修复">
          <button
            type="button"
            role="tab"
            aria-selected={subMode === "heal"}
            className={`pc-subtab ${subMode === "heal" ? "is-active" : ""}`}
            onClick={() => setSubMode("heal")}
          >
            <Eraser size={12} />
            <span>祛痘笔</span>
            {repairsCount > 0 && <span className="pc-subtab-dot" />}
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={subMode === "relight"}
            className={`pc-subtab ${subMode === "relight" ? "is-active" : ""}`}
            onClick={() => {
              setSubMode("relight");
              if (spotHealActive) onToggleSpotHeal();
            }}
          >
            <Lightbulb size={12} />
            <span>3D补光</span>
            {relightActive && <span className="pc-subtab-dot" />}
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={subMode === "color_match"}
            className={`pc-subtab ${subMode === "color_match" ? "is-active" : ""}`}
            onClick={() => {
              setSubMode("color_match");
              if (spotHealActive) onToggleSpotHeal();
            }}
          >
            <Palette size={12} />
            <span>AI追色</span>
            {colorMatchActive && <span className="pc-subtab-dot" />}
          </button>
        </div>

        <button
          type="button"
          className={`pc-rig-micro-pill ${computeSource === "home_rig" ? "is-online" : ""}`}
          onClick={onRequestHomeRigMode}
        >
          {computeSource === "home_rig" ? <Server size={11} /> : <Lock size={11} />}
          <span>{computeSource === "home_rig" ? "电脑渲染" : homeRigConnected ? "切电脑" : "连电脑"}</span>
        </button>
      </div>

      {subMode === "heal" && (
        <div className="pc-heal-toolbar">
          <div className="pc-heal-row">
            <button
              type="button"
              className={`pc-chip-btn ${spotHealActive ? "pc-chip-accent" : ""}`}
              onClick={onToggleSpotHeal}
            >
              <Eraser size={13} />
              <span>{spotHealActive ? "点涂已开启（点击关闭）" : "开启手指点涂祛痘"}</span>
            </button>

            <div className="pc-inline-actions">
              <div className="pc-inline-pill-toggle" aria-label="画笔粗细">
                <button
                  type="button"
                  className={spotBrushSize < 0.025 ? "is-active" : ""}
                  onClick={() => onChangeSpotBrushSize(0.018)}
                >
                  细
                </button>
                <button
                  type="button"
                  className={spotBrushSize >= 0.025 && spotBrushSize < 0.05 ? "is-active" : ""}
                  onClick={() => onChangeSpotBrushSize(0.035)}
                >
                  中
                </button>
                <button
                  type="button"
                  className={spotBrushSize >= 0.05 ? "is-active" : ""}
                  onClick={() => onChangeSpotBrushSize(0.065)}
                >
                  粗
                </button>
              </div>
              <button
                type="button"
                className="pc-icon-btn pc-icon-btn-sm"
                disabled={repairsCount === 0}
                onClick={onUndoRepairStroke}
                title="撤销上一笔"
                aria-label="撤销上一笔"
              >
                <Undo2 size={13} />
              </button>
            </div>
          </div>

          <p className="pc-heal-hint">
            {repairsCount > 0
              ? `已记录 ${repairsCount} 处点涂消除标记，在画布涂抹痘印/杂物即可无损消除。`
              : "开启后直接在上方照片涂抹痘印、黑痣或杂物，连电脑显卡后无损消除。"}
          </p>
        </div>
      )}

      {subMode === "relight" && (
        <div className="pc-pixcake-stack">
          {relightParam === "strength" ? (
            <PixCakeTickSlider
              label="3D 补光强度"
              value={sceneAi.relightStrength}
              min={0}
              max={100}
              step={1}
              defaultValue={0}
              displayValue={`${Math.round(sceneAi.relightStrength)}%`}
              onChange={(val) =>
                onChangeSceneAi((prev) => ({
                  ...prev,
                  relightStrength: val,
                  relightPreset:
                    prev.relightPreset === "none" && val > 0 ? "soft_fill" : prev.relightPreset,
                }))
              }
              sectionResetLabel={relightActive && onResetSceneAi ? "关闭" : undefined}
              onResetSection={
                onResetSceneAi
                  ? () =>
                      onChangeSceneAi((prev) => ({
                        ...prev,
                        relightPreset: "none",
                        relightStrength: 0,
                        relightWarmth: 0,
                      }))
                  : undefined
              }
            />
          ) : (
            <PixCakeTickSlider
              label="光色冷暖"
              value={sceneAi.relightWarmth}
              min={-100}
              max={100}
              step={2}
              defaultValue={0}
              displayValue={`${sceneAi.relightWarmth > 0 ? "+" : ""}${Math.round(sceneAi.relightWarmth)}`}
              trackVariant="temp"
              onChange={(val) => onChangeSceneAi((prev) => ({ ...prev, relightWarmth: val }))}
            />
          )}

          <div className="pc-relight-row">
            <div className="pc-inline-pill-toggle">
              <button
                type="button"
                className={relightParam === "strength" ? "is-active" : ""}
                onClick={() => setRelightParam("strength")}
              >
                光强
              </button>
              <button
                type="button"
                className={relightParam === "warmth" ? "is-active" : ""}
                onClick={() => setRelightParam("warmth")}
              >
                冷暖
              </button>
            </div>
            <div className="pc-pill-scroller">
              {RELIGHT_PRESETS.map((p) => (
                <button
                  key={p.id}
                  type="button"
                  className={`pc-choice-pill ${sceneAi.relightPreset === p.id ? "is-active" : ""}`}
                  onClick={() =>
                    onChangeSceneAi((prev) => ({
                      ...prev,
                      relightPreset: p.id,
                      relightStrength:
                        p.id === "none" ? 0 : prev.relightStrength > 0 ? prev.relightStrength : 38,
                    }))
                  }
                >
                  {p.label}
                </button>
              ))}
            </div>
          </div>
        </div>
      )}

      {subMode === "color_match" && (
        <div className="pc-pixcake-stack">
          <PixCakeTickSlider
            label="AI 追色强度"
            value={sceneAi.colorMatchStrength}
            min={0}
            max={1}
            step={0.02}
            defaultValue={0.72}
            displayValue={`${Math.round(sceneAi.colorMatchStrength * 100)}%`}
            onChange={(val) => onChangeSceneAi((prev) => ({ ...prev, colorMatchStrength: val }))}
          />
          <div className="pc-colormatch-row">
            <button
              type="button"
              className="pc-chip-btn"
              disabled={!homeRigConnected || isUploadingRef}
              onClick={onPickColorMatchRef}
            >
              <ImagePlus size={13} />
              <span>
                {isUploadingRef
                  ? "上传中…"
                  : sceneAi.colorMatchRefName
                    ? sceneAi.colorMatchRefName.slice(0, 12)
                    : "选参考图"}
              </span>
            </button>
            {sceneAi.colorMatchRefPath && (
              <button
                type="button"
                className="pc-icon-btn pc-icon-btn-sm"
                title="清除参考样片"
                aria-label="清除参考样片"
                onClick={() =>
                  onChangeSceneAi((prev) => ({
                    ...prev,
                    colorMatchRefPath: null,
                    colorMatchRefName: null,
                  }))
                }
              >
                <Trash2 size={13} />
              </button>
            )}
            <label className="pc-check-pill">
              <input
                type="checkbox"
                checked={sceneAi.colorMatchProtectSkin}
                onChange={(e) =>
                  onChangeSceneAi((prev) => ({
                    ...prev,
                    colorMatchProtectSkin: e.target.checked,
                  }))
                }
              />
              <span>护肤色</span>
            </label>
          </div>
        </div>
      )}
    </div>
  );
};

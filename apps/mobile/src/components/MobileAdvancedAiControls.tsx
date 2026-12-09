import React, { useState } from "react";
import { ImagePlus, Lightbulb, Lock, Palette, Server, Trash2, UserCheck } from "lucide-react";
import type {
  MobileComputeSource,
  MobileReshapeStrengths,
  MobileSceneAiSettings,
  RelightPresetId,
} from "../types/mobile";

type SubMode = "reshape" | "relight" | "color_match";

interface MobileAdvancedAiControlsProps {
  computeSource: MobileComputeSource;
  homeRigConnected: boolean;
  onRequestHomeRigMode: () => void;
  selectedFaceIndex: number | null;
  reshape: MobileReshapeStrengths;
  onChangeReshape: (key: keyof MobileReshapeStrengths, value: number) => void;
  sceneAi: MobileSceneAiSettings;
  onChangeSceneAi: (updater: (prev: MobileSceneAiSettings) => MobileSceneAiSettings) => void;
  onPickColorMatchRef: () => void;
  isUploadingRef: boolean;
}

const RESHAPE_SLIDERS: ReadonlyArray<{
  key: keyof MobileReshapeStrengths;
  label: string;
  min: number;
  max: number;
}> = [
  { key: "jaw_slim", label: "瘦下颌线", min: 0, max: 1 },
  { key: "face_scale", label: "小脸 V 脸", min: -0.6, max: 0.6 },
  { key: "eye_size", label: "自然大眼", min: -0.5, max: 0.8 },
  { key: "nose_width", label: "瘦鼻翼", min: -0.6, max: 0.6 },
  { key: "smile_lift", label: "嘴角微笑", min: 0, max: 1 },
  { key: "hairline_height", label: "发际线微调", min: -0.6, max: 0.6 },
  { key: "hair_volume", label: "颅顶蓬松", min: 0, max: 1 },
  { key: "trapezius_slim", label: "去斜方肌 / 直角肩", min: 0, max: 1 },
  { key: "swan_neck", label: "天鹅颈", min: 0, max: 1 },
  { key: "waist_slim", label: "自然瘦腰", min: 0, max: 1 },
  { key: "arm_slim", label: "瘦手臂", min: 0, max: 1 },
  { key: "leg_slim", label: "瘦腿", min: 0, max: 1 },
  { key: "leg_length", label: "拉长美腿", min: -0.4, max: 0.8 },
];

const RELIGHT_PRESETS: ReadonlyArray<{ id: RelightPresetId; label: string }> = [
  { id: "none", label: "关闭" },
  { id: "soft_fill", label: "柔光补光" },
  { id: "studio_left", label: "左侧主光" },
  { id: "studio_right", label: "右侧轮廓" },
  { id: "top_rim", label: "顶部发丝光" },
  { id: "warm_sunset", label: "暖阳逆光" },
];

export const MobileAdvancedAiControls: React.FC<MobileAdvancedAiControlsProps> = ({
  computeSource,
  homeRigConnected,
  onRequestHomeRigMode,
  selectedFaceIndex,
  reshape,
  onChangeReshape,
  sceneAi,
  onChangeSceneAi,
  onPickColorMatchRef,
  isUploadingRef,
}) => {
  const [subMode, setSubMode] = useState<SubMode>("reshape");

  return (
    <div className="pc-portrait-panel">
      {computeSource !== "home_rig" && (
        <div className="pc-home-banner">
          <div className="pc-home-banner-text">
            {homeRigConnected ? <Server size={15} /> : <Lock size={15} />}
            <div>
              <strong>美型 / 3D 补光 / AI 仿色由家里电脑显卡执行</strong>
              <p>可先预调，连上家里电脑后立即出满血无损效果。</p>
            </div>
          </div>
          <button
            type="button"
            className="pc-btn pc-btn-accent pc-btn-sm"
            onClick={onRequestHomeRigMode}
          >
            {homeRigConnected ? "切换电脑算力" : "立即配对"}
          </button>
        </div>
      )}

      <div className="pc-sub-pills">
        <button
          type="button"
          className={`pc-assist-chip ${subMode === "reshape" ? "is-active-blue" : ""}`}
          onClick={() => setSubMode("reshape")}
        >
          <UserCheck size={13} />
          <span>五官·身材</span>
        </button>
        <button
          type="button"
          className={`pc-assist-chip ${subMode === "relight" ? "is-active-blue" : ""}`}
          onClick={() => setSubMode("relight")}
        >
          <Lightbulb size={13} />
          <span>3D 补光</span>
        </button>
        <button
          type="button"
          className={`pc-assist-chip ${subMode === "color_match" ? "is-active-blue" : ""}`}
          onClick={() => setSubMode("color_match")}
        >
          <Palette size={13} />
          <span>AI 仿色</span>
        </button>
      </div>

      {subMode === "reshape" && (
        <div className="pc-slider-list">
          {selectedFaceIndex !== null && (
            <div className="pc-face-scope-hint">
              当前仅针对 <strong>脸 #{selectedFaceIndex + 1}</strong> 独立微调美型
            </div>
          )}
          {RESHAPE_SLIDERS.map((item) => {
            const val = reshape[item.key];
            return (
              <label key={item.key} className="pc-slider-row">
                <div className="pc-slider-header">
                  <span
                    className="pc-slider-label"
                    onDoubleClick={() => onChangeReshape(item.key, 0)}
                    title="双击恢复默认"
                  >
                    {item.label}
                  </span>
                  <span className="pc-slider-val">
                    {val > 0 ? "+" : ""}
                    {Math.round(val * 100)}%
                  </span>
                </div>
                <input
                  type="range"
                  className="pc-range"
                  min={item.min}
                  max={item.max}
                  step={0.02}
                  value={val}
                  onChange={(e) => onChangeReshape(item.key, Number(e.target.value))}
                />
              </label>
            );
          })}
        </div>
      )}

      {subMode === "relight" && (
        <div className="pc-slider-list">
          <div className="pc-hsl-pills">
            {RELIGHT_PRESETS.map((p) => (
              <button
                key={p.id}
                type="button"
                className={`pc-hue-pill ${sceneAi.relightPreset === p.id ? "is-active" : ""}`}
                onClick={() =>
                  onChangeSceneAi((prev) => ({
                    ...prev,
                    relightPreset: p.id,
                    relightStrength:
                      p.id === "none" ? 0 : prev.relightStrength > 0 ? prev.relightStrength : 38,
                  }))
                }
              >
                <span>{p.label}</span>
              </button>
            ))}
          </div>

          <label className="pc-slider-row">
            <div className="pc-slider-header">
              <span className="pc-slider-label">虚拟光强度</span>
              <span className="pc-slider-val">{Math.round(sceneAi.relightStrength)}%</span>
            </div>
            <input
              type="range"
              className="pc-range"
              min={0}
              max={100}
              step={1}
              value={sceneAi.relightStrength}
              onChange={(e) =>
                onChangeSceneAi((prev) => ({
                  ...prev,
                  relightStrength: Number(e.target.value),
                  relightPreset:
                    prev.relightPreset === "none" && Number(e.target.value) > 0
                      ? "soft_fill"
                      : prev.relightPreset,
                }))
              }
            />
          </label>

          <label className="pc-slider-row">
            <div className="pc-slider-header">
              <span className="pc-slider-label">光色冷暖</span>
              <span className="pc-slider-val">
                {sceneAi.relightWarmth > 0 ? "+" : ""}
                {Math.round(sceneAi.relightWarmth)}
              </span>
            </div>
            <input
              type="range"
              className="pc-range pc-range-temp"
              min={-100}
              max={100}
              step={2}
              value={sceneAi.relightWarmth}
              onChange={(e) =>
                onChangeSceneAi((prev) => ({ ...prev, relightWarmth: Number(e.target.value) }))
              }
            />
          </label>
        </div>
      )}

      {subMode === "color_match" && (
        <div className="pc-slider-list">
          <div className="pc-colormatch-bar">
            <button
              type="button"
              className="pc-btn pc-btn-secondary pc-btn-sm"
              disabled={!homeRigConnected || isUploadingRef}
              onClick={onPickColorMatchRef}
            >
              <ImagePlus size={14} />
              <span>
                {isUploadingRef
                  ? "正在上传参考样片…"
                  : sceneAi.colorMatchRefName
                    ? `更换样片：${sceneAi.colorMatchRefName}`
                    : "选参考样片让电脑一键仿色"}
              </span>
            </button>
            {sceneAi.colorMatchRefPath && (
              <button
                type="button"
                className="pc-icon-btn pc-icon-sm"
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
                <Trash2 size={14} />
              </button>
            )}
          </div>

          <label className="pc-slider-row">
            <div className="pc-slider-header">
              <span className="pc-slider-label">AI 仿色浓度</span>
              <span className="pc-slider-val">
                {Math.round(sceneAi.colorMatchStrength * 100)}%
              </span>
            </div>
            <input
              type="range"
              className="pc-range"
              min={0}
              max={1}
              step={0.02}
              value={sceneAi.colorMatchStrength}
              onChange={(e) =>
                onChangeSceneAi((prev) => ({
                  ...prev,
                  colorMatchStrength: Number(e.target.value),
                }))
              }
            />
          </label>

          <label className="pc-check-row">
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
            <span>保护人像自然肤色（避免把人脸染偏色）</span>
          </label>
        </div>
      )}
    </div>
  );
};

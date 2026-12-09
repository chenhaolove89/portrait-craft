import React, { useState } from "react";
import {
  Activity,
  Brush,
  Eye,
  ImagePlus,
  Lightbulb,
  Lock,
  Maximize2,
  Minimize2,
  Palette,
  ScanFace,
  Server,
  Smile,
  Sparkles,
  Trash2,
  UserCheck,
} from "lucide-react";
import type {
  MobileComputeSource,
  MobileReshapeStrengths,
  MobileSceneAiSettings,
  RelightPresetId,
} from "../types/mobile";
import { PixCakeTickSlider } from "./PixCakeTickSlider";

type SubMode = "face_reshape" | "body_reshape" | "relight" | "color_match";

interface MobileAdvancedAiControlsProps {
  computeSource: MobileComputeSource;
  homeRigConnected: boolean;
  onRequestHomeRigMode: () => void;
  selectedFaceIndex: number | null;
  reshape: MobileReshapeStrengths;
  onChangeReshape: (key: keyof MobileReshapeStrengths, value: number) => void;
  sceneAi: MobileSceneAiSettings;
  onChangeSceneAi: (updater: (prev: MobileSceneAiSettings) => MobileSceneAiSettings) => void;
  onResetReshape?: () => void;
  onResetSceneAi?: () => void;
  onPickColorMatchRef: () => void;
  isUploadingRef: boolean;
}

interface ReshapeItemDef {
  key: keyof MobileReshapeStrengths;
  label: string;
  shortLabel: string;
  min: number;
  max: number;
  icon: React.ReactNode;
}

const FACE_RESHAPE_ITEMS: ReadonlyArray<ReshapeItemDef> = [
  { key: "jaw_slim", label: "瘦下颌线", shortLabel: "瘦下颌", min: 0, max: 1, icon: <ScanFace size={17} /> },
  { key: "face_scale", label: "小脸 V 脸", shortLabel: "小脸", min: -0.6, max: 0.6, icon: <Minimize2 size={17} /> },
  { key: "eye_size", label: "自然大眼", shortLabel: "大眼", min: -0.5, max: 0.8, icon: <Eye size={17} /> },
  { key: "nose_width", label: "瘦鼻翼", shortLabel: "瘦鼻翼", min: -0.6, max: 0.6, icon: <Activity size={17} /> },
  { key: "smile_lift", label: "嘴角微笑", shortLabel: "微笑", min: 0, max: 1, icon: <Smile size={17} /> },
  { key: "hairline_height", label: "发际线微调", shortLabel: "发际线", min: -0.6, max: 0.6, icon: <Brush size={17} /> },
  { key: "hair_volume", label: "颅顶蓬松", shortLabel: "蓬松颅顶", min: 0, max: 1, icon: <Sparkles size={17} /> },
];

const BODY_RESHAPE_ITEMS: ReadonlyArray<ReshapeItemDef> = [
  { key: "trapezius_slim", label: "去斜方肌 / 直角肩", shortLabel: "直角肩", min: 0, max: 1, icon: <UserCheck size={17} /> },
  { key: "swan_neck", label: "天鹅颈", shortLabel: "天鹅颈", min: 0, max: 1, icon: <Maximize2 size={17} /> },
  { key: "waist_slim", label: "自然瘦腰", shortLabel: "瘦腰", min: 0, max: 1, icon: <Minimize2 size={17} /> },
  { key: "arm_slim", label: "瘦手臂", shortLabel: "瘦手臂", min: 0, max: 1, icon: <Activity size={17} /> },
  { key: "leg_slim", label: "瘦腿", shortLabel: "瘦腿", min: 0, max: 1, icon: <Minimize2 size={17} /> },
  { key: "leg_length", label: "拉长美腿", shortLabel: "长腿", min: -0.4, max: 0.8, icon: <Maximize2 size={17} /> },
];

const RELIGHT_PRESETS: ReadonlyArray<{ id: RelightPresetId; label: string }> = [
  { id: "none", label: "关闭" },
  { id: "soft_fill", label: "柔光补光" },
  { id: "studio_left", label: "左侧主光" },
  { id: "studio_right", label: "右侧轮廓" },
  { id: "top_rim", label: "顶部发丝" },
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
  onResetReshape,
  onResetSceneAi,
  onPickColorMatchRef,
  isUploadingRef,
}) => {
  const [subMode, setSubMode] = useState<SubMode>("face_reshape");
  const [activeFaceKey, setActiveFaceKey] = useState<keyof MobileReshapeStrengths>("jaw_slim");
  const [activeBodyKey, setActiveBodyKey] = useState<keyof MobileReshapeStrengths>("waist_slim");
  const [relightParam, setRelightParam] = useState<"strength" | "warmth">("strength");

  const activeFaceDef =
    FACE_RESHAPE_ITEMS.find((item) => item.key === activeFaceKey) ?? FACE_RESHAPE_ITEMS[0];
  const activeBodyDef =
    BODY_RESHAPE_ITEMS.find((item) => item.key === activeBodyKey) ?? BODY_RESHAPE_ITEMS[0];

  const faceModifiedCount = FACE_RESHAPE_ITEMS.filter((i) => Math.abs(reshape[i.key]) > 1e-4).length;
  const bodyModifiedCount = BODY_RESHAPE_ITEMS.filter((i) => Math.abs(reshape[i.key]) > 1e-4).length;
  const relightActive = sceneAi.relightPreset !== "none" && sceneAi.relightStrength > 0;
  const colorMatchActive = Boolean(sceneAi.colorMatchRefPath);

  const renderReshapeGroup = (
    items: ReadonlyArray<ReshapeItemDef>,
    activeDef: ReshapeItemDef,
    onSelect: (k: keyof MobileReshapeStrengths) => void,
  ) => {
    const val = reshape[activeDef.key];
    const display = `${val > 0 ? "+" : ""}${Math.round(val * 100)}`;
    const sliderLabel =
      selectedFaceIndex !== null
        ? `脸#${selectedFaceIndex + 1} · ${activeDef.label}`
        : activeDef.label;

    return (
      <div className="pc-pixcake-stack">
        <PixCakeTickSlider
          label={sliderLabel}
          value={val}
          min={activeDef.min}
          max={activeDef.max}
          step={0.02}
          defaultValue={0}
          displayValue={display}
          onChange={(next) => onChangeReshape(activeDef.key, next)}
          sectionResetLabel={onResetReshape ? "重置美型" : undefined}
          onResetSection={onResetReshape}
        />
        <div className="pc-feature-strip" role="tablist" aria-label="美型功能选择">
          {items.map((item) => {
            const isSelected = item.key === activeDef.key;
            const itemVal = reshape[item.key];
            const isMod = Math.abs(itemVal) > 1e-4;
            return (
              <button
                key={item.key}
                type="button"
                role="tab"
                aria-selected={isSelected}
                className={`pc-feature-item ${isSelected ? "is-selected" : ""} ${isMod ? "is-modified" : ""}`}
                onClick={() => onSelect(item.key)}
                onDoubleClick={() => onChangeReshape(item.key, 0)}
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
    );
  };

  return (
    <div className="pc-pixcake-panel">
      {computeSource !== "home_rig" && (
        <div className="pc-compact-rig-bar">
          <span className="pc-compact-rig-copy">
            {homeRigConnected ? <Server size={13} /> : <Lock size={13} />}
            <span>
              {homeRigConnected
                ? "离线预调中 · 切家庭电脑显卡立即出满血美型与光效"
                : "美型/3D光效/仿色由家里电脑显卡执行，可先预调"}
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

      <div className="pc-subtabs" role="tablist" aria-label="美型与光效子分组">
        <button
          type="button"
          role="tab"
          aria-selected={subMode === "face_reshape"}
          className={`pc-subtab ${subMode === "face_reshape" ? "is-active" : ""}`}
          onClick={() => setSubMode("face_reshape")}
        >
          <ScanFace size={13} />
          <span>五官塑颜</span>
          {faceModifiedCount > 0 && <span className="pc-subtab-dot" />}
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={subMode === "body_reshape"}
          className={`pc-subtab ${subMode === "body_reshape" ? "is-active" : ""}`}
          onClick={() => setSubMode("body_reshape")}
        >
          <UserCheck size={13} />
          <span>全身美体</span>
          {bodyModifiedCount > 0 && <span className="pc-subtab-dot" />}
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={subMode === "relight"}
          className={`pc-subtab ${subMode === "relight" ? "is-active" : ""}`}
          onClick={() => setSubMode("relight")}
        >
          <Lightbulb size={13} />
          <span>3D 补光</span>
          {relightActive && <span className="pc-subtab-dot" />}
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={subMode === "color_match"}
          className={`pc-subtab ${subMode === "color_match" ? "is-active" : ""}`}
          onClick={() => setSubMode("color_match")}
        >
          <Palette size={13} />
          <span>AI 仿色</span>
          {colorMatchActive && <span className="pc-subtab-dot" />}
        </button>
      </div>

      {subMode === "face_reshape" &&
        renderReshapeGroup(FACE_RESHAPE_ITEMS, activeFaceDef, setActiveFaceKey)}

      {subMode === "body_reshape" &&
        renderReshapeGroup(BODY_RESHAPE_ITEMS, activeBodyDef, setActiveBodyKey)}

      {subMode === "relight" && (
        <div className="pc-pixcake-stack">
          {relightParam === "strength" ? (
            <PixCakeTickSlider
              label="3D 虚拟光强度"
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
              sectionResetLabel={onResetSceneAi ? "关闭补光" : undefined}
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
              label="3D 光色冷暖"
              value={sceneAi.relightWarmth}
              min={-100}
              max={100}
              step={2}
              defaultValue={0}
              displayValue={`${sceneAi.relightWarmth > 0 ? "+" : ""}${Math.round(sceneAi.relightWarmth)}`}
              trackVariant="temp"
              onChange={(val) =>
                onChangeSceneAi((prev) => ({ ...prev, relightWarmth: val }))
              }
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
            label="AI 仿色浓度"
            value={sceneAi.colorMatchStrength}
            min={0}
            max={1}
            step={0.02}
            defaultValue={0.72}
            displayValue={`${Math.round(sceneAi.colorMatchStrength * 100)}%`}
            onChange={(val) =>
              onChangeSceneAi((prev) => ({ ...prev, colorMatchStrength: val }))
            }
          />
          <div className="pc-colormatch-row">
            <button
              type="button"
              className="pc-chip-btn"
              disabled={!homeRigConnected || isUploadingRef}
              onClick={onPickColorMatchRef}
            >
              <ImagePlus size={14} />
              <span>
                {isUploadingRef
                  ? "上传参考样片中…"
                  : sceneAi.colorMatchRefName
                    ? `样片：${sceneAi.colorMatchRefName}`
                    : "选择参考样片一键追色"}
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
                <Trash2 size={14} />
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

import { t } from "../i18n";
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
  { id: "none", get label() { return t("light.off"); } },
  { id: "direct_flash", get label() { return t("light.flash"); } },
  { id: "softbox_key", get label() { return t("light.softbox"); } },
  { id: "octabox_beauty", get label() { return t("light.octabox"); } },
  { id: "rim_contour", get label() { return t("light.rim"); } },
  { id: "ring_fill", get label() { return t("light.ring"); } },
  { id: "soft_fill", get label() { return t("light.soft"); } },
  { id: "studio_left", get label() { return t("light.left"); } },
  { id: "studio_right", get label() { return t("light.right"); } },
  { id: "top_rim", get label() { return t("light.top"); } },
  { id: "warm_sunset", get label() { return t("light.warm"); } },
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
        <div className="pc-subtabs" role="tablist" aria-label={t("ai.tools")}>
          <button
            type="button"
            role="tab"
            aria-selected={subMode === "heal"}
            className={`pc-subtab ${subMode === "heal" ? "is-active" : ""}`}
            onClick={() => setSubMode("heal")}
          >
            <Eraser size={12} />
            <span>{t("ai.heal")}</span>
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
            <span>{t("ai.light")}</span>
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
            <span>{t("ai.match")}</span>
            {colorMatchActive && <span className="pc-subtab-dot" />}
          </button>
        </div>

        <button
          type="button"
          className={`pc-rig-micro-pill ${computeSource === "home_rig" ? "is-online" : ""}`}
          onClick={onRequestHomeRigMode}
        >
          {computeSource === "home_rig" ? <Server size={11} /> : <Lock size={11} />}
          <span>{computeSource === "home_rig" ? t("ai.render") : homeRigConnected ? t("ai.switch") : t("ai.connect")}</span>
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
              <span>{spotHealActive ? t("ai.healing") : t("ai.healStart")}</span>
            </button>

            <div className="pc-inline-actions">
              <div className="pc-inline-pill-toggle" aria-label={t("ai.size")}>
                <button
                  type="button"
                  className={spotBrushSize < 0.025 ? "is-active" : ""}
                  onClick={() => onChangeSpotBrushSize(0.018)}
                >
                  {t("ai.small")}</button>
                <button
                  type="button"
                  className={spotBrushSize >= 0.025 && spotBrushSize < 0.05 ? "is-active" : ""}
                  onClick={() => onChangeSpotBrushSize(0.035)}
                >
                  {t("ai.medium")}</button>
                <button
                  type="button"
                  className={spotBrushSize >= 0.05 ? "is-active" : ""}
                  onClick={() => onChangeSpotBrushSize(0.065)}
                >
                  {t("ai.large")}</button>
              </div>
              <button
                type="button"
                className="pc-icon-btn pc-icon-btn-sm"
                disabled={repairsCount === 0}
                onClick={onUndoRepairStroke}
                title={t("ai.undo")}
                aria-label={t("ai.undo")}
              >
                <Undo2 size={13} />
              </button>
            </div>
          </div>

          <p className="pc-heal-hint">
            {repairsCount > 0
              ? t("ai.marked", { count: repairsCount })
              : t("ai.help")}
          </p>
        </div>
      )}

      {subMode === "relight" && (
        <div className="pc-pixcake-stack">
          {relightParam === "strength" ? (
            <PixCakeTickSlider
              label={t("light.strength")}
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
              sectionResetLabel={relightActive && onResetSceneAi ? t("light.off") : undefined}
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
              label={t("light.warmth")}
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
                {t("light.power")}</button>
              <button
                type="button"
                className={relightParam === "warmth" ? "is-active" : ""}
                onClick={() => setRelightParam("warmth")}
              >
                {t("light.tone")}</button>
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
            label={t("ai.matchStrength")}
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
                  ? t("upload.busy")
                  : sceneAi.colorMatchRefName
                    ? sceneAi.colorMatchRefName.slice(0, 12)
                    : t("ai.reference")}
              </span>
            </button>
            {sceneAi.colorMatchRefPath && (
              <button
                type="button"
                className="pc-icon-btn pc-icon-btn-sm"
                title={t("ai.clear")}
                aria-label={t("ai.clear")}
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
              <span>{t("ai.skin")}</span>
            </label>
          </div>
        </div>
      )}
    </div>
  );
};

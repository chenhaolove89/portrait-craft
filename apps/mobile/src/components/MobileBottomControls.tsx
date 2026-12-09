import React from "react";
import {
  Aperture,
  Camera,
  ChevronLeft,
  ChevronRight,
  FileUp,
  FlipHorizontal2,
  Grid3X3,
  ScanEye,
  Sliders,
  Sparkles,
  Sun,
  Video,
} from "lucide-react";
import type { SonyUsbStatus } from "../services/sonyUsbCamera";
import { buildPresetPreviewFilter } from "../services/xmpMobile";
import type { MobilePreset, MonitorAssistSettings } from "../types/mobile";

/** Minimalist 3-tab workspace navigation: Tether · Presets · Retouch (coming later). */
export type ControlTab = "tether" | "presets" | "retouch";
export type NextPhotoEffectMode = "sync_previous" | "project_preset" | "original";
export type ImportFormatMode = "raw_and_jpeg" | "jpeg_only" | "raw_only";

const NEXT_EFFECT_LABELS: Record<NextPhotoEffectMode, string> = {
  sync_previous: "同步上一张照片的效果",
  project_preset: "套用项目默认预设",
  original: "仅保留原图",
};

const IMPORT_FORMAT_LABELS: Record<ImportFormatMode, string> = {
  raw_and_jpeg: "RAW + JPEG",
  jpeg_only: "JPEG",
  raw_only: "RAW",
};

export interface MobileBottomControlsProps {
  activeTab: ControlTab;
  onTabChange: (tab: ControlTab) => void;
  drawerCollapsed: boolean;
  onToggleDrawerCollapsed: () => void;
  onBackFromBar: () => void;
  presets: readonly MobilePreset[];
  activePresetId: string | null;
  previewThumbUrl?: string | null;
  onApplyPreset: (preset: MobilePreset) => void;
  onClearPreset: () => void;
  onImportXmpClick: () => void;
  sonyUsbStatus: SonyUsbStatus;
  liveMonitorOpen: boolean;
  assist: MonitorAssistSettings;
  onToggleAssist: (key: keyof MonitorAssistSettings) => void;
  onToggleLiveMonitor: () => void;
  onConnectSonyUsb: () => void;
  onTriggerShutter: () => void;
  nextPhotoEffect: NextPhotoEffectMode;
  onCycleNextPhotoEffect: () => void;
  followLatestPhoto: boolean;
  onToggleFollowLatestPhoto: () => void;
  importFormat: ImportFormatMode;
  onCycleImportFormat: () => void;
}

export const MobileBottomControls: React.FC<MobileBottomControlsProps> = ({
  activeTab,
  onTabChange,
  drawerCollapsed,
  onToggleDrawerCollapsed,
  onBackFromBar,
  presets,
  activePresetId,
  previewThumbUrl,
  onApplyPreset,
  onClearPreset,
  onImportXmpClick,
  sonyUsbStatus,
  liveMonitorOpen,
  assist,
  onToggleAssist,
  onToggleLiveMonitor,
  onConnectSonyUsb,
  onTriggerShutter,
  nextPhotoEffect,
  onCycleNextPhotoEffect,
  followLatestPhoto,
  onToggleFollowLatestPhoto,
  importFormat,
  onCycleImportFormat,
}) => {
  const activePreset = presets.find((p) => p.id === activePresetId) ?? null;
  const thumbSrc = previewThumbUrl || "/assets/sample-portrait.jpg";

  const isCameraConnected = sonyUsbStatus.pcRemoteActive;
  const cameraDisplayName = isCameraConnected
    ? sonyUsbStatus.model || "OTG 相机"
    : sonyUsbStatus.model || "未连接相机";
  const tetherStatusNote = !isCameraConnected
    ? sonyUsbStatus.lastError ||
      (sonyUsbStatus.state !== "idle" ? sonyUsbStatus.hintMessage : "")
    : sonyUsbStatus.lastError ||
      (sonyUsbStatus.protocolMode === "generic_ptp"
        ? "已开启拍一张传一张（按相机机身快门自动导原片）"
        : "");

  const handleTabPress = (tab: ControlTab) => {
    if (tab === activeTab && drawerCollapsed) {
      onToggleDrawerCollapsed();
      return;
    }
    if (drawerCollapsed) {
      onToggleDrawerCollapsed();
    }
    onTabChange(tab);
  };

  return (
    <section className={`pc-pixcake-sheet ${drawerCollapsed ? "is-collapsed" : ""}`} aria-label="联机与预设面板">
      {/* Reference Image 1 Centered Short Handle Bar (Collapse/Expand) */}
      <button
        type="button"
        className="pc-sheet-handle-hit"
        onClick={onToggleDrawerCollapsed}
        aria-label={drawerCollapsed ? "展开面板" : "收起面板"}
      >
        <span className="pc-sheet-handle-bar" />
      </button>

      {!drawerCollapsed && (
        <div className={`pc-drawer-body pc-drawer-body-${activeTab}`}>
          {/* Tab 1: Reference Image 1 PixCake Tether Settings Panel */}
          {activeTab === "tether" && (
            <div className="pc-tether-sheet">
              <div className="pc-camera-header-row">
                <div className="pc-camera-identity">
                  <strong className="pc-camera-name">{cameraDisplayName}</strong>
                  <span className={`pc-conn-tag ${isCameraConnected ? "is-connected" : ""}`}>
                    {isCameraConnected
                      ? "已连接"
                      : sonyUsbStatus.state === "connecting"
                        ? "连接中"
                        : "未连接"}
                  </span>
                </div>

                <div className="pc-camera-quick-actions">
                  {isCameraConnected ? (
                    <>
                      <button
                        type="button"
                        className={`pc-mini-pill ${liveMonitorOpen ? "is-active" : ""}`}
                        onClick={onToggleLiveMonitor}
                      >
                        <Video size={12} />
                        <span>{liveMonitorOpen ? "看照片" : "取景"}</span>
                      </button>
                      <button
                        type="button"
                        className="pc-mini-pill is-shutter"
                        onClick={onTriggerShutter}
                      >
                        <Aperture size={12} />
                        <span>快门</span>
                      </button>
                    </>
                  ) : (
                    <>
                      <button
                        type="button"
                        className="pc-mini-pill is-accent"
                        onClick={onConnectSonyUsb}
                      >
                        <span>连接相机</span>
                      </button>
                      <button
                        type="button"
                        className={`pc-mini-pill ${liveMonitorOpen ? "is-active" : ""}`}
                        onClick={onToggleLiveMonitor}
                      >
                        <Video size={12} />
                        <span>取景</span>
                      </button>
                    </>
                  )}
                </div>
              </div>

              {tetherStatusNote && (
                <p
                  className={`pc-tether-status-note ${sonyUsbStatus.lastError ? "is-error" : ""}`}
                  role="status"
                >
                  {tetherStatusNote}
                </p>
              )}

              {liveMonitorOpen && (
                <div className="pc-live-assist-bar">
                  <button
                    type="button"
                    className={`pc-assist-chip ${assist.focusPeaking ? "is-on" : ""}`}
                    onClick={() => onToggleAssist("focusPeaking")}
                  >
                    <ScanEye size={12} />
                    <span>峰值</span>
                  </button>
                  <button
                    type="button"
                    className={`pc-assist-chip ${assist.zebra ? "is-on" : ""}`}
                    onClick={() => onToggleAssist("zebra")}
                  >
                    <Sun size={12} />
                    <span>斑马</span>
                  </button>
                  <button
                    type="button"
                    className={`pc-assist-chip ${assist.grid ? "is-on" : ""}`}
                    onClick={() => onToggleAssist("grid")}
                  >
                    <Grid3X3 size={12} />
                    <span>网格</span>
                  </button>
                  <button
                    type="button"
                    className={`pc-assist-chip ${assist.mirror ? "is-on" : ""}`}
                    onClick={() => onToggleAssist("mirror")}
                  >
                    <FlipHorizontal2 size={12} />
                    <span>镜像</span>
                  </button>
                </div>
              )}

              {/* Reference Image 1 Items ⑦ ⑧ ⑨: 3 Sleek Setting Rows */}
              <div className="pc-setting-rows">
                <button
                  type="button"
                  className="pc-setting-row"
                  onClick={onCycleNextPhotoEffect}
                >
                  <span className="pc-setting-key">下一张照片的效果</span>
                  <span className="pc-setting-val">
                    <span>{NEXT_EFFECT_LABELS[nextPhotoEffect]}</span>
                    <ChevronRight size={14} />
                  </span>
                </button>

                <button
                  type="button"
                  className="pc-setting-row"
                  onClick={onToggleFollowLatestPhoto}
                >
                  <span className="pc-setting-key">预览设置</span>
                  <span className="pc-setting-val">
                    <span>{followLatestPhoto ? "定位到最新的照片" : "保持当前照片"}</span>
                    <ChevronRight size={14} />
                  </span>
                </button>

                <button
                  type="button"
                  className="pc-setting-row"
                  onClick={onCycleImportFormat}
                >
                  <span className="pc-setting-key">导入照片的格式</span>
                  <span className="pc-setting-val">
                    <span>{IMPORT_FORMAT_LABELS[importFormat]}</span>
                    <ChevronRight size={14} />
                  </span>
                </button>
              </div>
            </div>
          )}

          {/* Tab 2: Presets Strip */}
          {activeTab === "presets" && (
            <div className="pc-pixcake-panel">
              <div className="pc-preset-toolbar">
                <span className="pc-panel-title">{activePreset ? activePreset.name : "原图"}</span>
                <button type="button" className="pc-mini-pill" onClick={onImportXmpClick}>
                  <FileUp size={12} />
                  <span>导入 XMP</span>
                </button>
              </div>

              <div className="pc-preset-strip">
                <button
                  type="button"
                  className={`pc-preset-card is-origin ${activePresetId === null ? "is-selected" : ""}`}
                  onClick={onClearPreset}
                >
                  <span className="pc-preset-cover">
                    <img
                      src={thumbSrc}
                      alt=""
                      loading="lazy"
                      className="pc-preset-thumb-img"
                    />
                    <span className="pc-preset-badge">原片</span>
                  </span>
                  <span className="pc-preset-name">原图</span>
                </button>
                {presets.map((preset) => {
                  const selected = preset.id === activePresetId;
                  return (
                    <button
                      key={preset.id}
                      type="button"
                      className={`pc-preset-card ${selected ? "is-selected" : ""}`}
                      onClick={() => onApplyPreset(preset)}
                    >
                      <span className="pc-preset-cover">
                        <img
                          src={thumbSrc}
                          alt=""
                          loading="lazy"
                          className="pc-preset-thumb-img"
                          style={{ filter: buildPresetPreviewFilter(preset.color) }}
                        />
                        <span className="pc-preset-badge">{preset.badge}</span>
                      </span>
                      <span className="pc-preset-name">{preset.name}</span>
                    </button>
                  );
                })}
              </div>
            </div>
          )}

          {/* Tab 3: Retouch (Coming Later) */}
          {activeTab === "retouch" && (
            <div className="pc-retouch-placeholder">
              <Sliders size={15} />
              <span>修图功能即将上线</span>
            </div>
          )}
        </div>
      )}

      {/* Reference Image 1 Bottom Bar: Back "<" + Tether · Presets · Retouch */}
      <nav className="pc-workspace-tabbar" aria-label="工作区导航">
        <button
          type="button"
          className="pc-bar-back-btn"
          onClick={onBackFromBar}
          aria-label="收起或返回"
          title="收起面板 / 返回首页"
        >
          <ChevronLeft size={18} />
        </button>

        <div className="pc-bar-tabs">
          <button
            type="button"
            className={`pc-bar-tab ${activeTab === "tether" && !drawerCollapsed ? "is-active" : ""}`}
            onClick={() => handleTabPress("tether")}
          >
            <Camera size={18} />
            <span>联机</span>
            {isCameraConnected && <span className="pc-bar-dot is-online" />}
          </button>

          <button
            type="button"
            className={`pc-bar-tab ${activeTab === "presets" && !drawerCollapsed ? "is-active" : ""}`}
            onClick={() => handleTabPress("presets")}
          >
            <Sparkles size={18} />
            <span>预设</span>
            {activePresetId !== null && <span className="pc-bar-dot" />}
          </button>

          <button
            type="button"
            className={`pc-bar-tab ${activeTab === "retouch" && !drawerCollapsed ? "is-active" : ""}`}
            onClick={() => handleTabPress("retouch")}
          >
            <Sliders size={18} />
            <span>修图</span>
          </button>
        </div>
      </nav>
    </section>
  );
};

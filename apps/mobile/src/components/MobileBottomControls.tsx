import React, { useMemo, useState } from "react";
import {
  Aperture,
  Camera,
  ChevronLeft,
  ChevronRight,
  Copy,
  Cpu,
  FileUp,
  FlipHorizontal2,
  Grid3X3,
  Loader2,
  ScanEye,
  Send,
  Sparkles,
  Sun,
  Video,
  Wifi,
} from "lucide-react";
import {
  formatCameraProtocolLabel,
  type SonyUsbStatus,
  type WirelessFtpStatus,
} from "../services/sonyUsbCamera";
import { buildPresetPreviewFilter } from "../services/xmpMobile";
import type {
  MobileComputeSource,
  MobilePreset,
  MobileV2PresetSelection,
  MonitorAssistSettings,
  RemoteWorkstationPresetV2,
} from "../types/mobile";

/** Minimalist 2-tab workspace navigation: Tether · Presets (with integrated home-rig retouching). */
export type ControlTab = "tether" | "presets";
export type NextPhotoEffectMode = "sync_previous" | "project_preset" | "original";
export type ImportFormatMode = "raw_and_jpeg" | "jpeg_only" | "raw_only";

type PresetSourceTab = "combo" | "scene" | "portrait" | "imported" | "offline";

const OFFLINE_CATEGORIES = ["全部", "胶片", "婚纱", "人像", "外景", "复古", "夜景"] as const;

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

function kindBadgeLabel(item: RemoteWorkstationPresetV2): string {
  if (!item.builtin) return "导入";
  if (item.child_safe) return "护童";
  if (item.kind === "combo") return "组合";
  if (item.kind === "portrait") return "人物";
  return "场景";
}

export interface MobileBottomControlsProps {
  activeTab: ControlTab;
  onTabChange: (tab: ControlTab) => void;
  drawerCollapsed: boolean;
  onToggleDrawerCollapsed: () => void;
  onBackFromBar: () => void;
  presets: readonly MobilePreset[];
  activePresetId: string | null;
  remotePresetsV2?: readonly RemoteWorkstationPresetV2[];
  activeV2Selection?: MobileV2PresetSelection | null;
  onApplyRemoteV2Preset?: (preset: RemoteWorkstationPresetV2) => void;
  homeRigConnected?: boolean;
  homeRigLabel?: string | null;
  hasActivePhoto?: boolean;
  hasRemotePhoto?: boolean;
  computeSource?: MobileComputeSource;
  isRenderingRemote?: boolean;
  isSendingToHost?: boolean;
  onSendCurrentPhotoToHost?: () => void;
  onToggleComputeSource?: () => void;
  onOpenHomeRigSheet?: () => void;
  previewThumbUrl?: string | null;
  onApplyPreset: (preset: MobilePreset) => void;
  onClearPreset: () => void;
  onImportXmpClick: () => void;
  sonyUsbStatus: SonyUsbStatus;
  wirelessFtpStatus?: WirelessFtpStatus | null;
  wirelessFtpSupported?: boolean;
  onToggleWirelessFtp?: () => void;
  onCopyWirelessFtpConfig?: () => void;
  onCopyCameraDiagnostics?: () => void;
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
  remotePresetsV2 = [],
  activeV2Selection = null,
  onApplyRemoteV2Preset,
  homeRigConnected = false,
  homeRigLabel = null,
  hasActivePhoto = false,
  hasRemotePhoto = false,
  computeSource = "offline_local",
  isRenderingRemote = false,
  isSendingToHost = false,
  onSendCurrentPhotoToHost,
  onToggleComputeSource,
  onOpenHomeRigSheet,
  previewThumbUrl,
  onApplyPreset,
  onClearPreset,
  onImportXmpClick,
  sonyUsbStatus,
  wirelessFtpStatus = null,
  wirelessFtpSupported = false,
  onToggleWirelessFtp,
  onCopyWirelessFtpConfig,
  onCopyCameraDiagnostics,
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
  const hasRemoteLibrary = homeRigConnected && remotePresetsV2.length > 0;
  const [sourceTab, setSourceTab] = useState<PresetSourceTab>("combo");
  const [offlineCategory, setOfflineCategory] = useState<string>("全部");

  const effectiveSourceTab: PresetSourceTab = hasRemoteLibrary ? sourceTab : "offline";

  const remoteCounts = useMemo(() => {
    let combo = 0;
    let scene = 0;
    let portrait = 0;
    let imported = 0;
    for (const item of remotePresetsV2) {
      if (!item.builtin) imported += 1;
      if (item.kind === "combo") combo += 1;
      else if (item.kind === "scene") scene += 1;
      else if (item.kind === "portrait") portrait += 1;
    }
    return { combo, scene, portrait, imported };
  }, [remotePresetsV2]);

  const visibleRemotePresets = useMemo(() => {
    if (!hasRemoteLibrary || effectiveSourceTab === "offline") return [];
    if (effectiveSourceTab === "imported") {
      return remotePresetsV2.filter((item) => !item.builtin);
    }
    return remotePresetsV2.filter((item) => item.kind === effectiveSourceTab);
  }, [hasRemoteLibrary, effectiveSourceTab, remotePresetsV2]);

  const visibleOfflinePresets = useMemo(() => {
    if (offlineCategory === "全部") return presets;
    return presets.filter(
      (p) => (p.category || p.badge) === offlineCategory || p.badge === offlineCategory,
    );
  }, [presets, offlineCategory]);

  const activePresetSummary = useMemo(() => {
    if (
      activeV2Selection &&
      (activeV2Selection.comboId || activeV2Selection.portraitId || activeV2Selection.sceneId)
    ) {
      const byId = new Map(remotePresetsV2.map((item) => [item.id, item]));
      if (activeV2Selection.comboId && byId.has(activeV2Selection.comboId)) {
        return byId.get(activeV2Selection.comboId)!.name;
      }
      const parts: string[] = [];
      if (activeV2Selection.portraitId) {
        parts.push(`人: ${byId.get(activeV2Selection.portraitId)?.name ?? "自定义"}`);
      }
      if (activeV2Selection.sceneId) {
        parts.push(`景: ${byId.get(activeV2Selection.sceneId)?.name ?? "自定义"}`);
      }
      if (parts.length > 0) return parts.join(" + ");
    }
    const localMatch = presets.find((p) => p.id === activePresetId);
    return localMatch ? localMatch.name : "原图";
  }, [activeV2Selection, remotePresetsV2, presets, activePresetId]);

  const isOriginalSelected =
    activePresetId === null &&
    !activeV2Selection?.comboId &&
    !activeV2Selection?.portraitId &&
    !activeV2Selection?.sceneId;

  const thumbSrc = previewThumbUrl || "/assets/sample-portrait.jpg";

  const isCameraConnected = sonyUsbStatus.pcRemoteActive;
  const isWirelessFtpRunning = Boolean(wirelessFtpStatus?.running);
  const protocolLabel = formatCameraProtocolLabel(sonyUsbStatus);
  const cameraDisplayName = isCameraConnected
    ? sonyUsbStatus.model || "OTG 相机"
    : sonyUsbStatus.model || "未连接相机";
  const tetherStatusNote = !isCameraConnected
    ? sonyUsbStatus.lastError ||
      (isWirelessFtpRunning && sonyUsbStatus.state === "no_device"
        ? ""
        : sonyUsbStatus.state !== "idle"
          ? sonyUsbStatus.hintMessage || sonyUsbStatus.menuSetupTip
          : "")
    : sonyUsbStatus.lastError ||
      (sonyUsbStatus.protocolMode === "generic_ptp"
        ? "已开启拍一张传一张（按相机机身快门自动导原片）"
        : "");
  const showDiagAction =
    Boolean(onCopyCameraDiagnostics) &&
    (isCameraConnected ||
      sonyUsbStatus.state === "error" ||
      sonyUsbStatus.state === "need_pc_remote_menu" ||
      sonyUsbStatus.vendorId > 0);
  const primaryFtpIp = wirelessFtpStatus?.hostIps?.[0] ?? "";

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
    <section
      className={`pc-pixcake-sheet ${drawerCollapsed ? "is-collapsed" : ""}`}
      aria-label="联机与预设面板"
    >
      {/* Centered Short Handle Bar (Collapse/Expand) */}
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
          {/* Tab 1: Tether Settings Panel */}
          {activeTab === "tether" && (
            <div className="pc-tether-sheet">
              <div className="pc-camera-header-row">
                <div className="pc-camera-identity">
                  <strong className="pc-camera-name">{cameraDisplayName}</strong>
                  <span className={`pc-conn-tag ${isCameraConnected ? "is-connected" : ""}`}>
                    {isCameraConnected
                      ? `${protocolLabel} · 已连接`
                      : sonyUsbStatus.state === "connecting"
                        ? "连接中"
                        : "未连接"}
                  </span>
                </div>

                <div className="pc-camera-quick-actions">
                  {isCameraConnected ? (
                    <>
                      {sonyUsbStatus.supportsLiveView && (
                        <button
                          type="button"
                          className={`pc-mini-pill ${liveMonitorOpen ? "is-active" : ""}`}
                          onClick={onToggleLiveMonitor}
                        >
                          <Video size={12} />
                          <span>{liveMonitorOpen ? "看照片" : "取景"}</span>
                        </button>
                      )}
                      {sonyUsbStatus.supportsRemoteShutter && (
                        <button
                          type="button"
                          className="pc-mini-pill is-shutter"
                          onClick={onTriggerShutter}
                        >
                          <Aperture size={12} />
                          <span>快门</span>
                        </button>
                      )}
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

              {(tetherStatusNote || showDiagAction) && (
                <div className="pc-tether-note-row">
                  {tetherStatusNote && (
                    <p
                      className={`pc-tether-status-note ${sonyUsbStatus.lastError ? "is-error" : ""}`}
                      role="status"
                    >
                      {tetherStatusNote}
                    </p>
                  )}
                  {showDiagAction && onCopyCameraDiagnostics && (
                    <button
                      type="button"
                      className="pc-mini-pill pc-diag-pill"
                      onClick={onCopyCameraDiagnostics}
                      title="复制当前相机的 PTP 协议诊断信息（已脱敏）"
                    >
                      <Copy size={11} />
                      <span>诊断</span>
                    </button>
                  )}
                </div>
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

                {onToggleWirelessFtp && (
                  <div className={`pc-ftp-tether-card ${isWirelessFtpRunning ? "is-active" : ""}`}>
                    <button
                      type="button"
                      className="pc-setting-row pc-ftp-toggle-row"
                      onClick={onToggleWirelessFtp}
                    >
                      <span className="pc-setting-key pc-ftp-key">
                        <Wifi size={13} />
                        <span>无线 FTP 直传</span>
                      </span>
                      <span className="pc-setting-val">
                        <span className={isWirelessFtpRunning ? "pc-ftp-live-text" : ""}>
                          {isWirelessFtpRunning
                            ? `运行中 · 已收 ${wirelessFtpStatus?.receivedCount ?? 0} 张`
                            : wirelessFtpSupported
                              ? "未开启（全品牌免线）"
                              : "仅手机安装包支持"}
                        </span>
                        <ChevronRight size={14} />
                      </span>
                    </button>

                    {isWirelessFtpRunning && wirelessFtpStatus && (
                      <div className="pc-ftp-details">
                        <div className="pc-ftp-kv-grid">
                          <span>地址</span>
                          <strong>
                            {primaryFtpIp
                              ? `${primaryFtpIp}:${wirelessFtpStatus.port}`
                              : `请先开启手机热点或连 Wi-Fi（端口 ${wirelessFtpStatus.port}）`}
                          </strong>
                          <span>账号 / 密码</span>
                          <strong>
                            {wirelessFtpStatus.username} / {wirelessFtpStatus.password}
                          </strong>
                        </div>
                        {wirelessFtpStatus.lastError && (
                          <p className="pc-ftp-error">{wirelessFtpStatus.lastError}</p>
                        )}
                        <div className="pc-ftp-actions">
                          {onCopyWirelessFtpConfig && (
                            <button
                              type="button"
                              className="pc-mini-pill"
                              onClick={onCopyWirelessFtpConfig}
                            >
                              <Copy size={11} />
                              <span>复制 FTP 配置</span>
                            </button>
                          )}
                          <button
                            type="button"
                            className="pc-mini-pill"
                            onClick={onToggleWirelessFtp}
                          >
                            <span>关闭服务</span>
                          </button>
                        </div>
                      </div>
                    )}
                  </div>
                )}
              </div>
            </div>
          )}

          {/* Tab 2: Presets + Integrated Home-Rig Retouch Strip */}
          {activeTab === "presets" && (
            <div className="pc-pixcake-panel">
              {/* Integrated Home-Rig Compute Strip */}
              <div className="pc-host-retouch-bar">
                <div className="pc-host-retouch-meta">
                  <span className={`pc-host-dot ${homeRigConnected ? "is-online" : ""}`} />
                  <span className="pc-host-label">
                    {homeRigConnected
                      ? homeRigLabel
                        ? `主机精修 · ${homeRigLabel}`
                        : `主机精修 · 电脑 ${remotePresetsV2.length} 套预设`
                      : `离线预览 · ${presets.length} 套内置预设`}
                  </span>
                </div>

                <div className="pc-host-retouch-actions">
                  {homeRigConnected ? (
                    hasRemotePhoto ? (
                      <button
                        type="button"
                        className={`pc-mini-pill ${computeSource === "home_rig" ? "is-active" : ""}`}
                        onClick={onToggleComputeSource}
                        disabled={isRenderingRemote}
                      >
                        {isRenderingRemote ? (
                          <>
                            <Loader2 size={12} className="pc-spin" />
                            <span>主机精修中</span>
                          </>
                        ) : (
                          <>
                            <Cpu size={12} />
                            <span>{computeSource === "home_rig" ? "主机成片" : "切主机成片"}</span>
                          </>
                        )}
                      </button>
                    ) : hasActivePhoto && onSendCurrentPhotoToHost ? (
                      <button
                        type="button"
                        className="pc-mini-pill is-accent"
                        onClick={onSendCurrentPhotoToHost}
                        disabled={isSendingToHost}
                      >
                        {isSendingToHost ? (
                          <>
                            <Loader2 size={12} className="pc-spin" />
                            <span>发送中…</span>
                          </>
                        ) : (
                          <>
                            <Send size={12} />
                            <span>发回主机精修</span>
                          </>
                        )}
                      </button>
                    ) : (
                      <span className="pc-host-ready-hint">选预设即同步主机</span>
                    )
                  ) : (
                    onOpenHomeRigSheet && (
                      <button
                        type="button"
                        className="pc-mini-pill is-accent"
                        onClick={onOpenHomeRigSheet}
                      >
                        <Cpu size={12} />
                        <span>连接主机精修</span>
                      </button>
                    )
                  )}
                </div>
              </div>

              {/* Active Selection & Import XMP Toolbar */}
              <div className="pc-preset-toolbar">
                <span className="pc-panel-title" title={activePresetSummary}>
                  {activePresetSummary}
                </span>
                <button type="button" className="pc-mini-pill" onClick={onImportXmpClick}>
                  <FileUp size={12} />
                  <span>导入 XMP</span>
                </button>
              </div>

              {/* Source / Category Filter Chips */}
              <div className="pc-preset-filter-row" role="tablist" aria-label="预设分类">
                {hasRemoteLibrary ? (
                  <>
                    <button
                      type="button"
                      className={`pc-filter-chip ${effectiveSourceTab === "combo" ? "is-active" : ""}`}
                      onClick={() => setSourceTab("combo")}
                    >
                      一键组合 ({remoteCounts.combo})
                    </button>
                    <button
                      type="button"
                      className={`pc-filter-chip ${effectiveSourceTab === "scene" ? "is-active" : ""}`}
                      onClick={() => setSourceTab("scene")}
                    >
                      场景色调 ({remoteCounts.scene})
                    </button>
                    <button
                      type="button"
                      className={`pc-filter-chip ${effectiveSourceTab === "portrait" ? "is-active" : ""}`}
                      onClick={() => setSourceTab("portrait")}
                    >
                      人物精修 ({remoteCounts.portrait})
                    </button>
                    {remoteCounts.imported > 0 && (
                      <button
                        type="button"
                        className={`pc-filter-chip ${effectiveSourceTab === "imported" ? "is-active" : ""}`}
                        onClick={() => setSourceTab("imported")}
                      >
                        我的导入 ({remoteCounts.imported})
                      </button>
                    )}
                    <button
                      type="button"
                      className={`pc-filter-chip ${effectiveSourceTab === "offline" ? "is-active" : ""}`}
                      onClick={() => setSourceTab("offline")}
                    >
                      离线 ({presets.length})
                    </button>
                  </>
                ) : (
                  OFFLINE_CATEGORIES.map((cat) => (
                    <button
                      key={cat}
                      type="button"
                      className={`pc-filter-chip ${offlineCategory === cat ? "is-active" : ""}`}
                      onClick={() => setOfflineCategory(cat)}
                    >
                      {cat}
                    </button>
                  ))
                )}
              </div>

              {/* Horizontal Preset Cards */}
              <div className="pc-preset-strip">
                <button
                  type="button"
                  className={`pc-preset-card is-origin ${isOriginalSelected ? "is-selected" : ""}`}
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

                {effectiveSourceTab !== "offline"
                  ? visibleRemotePresets.map((item) => {
                      const selected =
                        item.id === activeV2Selection?.comboId ||
                        item.id === activeV2Selection?.portraitId ||
                        item.id === activeV2Selection?.sceneId;
                      return (
                        <button
                          key={item.id}
                          type="button"
                          className={`pc-preset-card ${selected ? "is-selected" : ""}`}
                          onClick={() => onApplyRemoteV2Preset?.(item)}
                          title={item.description || item.name}
                        >
                          <span className="pc-preset-cover">
                            <img
                              src={thumbSrc}
                              alt=""
                              loading="lazy"
                              className="pc-preset-thumb-img"
                              style={{
                                filter: buildPresetPreviewFilter(item.preview_color ?? {}),
                              }}
                            />
                            <span className="pc-preset-badge">{kindBadgeLabel(item)}</span>
                          </span>
                          <span className="pc-preset-name">{item.name}</span>
                        </button>
                      );
                    })
                  : visibleOfflinePresets.map((preset) => {
                      const selected =
                        preset.id === activePresetId &&
                        !activeV2Selection?.comboId &&
                        !activeV2Selection?.portraitId &&
                        !activeV2Selection?.sceneId;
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
        </div>
      )}

      {/* Minimalist 2-Tab Bottom Bar: Back "<" + Tether · Presets */}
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
            {(isCameraConnected || isWirelessFtpRunning) && (
              <span className="pc-bar-dot is-online" />
            )}
          </button>

          <button
            type="button"
            className={`pc-bar-tab ${activeTab === "presets" && !drawerCollapsed ? "is-active" : ""}`}
            onClick={() => handleTabPress("presets")}
          >
            <Sparkles size={18} />
            <span>预设</span>
            {!isOriginalSelected && <span className="pc-bar-dot" />}
          </button>
        </div>
      </nav>
    </section>
  );
};

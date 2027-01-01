import { t, useLocale } from "../i18n";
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
import { buildPresetPreviewFilter, OFFLINE_CATEGORIES, filterOfflinePresets } from "../services/xmpMobile";
import type {
  MobileComputeSource,
  OfflineCategory,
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

const nextEffectLabels = (): Record<NextPhotoEffectMode, string> => ({
  sync_previous: t("tether.previous"),
  project_preset: t("tether.preset"),
  original: t("tether.original"),
});

const IMPORT_FORMAT_LABELS: Record<ImportFormatMode, string> = {
  raw_and_jpeg: "RAW + JPEG",
  jpeg_only: "JPEG",
  raw_only: "RAW",
};

function kindBadgeLabel(item: RemoteWorkstationPresetV2): string {
  if (!item.builtin) return t("preset.imported");
  if (item.child_safe) return t("preset.child");
  if (item.kind === "combo") return t("preset.combo");
  if (item.kind === "portrait") return t("preset.person");
  return t("preset.scene");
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
  const locale = useLocale();
  const hasRemoteLibrary = homeRigConnected && remotePresetsV2.length > 0;
  const [sourceTab, setSourceTab] = useState<PresetSourceTab>("combo");
  const [offlineCategory, setOfflineCategory] = useState<OfflineCategory>("all");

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
    return filterOfflinePresets(presets, offlineCategory);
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
        parts.push(t("preset.personName", { name: byId.get(activeV2Selection.portraitId)?.name ?? t("preset.custom") }));
      }
      if (activeV2Selection.sceneId) {
        parts.push(t("preset.sceneName", { name: byId.get(activeV2Selection.sceneId)?.name ?? t("preset.custom") }));
      }
      if (parts.length > 0) return parts.join(" + ");
    }
    const localMatch = presets.find((p) => p.id === activePresetId);
    return localMatch ? localMatch.name : t("photo.original");
  }, [activeV2Selection, remotePresetsV2, presets, activePresetId, locale]);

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
    ? sonyUsbStatus.model || t("camera.otg")
    : sonyUsbStatus.model || t("camera.none");
  const tetherStatusNote = !isCameraConnected
    ? sonyUsbStatus.lastError ||
      (isWirelessFtpRunning && sonyUsbStatus.state === "no_device"
        ? ""
        : sonyUsbStatus.state !== "idle"
          ? sonyUsbStatus.hintMessage || sonyUsbStatus.menuSetupTip
          : "")
    : sonyUsbStatus.lastError ||
      (sonyUsbStatus.protocolMode === "generic_ptp"
        ? t("camera.autoImport")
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
      aria-label={t("tether.panel")}
    >
      {/* Centered Short Handle Bar (Collapse/Expand) */}
      <button
        type="button"
        className="pc-sheet-handle-hit"
        onClick={onToggleDrawerCollapsed}
        aria-label={drawerCollapsed ? t("tether.expand") : t("tether.collapse")}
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
                  {(isCameraConnected || sonyUsbStatus.model || sonyUsbStatus.state === "connecting") && (
                    <span className={`pc-conn-tag ${isCameraConnected ? "is-connected" : ""}`}>
                      {isCameraConnected
                        ? t("camera.protocolConnected", { protocol: protocolLabel })
                        : sonyUsbStatus.state === "connecting"
                          ? t("camera.connecting")
                          : t("camera.offline")}
                    </span>
                  )}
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
                          <span>{liveMonitorOpen ? t("camera.photos") : t("camera.finder")}</span>
                        </button>
                      )}
                      {sonyUsbStatus.supportsRemoteShutter && (
                        <button
                          type="button"
                          className="pc-mini-pill is-shutter"
                          onClick={onTriggerShutter}
                        >
                          <Aperture size={12} />
                          <span>{t("camera.shutter")}</span>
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
                        <span>{t("camera.connect")}</span>
                      </button>
                      <button
                        type="button"
                        className={`pc-mini-pill ${liveMonitorOpen ? "is-active" : ""}`}
                        onClick={onToggleLiveMonitor}
                      >
                        <Video size={12} />
                        <span>{t("camera.finder")}</span>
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
                      title={t("camera.copyDiagnostics")}
                    >
                      <Copy size={11} />
                      <span>{t("camera.diagnostics")}</span>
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
                    <span>{t("camera.peaking")}</span>
                  </button>
                  <button
                    type="button"
                    className={`pc-assist-chip ${assist.zebra ? "is-on" : ""}`}
                    onClick={() => onToggleAssist("zebra")}
                  >
                    <Sun size={12} />
                    <span>{t("camera.zebra")}</span>
                  </button>
                  <button
                    type="button"
                    className={`pc-assist-chip ${assist.grid ? "is-on" : ""}`}
                    onClick={() => onToggleAssist("grid")}
                  >
                    <Grid3X3 size={12} />
                    <span>{t("camera.grid")}</span>
                  </button>
                  <button
                    type="button"
                    className={`pc-assist-chip ${assist.mirror ? "is-on" : ""}`}
                    onClick={() => onToggleAssist("mirror")}
                  >
                    <FlipHorizontal2 size={12} />
                    <span>{t("camera.mirror")}</span>
                  </button>
                </div>
              )}

              <div className="pc-setting-rows">
                <button
                  type="button"
                  className="pc-setting-row"
                  onClick={onCycleNextPhotoEffect}
                >
                  <span className="pc-setting-key">{t("tether.effect")}</span>
                  <span className="pc-setting-val">
                    <span>{nextEffectLabels()[nextPhotoEffect]}</span>
                    <ChevronRight size={14} />
                  </span>
                </button>

                <button
                  type="button"
                  className="pc-setting-row"
                  onClick={onToggleFollowLatestPhoto}
                >
                  <span className="pc-setting-key">{t("tether.preview")}</span>
                  <span className="pc-setting-val">
                    <span>{followLatestPhoto ? t("tether.latest") : t("tether.stay")}</span>
                    <ChevronRight size={14} />
                  </span>
                </button>

                <button
                  type="button"
                  className="pc-setting-row"
                  onClick={onCycleImportFormat}
                >
                  <span className="pc-setting-key">{t("tether.format")}</span>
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
                        <span>{t("ftp.title")}</span>
                      </span>
                      <span className="pc-setting-val">
                        <span className={isWirelessFtpRunning ? "pc-ftp-live-text" : ""}>
                          {isWirelessFtpRunning
                            ? t("ftp.running", { count: wirelessFtpStatus?.receivedCount ?? 0 })
                            : wirelessFtpSupported
                              ? t("ftp.disabled")
                              : t("ftp.androidOnly")}
                        </span>
                        <ChevronRight size={14} />
                      </span>
                    </button>

                    {isWirelessFtpRunning && wirelessFtpStatus && (
                      <div className="pc-ftp-details">
                        <div className="pc-ftp-kv-grid">
                          <span>{t("ftp.address")}</span>
                          <strong>
                            {primaryFtpIp
                              ? `${primaryFtpIp}:${wirelessFtpStatus.port}`
                              : t("ftp.enableWifi", { port: wirelessFtpStatus.port })}
                          </strong>
                          <span>{t("ftp.credentials")}</span>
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
                              <span>{t("ftp.copy")}</span>
                            </button>
                          )}
                          <button
                            type="button"
                            className="pc-mini-pill"
                            onClick={onToggleWirelessFtp}
                          >
                            <span>{t("ftp.stop")}</span>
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
                        ? t("rig.retouch", { name: homeRigLabel })
                        : t("preset.remoteCount", { count: remotePresetsV2.length })
                      : t("preset.localCount", { count: presets.length })}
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
                            <span>{t("rig.rendering")}</span>
                          </>
                        ) : (
                          <>
                            <Cpu size={12} />
                            <span>{computeSource === "home_rig" ? t("rig.result") : t("rig.showResult")}</span>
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
                            <span>{t("rig.sending")}</span>
                          </>
                        ) : (
                          <>
                            <Send size={12} />
                            <span>{t("rig.sendRetouch")}</span>
                          </>
                        )}
                      </button>
                    ) : (
                      <span className="pc-host-ready-hint">{t("preset.syncHint")}</span>
                    )
                  ) : (
                    onOpenHomeRigSheet && (
                      <button
                        type="button"
                        className="pc-mini-pill is-accent"
                        onClick={onOpenHomeRigSheet}
                      >
                        <Cpu size={12} />
                        <span>{t("rig.connectRetouch")}</span>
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
                  <span>{t("preset.import")}</span>
                </button>
              </div>

              {/* Source / Category Filter Chips */}
              <div className="pc-preset-filter-row" role="tablist" aria-label={t("preset.categories")}>
                {hasRemoteLibrary ? (
                  <>
                    <button
                      type="button"
                      className={`pc-filter-chip ${effectiveSourceTab === "combo" ? "is-active" : ""}`}
                      onClick={() => setSourceTab("combo")}
                    >
                      {t("preset.combos", { count: remoteCounts.combo })}
                    </button>
                    <button
                      type="button"
                      className={`pc-filter-chip ${effectiveSourceTab === "scene" ? "is-active" : ""}`}
                      onClick={() => setSourceTab("scene")}
                    >
                      {t("preset.scenes", { count: remoteCounts.scene })}
                    </button>
                    <button
                      type="button"
                      className={`pc-filter-chip ${effectiveSourceTab === "portrait" ? "is-active" : ""}`}
                      onClick={() => setSourceTab("portrait")}
                    >
                      {t("preset.portraits", { count: remoteCounts.portrait })}
                    </button>
                    {remoteCounts.imported > 0 && (
                      <button
                        type="button"
                        className={`pc-filter-chip ${effectiveSourceTab === "imported" ? "is-active" : ""}`}
                        onClick={() => setSourceTab("imported")}
                      >
                        {t("preset.imports", { count: remoteCounts.imported })}
                      </button>
                    )}
                    <button
                      type="button"
                      className={`pc-filter-chip ${effectiveSourceTab === "offline" ? "is-active" : ""}`}
                      onClick={() => setSourceTab("offline")}
                    >
                      {t("preset.offline", { count: presets.length })}
                    </button>
                  </>
                ) : (
                  OFFLINE_CATEGORIES.map((cat) => (
                    <button
                      key={t(`category.${cat}`)}
                      type="button"
                      className={`pc-filter-chip ${offlineCategory === cat ? "is-active" : ""}`}
                      onClick={() => setOfflineCategory(cat)}
                    >
                      {t(`category.${cat}`)}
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
                    <span className="pc-preset-badge">{t("preset.source")}</span>
                  </span>
                  <span className="pc-preset-name">{t("photo.original")}</span>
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
      <nav className="pc-workspace-tabbar" aria-label={t("workspace.nav")}>
        <button
          type="button"
          className="pc-bar-back-btn"
          onClick={onBackFromBar}
          aria-label={t("workspace.back")}
          title={t("workspace.backHome")}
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
            <span>{t("workspace.tether")}</span>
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
            <span>{t("workspace.presets")}</span>
            {!isOriginalSelected && <span className="pc-bar-dot" />}
          </button>
        </div>
      </nav>
    </section>
  );
};

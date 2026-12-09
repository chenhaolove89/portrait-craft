import React, { useEffect, useState } from "react";
import {
  CheckCircle2,
  Download,
  ExternalLink,
  Loader2,
  RefreshCw,
  ShieldAlert,
  Sparkles,
  X,
} from "lucide-react";
import {
  formatApkBytes,
  getNativeApkDownloadStatus,
  openApkUrlInBrowser,
  startNativeApkDownload,
  triggerNativeApkInstall,
  type MobileUpdateCheckResult,
} from "../services/mobileUpdater";
import {
  isSonyAndroidUsbSupported,
  type NativeApkUpdateStatus,
} from "../services/sonyUsbCamera";

interface MobileUpdateModalProps {
  open: boolean;
  onClose: () => void;
  updateResult: MobileUpdateCheckResult | null;
  checking: boolean;
  onCheckNow: () => void;
  onDismissVersion: (version: string) => void;
}

export const MobileUpdateModal: React.FC<MobileUpdateModalProps> = ({
  open,
  onClose,
  updateResult,
  checking,
  onCheckNow,
  onDismissVersion,
}) => {
  const isAndroidNative = isSonyAndroidUsbSupported();
  const [dlStatus, setDlStatus] = useState<NativeApkUpdateStatus | null>(null);
  const [installNotice, setInstallNotice] = useState<string | null>(null);
  const [needInstallPerm, setNeedInstallPerm] = useState(false);

  useEffect(() => {
    if (!open || !isAndroidNative) return;
    const initial = getNativeApkDownloadStatus();
    if (initial) setDlStatus(initial);
  }, [open, isAndroidNative]);

  useEffect(() => {
    if (!open || !isAndroidNative || dlStatus?.state !== "downloading") return;
    const timer = window.setInterval(() => {
      const next = getNativeApkDownloadStatus();
      if (!next) return;
      setDlStatus(next);
      if (next.state === "ready") {
        window.clearInterval(timer);
        const res = triggerNativeApkInstall();
        if (res?.status === "need_install_permission") {
          setNeedInstallPerm(true);
          setInstallNotice(
            res.message || "请在系统设置开启「允许安装未知应用」，返回后点击「继续安装」。",
          );
        } else if (res?.status === "installer_launched") {
          setNeedInstallPerm(false);
          setInstallNotice("已唤起安卓系统安装界面，确认后将覆盖升级并保留本地项目。");
        } else if (res?.error) {
          setInstallNotice(res.error);
        }
      }
    }, 280);
    return () => window.clearInterval(timer);
  }, [open, isAndroidNative, dlStatus?.state]);

  if (!open) return null;

  const apkSizeLabel = formatApkBytes(updateResult?.apkSizeBytes);
  const isDownloading = dlStatus?.state === "downloading";
  const isReady = dlStatus?.state === "ready";

  const handleStartInAppDownload = () => {
    if (!updateResult?.apkUrl) return;
    setInstallNotice(null);
    setNeedInstallPerm(false);
    if (!isAndroidNative) {
      openApkUrlInBrowser(updateResult.apkUrl);
      return;
    }
    const started = startNativeApkDownload(updateResult.apkUrl);
    if (started) {
      setDlStatus(started);
    } else {
      openApkUrlInBrowser(updateResult.apkUrl);
    }
  };

  const handleInstallReadyApk = () => {
    const res = triggerNativeApkInstall();
    if (!res) return;
    if (res.status === "need_install_permission") {
      setNeedInstallPerm(true);
      setInstallNotice(
        res.message || "请在系统设置中允许 Portrait Craft 安装应用更新，返回后再点一次「立即安装」。",
      );
    } else if (res.status === "installer_launched") {
      setNeedInstallPerm(false);
      setInstallNotice("已调起系统安装器，请点击「更新 / 安装」完成升级。");
    } else {
      setInstallNotice(res.error || "调起安装失败，请尝试下方浏览器直接下载。");
    }
  };

  return (
    <div className="pc-sheet-backdrop" role="dialog" aria-modal="true" aria-label="检查与安装软件更新">
      <div className="pc-sheet pc-update-sheet">
        <div className="pc-sheet-grabber" aria-hidden="true" />
        <header className="pc-sheet-header">
          <div className="pc-sheet-title">
            <Sparkles size={18} />
            <h2>软件更新 · Portrait Craft</h2>
          </div>
          <button type="button" className="pc-icon-btn" onClick={onClose} aria-label="关闭更新弹窗">
            <X size={18} />
          </button>
        </header>

        <div className="pc-sheet-body">
          <div className="pc-workflow-card">
            <div className="pc-node-head">
              <div>
                <strong>
                  {updateResult?.updateAvailable && updateResult.latestVersion
                    ? `发现新版本 v${updateResult.latestVersion}`
                    : `当前版本 v${updateResult?.currentVersion ?? "0.2.0"}`}
                </strong>
                <span className="pc-update-sub">
                  {updateResult?.publishedAt
                    ? `发布日期：${updateResult.publishedAt.slice(0, 10)}${apkSizeLabel ? ` · ${apkSizeLabel}` : ""}`
                    : "GitHub Releases 官方签名安装包"}
                </span>
              </div>
              <button
                type="button"
                className="pc-chip-btn"
                disabled={checking || isDownloading}
                onClick={onCheckNow}
              >
                <RefreshCw size={13} className={checking ? "pc-spin" : ""} />
                <span>{checking ? "检查中…" : "重新检查"}</span>
              </button>
            </div>

            {updateResult?.updateAvailable ? (
              <>
                <div className="pc-update-notes">{updateResult.releaseNotes}</div>

                {isDownloading && dlStatus && (
                  <div className="pc-update-progress-box">
                    <div className="pc-update-progress-head">
                      <span>正在应用内下载新版本 APK…</span>
                      <strong>{dlStatus.percent}%</strong>
                    </div>
                    <div className="pc-update-progress-track">
                      <div
                        className="pc-update-progress-fill"
                        style={{ width: `${Math.max(4, dlStatus.percent)}%` }}
                      />
                    </div>
                    <span className="pc-update-progress-meta">
                      {formatApkBytes(dlStatus.downloadedBytes) || "0 KB"}
                      {dlStatus.totalBytes > 0 ? ` / ${formatApkBytes(dlStatus.totalBytes)}` : ""}
                    </span>
                  </div>
                )}

                {dlStatus?.state === "error" && dlStatus.error && (
                  <div className="pc-feedback pc-feedback-error">{dlStatus.error}</div>
                )}

                {installNotice && (
                  <div
                    className={`pc-feedback ${needInstallPerm ? "pc-feedback-warn" : "pc-feedback-ok"}`}
                  >
                    {needInstallPerm ? <ShieldAlert size={14} /> : <CheckCircle2 size={14} />}
                    <span>{installNotice}</span>
                  </div>
                )}

                <div className="pc-update-actions">
                  {isReady ? (
                    <button
                      type="button"
                      className="pc-btn pc-btn-primary"
                      onClick={handleInstallReadyApk}
                    >
                      <Download size={16} />
                      <span>{needInstallPerm ? "已授权，立即安装更新" : "立即安装新版本 APK"}</span>
                    </button>
                  ) : (
                    <button
                      type="button"
                      className="pc-btn pc-btn-primary"
                      disabled={isDownloading}
                      onClick={handleStartInAppDownload}
                    >
                      {isDownloading ? (
                        <Loader2 size={16} className="pc-spin" />
                      ) : (
                        <Download size={16} />
                      )}
                      <span>
                        {isDownloading
                          ? `下载中 ${dlStatus?.percent ?? 0}%`
                          : isAndroidNative
                            ? `应用内一键下载并安装${apkSizeLabel ? ` (${apkSizeLabel})` : ""}`
                            : `下载最新 APK${apkSizeLabel ? ` (${apkSizeLabel})` : ""}`}
                      </span>
                    </button>
                  )}

                  <div className="pc-inline-actions">
                    <button
                      type="button"
                      className="pc-btn pc-btn-secondary pc-btn-sm"
                      onClick={() => openApkUrlInBrowser(updateResult.apkUrl)}
                    >
                      <ExternalLink size={14} />
                      <span>浏览器直下</span>
                    </button>
                    {updateResult.latestVersion && (
                      <button
                        type="button"
                        className="pc-btn pc-btn-secondary pc-btn-sm"
                        onClick={() => {
                          onDismissVersion(updateResult.latestVersion!);
                          onClose();
                        }}
                      >
                        <span>忽略此版本</span>
                      </button>
                    )}
                  </div>
                </div>
              </>
            ) : updateResult?.error ? (
              <div className="pc-feedback pc-feedback-error">{updateResult.error}</div>
            ) : (
              <div className="pc-feedback pc-feedback-ok">
                <CheckCircle2 size={14} />
                <span>当前已是最新版本（v{updateResult?.currentVersion ?? "0.2.0"}）。</span>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};

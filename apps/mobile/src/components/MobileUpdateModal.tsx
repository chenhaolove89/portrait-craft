import { t } from "../i18n";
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
            res.message || t("update.unknownSources"),
          );
        } else if (res?.status === "installer_launched") {
          setNeedInstallPerm(false);
          setInstallNotice(t("update.confirm"));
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
        res.message || t("update.allow"),
      );
    } else if (res.status === "installer_launched") {
      setNeedInstallPerm(false);
      setInstallNotice(t("update.installer"));
    } else {
      setInstallNotice(res.error || t("update.installFailed"));
    }
  };

  return (
    <div className="pc-sheet-backdrop" role="dialog" aria-modal="true" aria-label={t("update.dialog")}>
      <div className="pc-sheet pc-update-sheet">
        <div className="pc-sheet-grabber" aria-hidden="true" />
        <header className="pc-sheet-header">
          <div className="pc-sheet-title">
            <Sparkles size={18} />
            <h2>{t("update.title")}</h2>
          </div>
          <button type="button" className="pc-icon-btn" onClick={onClose} aria-label={t("update.close")}>
            <X size={18} />
          </button>
        </header>

        <div className="pc-sheet-body">
          <div className="pc-workflow-card">
            <div className="pc-node-head">
              <div>
                <strong>
                  {updateResult?.updateAvailable && updateResult.latestVersion
                    ? t("update.available", { version: updateResult.latestVersion })
                    : t("update.current", { version: updateResult?.currentVersion ?? "0.2.0" })}
                </strong>
                <span className="pc-update-sub">
                  {updateResult?.publishedAt
                    ? t("update.released", { date: updateResult.publishedAt.slice(0, 10), size: apkSizeLabel ? ` · ${apkSizeLabel}` : "" })
                    : t("update.signed")}
                </span>
              </div>
              <button
                type="button"
                className="pc-chip-btn"
                disabled={checking || isDownloading}
                onClick={onCheckNow}
              >
                <RefreshCw size={13} className={checking ? "pc-spin" : ""} />
                <span>{checking ? t("update.checking") : t("update.recheck")}</span>
              </button>
            </div>

            {updateResult?.updateAvailable ? (
              <>
                <div className="pc-update-notes">{updateResult.releaseNotes}</div>

                {isDownloading && dlStatus && (
                  <div className="pc-update-progress-box">
                    <div className="pc-update-progress-head">
                      <span>{t("update.downloading")}</span>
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
                      <span>{needInstallPerm ? t("update.continue") : t("update.install")}</span>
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
                          ? t("update.percent", { percent: dlStatus?.percent ?? 0 })
                          : isAndroidNative
                            ? t("update.downloadInstall", { size: apkSizeLabel ? ` (${apkSizeLabel})` : "" })
                            : t("update.downloadApk", { size: apkSizeLabel ? ` (${apkSizeLabel})` : "" })}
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
                      <span>{t("update.browser")}</span>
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
                        <span>{t("update.ignore")}</span>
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
                <span>{t("update.latestVersion", { version: updateResult?.currentVersion ?? "0.2.0" })}</span>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};

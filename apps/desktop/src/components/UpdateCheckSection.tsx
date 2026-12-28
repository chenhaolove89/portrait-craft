import { useEffect, useState } from "react";
import { Download, ExternalLink, RefreshCw } from "lucide-react";
import { formatAssetSize, openExternalReleaseUrl, updatesManagedByStore } from "../services/updater";
import type { UpdateCheckResult } from "../types/api";

export interface UpdateCheckSectionProps {
  currentVersion?: string;
  updateResult: UpdateCheckResult | null;
  checking: boolean;
  autoCheckEnabled: boolean;
  dismissedVersion: string | null;
  onToggleAutoCheck: (enabled: boolean) => void;
  onCheckNow: () => void;
  onDismissVersion: (version: string) => void;
  onNotice?: (message: string) => void;
}

export function UpdateCheckSection({
  currentVersion,
  updateResult,
  checking,
  autoCheckEnabled,
  dismissedVersion,
  onToggleAutoCheck,
  onCheckNow,
  onDismissVersion,
  onNotice,
}: UpdateCheckSectionProps) {
  const [openUrlError, setOpenUrlError] = useState<string | null>(null);
  const displayVersion = updateResult?.current_version || currentVersion || "0.1.0";
  const assetSize = formatAssetSize(updateResult?.recommended_asset_size_bytes);
  const downloadUrl = updateResult?.recommended_asset_url || updateResult?.release_url || "";
  const isDismissed = Boolean(
    updateResult?.update_available &&
    updateResult.latest_version &&
    dismissedVersion === updateResult.latest_version,
  );

  useEffect(() => {
    setOpenUrlError(null);
  }, [updateResult?.checked_at, updateResult?.latest_version]);

  if (updatesManagedByStore()) return null;

  async function handleOpenUrl(url: string, label: string) {
    setOpenUrlError(null);
    const ok = await openExternalReleaseUrl(url);
    if (!ok) {
      const msg = `无法自动打开${label}，请手动访问：${url}`;
      setOpenUrlError(msg);
      onNotice?.(msg);
    }
  }

  return (
    <div className="health-update-box" aria-label="软件版本与自动更新检查">
      <div className="health-update-head">
        <div>
          <strong>版本与自动更新</strong>
          <small className="health-update-ver">当前版本 v{displayVersion}</small>
        </div>
        <button
          type="button"
          className="btn btn-glass btn-xs"
          disabled={checking}
          onClick={onCheckNow}
        >
          <RefreshCw size={12} aria-hidden="true" /> {checking ? "正在检查…" : "检查更新"}
        </button>
      </div>

      <label className="health-update-toggle">
        <input
          type="checkbox"
          checked={autoCheckEnabled}
          onChange={(event) => onToggleAutoCheck(event.target.checked)}
        />
        启动时自动检查 GitHub 新版本（每 4 小时至多检查一次）
      </label>

      {updateResult?.update_available && updateResult.latest_version ? (
        <div className="health-update-card is-available" role="status">
          <div className="health-update-card-head">
            <strong>发现新版本 v{updateResult.latest_version}</strong>
            {updateResult.published_at && (
              <small>{updateResult.published_at.slice(0, 10)}</small>
            )}
          </div>
          {updateResult.release_notes && (
            <p className="health-update-notes">{updateResult.release_notes}</p>
          )}
          <div className="health-update-actions">
            <button
              type="button"
              className="btn btn-accent btn-xs"
              onClick={() => void handleOpenUrl(downloadUrl, "新版本下载链接")}
            >
              <Download size={12} aria-hidden="true" />{" "}
              {updateResult.recommended_asset_name
                ? `下载安装包${assetSize ? ` (${assetSize})` : ""}`
                : "前往下载新版本"}
            </button>
            {updateResult.recommended_asset_url && (
              <button
                type="button"
                className="btn btn-glass btn-xs"
                onClick={() => void handleOpenUrl(updateResult.release_url, "版本发布页")}
              >
                <ExternalLink size={12} aria-hidden="true" /> 查看发布说明
              </button>
            )}
            {!isDismissed && (
              <button
                type="button"
                className="link-btn"
                onClick={() => onDismissVersion(updateResult.latest_version!)}
              >
                忽略此版本
              </button>
            )}
          </div>
          {openUrlError && (
            <p className="health-hint-warn" role="alert">{openUrlError}</p>
          )}
        </div>
      ) : updateResult?.error ? (
        <p className="health-hint-warn">{updateResult.error}</p>
      ) : updateResult?.checked ? (
        <p className="health-hint-ok">
          当前已是最新版本（v{displayVersion}）。
        </p>
      ) : (
        <p className="health-update-idle">点击「检查更新」查看 GitHub Releases 最新离线安装包。</p>
      )}
    </div>
  );
}

import { errorDetail } from "../services/errorDetail";
import { tr } from "../i18n";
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
      const msg = tr("appSettingsDialog.couldNotOpenVisitManually", { label, url });
      setOpenUrlError(msg);
      onNotice?.(msg);
    }
  }

  return (
    <div className="health-update-box" aria-label={tr("updateCheckSection.versionAndAutomaticUpdates")}>
      <div className="health-update-head">
        <div>
          <strong>{tr("updateCheckSection.versionAndUpdates")}</strong>
          <small className="health-update-ver">{tr("appSettingsDialog.versionV")}{displayVersion}</small>
        </div>
        <button
          type="button"
          className="btn btn-glass btn-xs"
          disabled={checking}
          onClick={onCheckNow}
        >
          <RefreshCw size={12} aria-hidden="true" /> {checking ? tr("appSettingsDialog.checking") : tr("appSettingsDialog.checkForUpdates")}
        </button>
      </div>

      <label className="health-update-toggle">
        <input
          type="checkbox"
          checked={autoCheckEnabled}
          onChange={(event) => onToggleAutoCheck(event.target.checked)}
        />
        {tr("updateCheckSection.checkGithubOnStartupAtMost")}
      </label>

      {updateResult?.update_available && updateResult.latest_version ? (
        <div className="health-update-card is-available" role="status">
          <div className="health-update-card-head">
            <strong>{tr("appSettingsDialog.updateAvailableV")}{updateResult.latest_version}</strong>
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
              onClick={() => void handleOpenUrl(downloadUrl, tr("appSettingsDialog.updateLinks"))}
            >
              <Download size={12} aria-hidden="true" />{" "}
              {updateResult.recommended_asset_name
                ? tr("appSettingsDialog.downloadInstaller", { value: assetSize ? ` (${assetSize})` : "" })
                : tr("appSettingsDialog.getUpdate")}
            </button>
            {updateResult.recommended_asset_url && (
              <button
                type="button"
                className="btn btn-glass btn-xs"
                onClick={() => void handleOpenUrl(updateResult.release_url, tr("appSettingsDialog.releasePage"))}
              >
                <ExternalLink size={12} aria-hidden="true" /> {tr("updateCheckSection.viewReleaseNotes")}
              </button>
            )}
            {!isDismissed && (
              <button
                type="button"
                className="link-btn"
                onClick={() => onDismissVersion(updateResult.latest_version!)}
              >
                {tr("appSettingsDialog.skipThisVersion")}
              </button>
            )}
          </div>
          {openUrlError && (
            <p className="health-hint-warn" role="alert">{openUrlError}</p>
          )}
        </div>
      ) : updateResult?.error ? (
        <p className="health-hint-warn">{errorDetail(updateResult, updateResult.error).message}</p>
      ) : updateResult?.checked ? (
        <p className="health-hint-ok">
          {tr("appSettingsDialog.currentRelease", { version: displayVersion })}
        </p>
      ) : (
        <p className="health-update-idle">{tr("updateCheckSection.checkForUpdatesToGetThe")}</p>
      )}
    </div>
  );
}

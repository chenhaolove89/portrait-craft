import { tr, photoUnit } from "../i18n";
import { useEffect, useRef, useState } from "react";
import { Camera, Copy, Lock, MonitorPlay, Sparkles, Square, Wifi } from "lucide-react";
import { getFtpTetherStatus, startFtpTether, stopFtpTether } from "../services/client";
import { localizePresetName } from "../services/recipes";
import type { TetherLiveConfig } from "../services/useTetherAndDeliveryJobs";
import type { FtpTetherStatus, PresetConfig, TetherCapture, TetherSession } from "../types/api";
import { CollapsibleDetails } from "./workbench/CollapsibleDetails";

export interface TetherPanelProps {
  inputDir: string;
  outputDir: string;
  activeProjectId?: string;
  session: TetherSession | null;
  isStarting: boolean;
  presets?: readonly PresetConfig[];
  currentPresetName?: string;
  liveConfig?: TetherLiveConfig;
  lastCapture?: TetherCapture | null;
  defaultOpen?: boolean;
  onUpdateLiveConfig?: (
    patch: Partial<TetherLiveConfig>,
    options?: { relockCurrentRecipe?: boolean },
  ) => void;
  onStart: (
    watchDir: string,
    sessionDir: string,
    recursive: boolean,
    liveOverride?: Partial<TetherLiveConfig>,
  ) => void;
  onStop: () => void;
}

const DEFAULT_LIVE_CONFIG: TetherLiveConfig = {
  autoGrade: true,
  autoAdvance: true,
  gradeSource: "current_recipe",
};

export function cleanTetherDirInput(value: string): string {
  return value.trim().replace(/^"(.*)"$/, "$1").trim();
}

export function buildDefaultCapturesDir(outputDir: string): string {
  const trimmed = cleanTetherDirInput(outputDir).replace(/[\\/]+$/, "");
  if (!trimmed) return "";
  const sep = trimmed.includes("\\") && !trimmed.includes("/") ? "\\" : "/";
  return `${trimmed}${sep}captures`;
}

export function TetherPanel({
  inputDir,
  outputDir,
  activeProjectId,
  session,
  isStarting,
  presets = [],
  currentPresetName = "natural_portrait",
  liveConfig = DEFAULT_LIVE_CONFIG,
  lastCapture = null,
  defaultOpen = false,
  onUpdateLiveConfig,
  onStart,
  onStop,
}: TetherPanelProps) {
  const [panelOpen, setPanelOpen] = useState(() => defaultOpen || session?.status === "watching");
  const [watchDir, setWatchDir] = useState(() => (session?.status === "watching" && session.watch_dir) ? session.watch_dir : inputDir);
  const [sessionDir, setSessionDir] = useState(() =>
    (session?.status === "watching" && session.session_dir) ? session.session_dir : buildDefaultCapturesDir(outputDir),
  );
  const [recursive, setRecursive] = useState(false);
  const [ftpStatus, setFtpStatus] = useState<FtpTetherStatus | null>(null);
  const [ftpBusy, setFtpBusy] = useState(false);
  const [ftpNotice, setFtpNotice] = useState<string | null>(null);
  const watching = session?.status === "watching";
  const watchSyncGuardRef = useRef({ watching, sessionDir, activeSessionDir: session?.session_dir ?? "" });
  watchSyncGuardRef.current = { watching, sessionDir, activeSessionDir: session?.session_dir ?? "" };
  useEffect(() => {
    if (watching && session?.watch_dir) setWatchDir(session.watch_dir);
    if (watching && session?.session_dir) setSessionDir(session.session_dir);
  }, [watching, session?.watch_dir, session?.session_dir]);
  useEffect(() => {
    const { watching: isWatching, sessionDir: curSessionDir, activeSessionDir } = watchSyncGuardRef.current;
    if (isWatching) return;
    if (inputDir && (inputDir === curSessionDir || inputDir === activeSessionDir)) return;
    setWatchDir(inputDir);
  }, [inputDir]);
  useEffect(() => {
    if (watchSyncGuardRef.current.watching) return;
    setSessionDir(buildDefaultCapturesDir(outputDir));
  }, [outputDir]);

  const ftpPollSeqRef = useRef(0);
  const ftpToggleSeqRef = useRef(0);
  const ftpToggleInFlightRef = useRef(false);
  const mountedRef = useRef(true);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      ftpPollSeqRef.current += 1;
      ftpToggleSeqRef.current += 1;
      ftpToggleInFlightRef.current = false;
    };
  }, []);

  useEffect(() => {
    if (!panelOpen && !ftpStatus?.running) return;
    let cancelled = false;
    let timer: number | undefined;
    const runPoll = async () => {
      if (!ftpToggleInFlightRef.current) {
        const seq = ++ftpPollSeqRef.current;
        try {
          const st = await getFtpTetherStatus();
          if (!cancelled && mountedRef.current && !ftpToggleInFlightRef.current && ftpPollSeqRef.current === seq) {
            setFtpStatus(st);
          }
        } catch {
          // Ignore transient offline FTP probe failures.
        }
      }
      if (!cancelled && mountedRef.current && ftpStatus?.running) {
        timer = window.setTimeout(() => {
          void runPoll();
        }, 2500);
      }
    };
    void runPoll();
    return () => {
      cancelled = true;
      ftpPollSeqRef.current += 1;
      if (timer !== undefined) window.clearTimeout(timer);
    };
  }, [panelOpen, ftpStatus?.running]);

  const handleToggleFtp = async () => {
    if (ftpToggleInFlightRef.current) return;
    const seq = ++ftpToggleSeqRef.current;
    ftpPollSeqRef.current += 1;
    ftpToggleInFlightRef.current = true;
    setFtpBusy(true);
    setFtpNotice(null);
    try {
      if (ftpStatus?.running) {
        const stopped = await stopFtpTether();
        if (!mountedRef.current || ftpToggleSeqRef.current !== seq) return;
        ftpPollSeqRef.current += 1;
        setFtpStatus(stopped);
      } else {
        const effectiveWatchDir = cleanTetherDirInput(
          watching && session?.watch_dir ? session.watch_dir : watchDir,
        );
        const started = await startFtpTether({
          targetDir: effectiveWatchDir || undefined,
          projectId: activeProjectId ?? null,
        });
        if (!mountedRef.current || ftpToggleSeqRef.current !== seq) return;
        ftpPollSeqRef.current += 1;
        setFtpStatus(started);
      }
    } catch (err) {
      if (!mountedRef.current || ftpToggleSeqRef.current !== seq) return;
      setFtpNotice(err instanceof Error ? err.message : tr("tetherPanel.wirelessFtpFailed"));
    } finally {
      if (ftpToggleSeqRef.current === seq) {
        ftpToggleInFlightRef.current = false;
        if (mountedRef.current) setFtpBusy(false);
      }
    }
  };

  const handleCopyFtp = async () => {
    if (!ftpStatus) return;
    const ip = ftpStatus.host_ips[0] || tr("tetherPanel.lanIp");
    const text = tr("tetherPanel.hostPortUserPasswordPassivePasv", { ip, port: ftpStatus.port, username: ftpStatus.username, password: ftpStatus.password });
    try {
      await navigator.clipboard?.writeText(text);
      setFtpNotice(tr("tetherPanel.ftpSettingsCopied"));
    } catch {
      setFtpNotice(`${ip}:${ftpStatus.port} (${ftpStatus.username}/${ftpStatus.password})`);
    }
  };

  const statusLabel = session?.status === "watching"
    ? tr("tetherPanel.watching")
    : session?.status === "stopped"
      ? tr("tetherPanel.stopped")
      : session?.status === "error"
        ? tr("tetherPanel.connectionError")
        : "";
  const activePresetLabel = localizePresetName(currentPresetName, currentPresetName);
  const cleanWatchDir = cleanTetherDirInput(watchDir);
  const cleanSessionDir = cleanTetherDirInput(sessionDir);

  return (
    <CollapsibleDetails
      className="delivery-panel tether-panel"
      autoOpen={defaultOpen || watching || Boolean(ftpStatus?.running)}
      onOpenChange={setPanelOpen}
      summary={
        <>
          <Camera size={14} aria-hidden="true" /> {tr("tetherPanel.tetheredEditing")}
          {session && (
            <span className={`tether-summary-badge ${watching ? "is-live" : ""}`}>
              {watching ? tr("tetherPanel.live") + " " : ""}{tr("tetherPanel.imported")} {session.captured_count} {photoUnit(session.captured_count)}
            </span>
          )}
        </>
      }
    >

      <label className="field">
        <span>{tr("tetherPanel.cameraWatchFolder")}</span>
        <input
          aria-label={tr("tetherPanel.cameraWatchFolder")}
          value={watchDir}
          disabled={watching}
          onChange={(event) => setWatchDir(event.target.value)}
        />
      </label>

      <label className="field">
        <span>{tr("tetherPanel.captureFolder")}</span>
        <input
          aria-label={tr("tetherPanel.captureFolder")}
          value={sessionDir}
          disabled={watching}
          onChange={(event) => setSessionDir(event.target.value)}
        />
      </label>

      <label className="tether-recursive">
        <input
          type="checkbox"
          checked={recursive}
          disabled={watching}
          onChange={(event) => setRecursive(event.target.checked)}
        />{" "}
        {tr("tetherPanel.includeSubfolders")}
      </label>

      <div className="tether-live-card" aria-label={tr("tetherPanel.tetherSettings")}>
        <label className="tether-live-toggle">
          <input
            type="checkbox"
            checked={liveConfig.autoGrade}
            onChange={(event) => onUpdateLiveConfig?.({ autoGrade: event.target.checked })}
          />
          <Sparkles size={13} aria-hidden="true" />
          <span>{tr("tetherPanel.autoApplyRecipe")}</span>
        </label>

        {liveConfig.autoGrade && (
          <div className="tether-live-recipe-row">
            <label className="field">
              <span>{tr("tetherPanel.tetherRecipe")}</span>
              <select
                aria-label={tr("tetherPanel.tetherRecipe")}
                value={liveConfig.gradeSource}
                onChange={(event) => onUpdateLiveConfig?.({ gradeSource: event.target.value })}
              >
                <option value="current_recipe">{tr("tetherPanel.currentName", { name: activePresetLabel })}</option>
                {presets.map((preset) => (
                  <option key={preset.name} value={preset.name}>
                    {tr("tetherPanel.preset")} {localizePresetName(preset.name, preset.display_name)}
                  </option>
                ))}
              </select>
            </label>
            {liveConfig.gradeSource === "current_recipe" && onUpdateLiveConfig && (
              <button
                type="button"
                className="btn btn-glass btn-xs tether-lock-btn"
                title={tr("tetherPanel.useCurrentColorAndRetouchSettings")}
                onClick={() => onUpdateLiveConfig({ gradeSource: "current_recipe" }, { relockCurrentRecipe: true })}
              >
                <Lock size={11} aria-hidden="true" /> {tr("tetherPanel.lockCurrentRecipe2")}
              </button>
            )}
          </div>
        )}

        <label className="tether-live-toggle">
          <input
            type="checkbox"
            checked={liveConfig.autoAdvance}
            onChange={(event) => onUpdateLiveConfig?.({ autoAdvance: event.target.checked })}
          />
          <MonitorPlay size={13} aria-hidden="true" />
          <span>{tr("tetherPanel.autoAdvance")}</span>
        </label>
        <p className="tether-live-hint">
          {liveConfig.autoAdvance
            ? tr("tetherPanel.showEachNewEditAfterImport")
            : tr("tetherPanel.importAndApplySettingsInThe")}
        </p>
      </div>

      <div className="delivery-controls">
        <p className="delivery-note">{tr("tetherPanel.setYourCameraSoftwareToSave")}</p>
        <button
          type="button"
          className={`btn ${watching ? "btn-danger-soft" : "btn-secondary"}`}
          disabled={isStarting || (!watching && (!cleanWatchDir || !cleanSessionDir))}
          onClick={() => (watching ? onStop() : onStart(cleanWatchDir, cleanSessionDir, recursive, liveConfig))}
        >
          {watching ? <Square size={13} /> : <Camera size={13} />}
          {watching ? tr("tetherPanel.stopTethering") : isStarting ? tr("tetherPanel.starting") : tr("tetherPanel.startTethering")}
        </button>
      </div>

      {session && (
        <div className="delivery-status" role="status">
          <strong>{statusLabel}</strong> {tr("tetherPanel.imported2")} {session.captured_count} {photoUnit(session.captured_count)}
          {session.failed_count > 0 ? " " + tr("tetherPanel.failed", { failed_count: session.failed_count }) : ""}
          {session.auto_grade && (
            <span className="tether-status-chip">
              {tr("tetherPanel.autoEdit")} {localizePresetName(session.live_preset, session.live_preset || tr("tetherPanel.currentRecipe"))}
            </span>
          )}
          {lastCapture && (
            <div className="tether-last-capture">
              {tr("tetherPanel.latest")} {lastCapture.filename}
              {lastCapture.preview_warmed ? " " + tr("tetherPanel.firstPreviewReady") : ""}
            </div>
          )}
          {session.last_error && <span className="delivery-error">{session.last_error}</span>}
        </div>
      )}

      <div className="tether-live-card" aria-label={tr("tetherPanel.receiveWirelessFtp")}>
        <div className="tether-live-recipe-row">
          <span className="tether-live-toggle">
            <Wifi size={13} aria-hidden="true" />
            <strong>{tr("tetherPanel.cameraWiFiFtp")}</strong>
          </span>
          <button
            type="button"
            className={`btn btn-xs ${ftpStatus?.running ? "btn-danger-soft" : "btn-glass"}`}
            disabled={ftpBusy}
            onClick={() => void handleToggleFtp()}
          >
            {ftpBusy ? tr("communityPlazaView.processing") : ftpStatus?.running ? tr("tetherPanel.disableFtp") : tr("tetherPanel.enableFtp")}
          </button>
        </div>
        <p className="tether-live-hint">
          {ftpStatus?.running
            ? tr("tetherPanel.writeOnlyReceived", { received_count: ftpStatus.received_count, value: ftpStatus.last_filename ? " " + tr("tetherPanel.latest2", { last_filename: ftpStatus.last_filename }) : "" })
            : tr("tetherPanel.transferOverWiFiFromCanon")}
        </p>
        {ftpStatus?.running && (
          <div className="delivery-status" role="status">
            <div>
              <strong>
                {ftpStatus.host_ips[0] || tr("tetherPanel.localNetwork")}:{ftpStatus.port}
              </strong>{" "}
              {tr("tetherPanel.account")} <code>{ftpStatus.username}</code> {tr("tetherPanel.password")} <code>{ftpStatus.password}</code>
            </div>
            <button
              type="button"
              className="btn btn-glass btn-xs"
              onClick={() => void handleCopyFtp()}
            >
              <Copy size={11} aria-hidden="true" /> {tr("tetherPanel.copyCameraFtpSettings")}
            </button>
          </div>
        )}
        {(ftpNotice || ftpStatus?.last_error) && (
          <span className="delivery-error">{ftpNotice || ftpStatus?.last_error}</span>
        )}
      </div>
    </CollapsibleDetails>
  );
}

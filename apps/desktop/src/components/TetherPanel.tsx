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
      setFtpNotice(err instanceof Error ? err.message : "无线 FTP 操作失败");
    } finally {
      if (ftpToggleSeqRef.current === seq) {
        ftpToggleInFlightRef.current = false;
        if (mountedRef.current) setFtpBusy(false);
      }
    }
  };

  const handleCopyFtp = async () => {
    if (!ftpStatus) return;
    const ip = ftpStatus.host_ips[0] || "<本机局域网IP>";
    const text = `主机: ${ip}\n端口: ${ftpStatus.port}\n用户名: ${ftpStatus.username}\n密码: ${ftpStatus.password}\n模式: 被动(PASV)`;
    try {
      await navigator.clipboard?.writeText(text);
      setFtpNotice("已复制无线 FTP 配置");
    } catch {
      setFtpNotice(`${ip}:${ftpStatus.port} (${ftpStatus.username}/${ftpStatus.password})`);
    }
  };

  const statusLabel = session?.status === "watching"
    ? "监视中"
    : session?.status === "stopped"
      ? "已停止"
      : session?.status === "error"
        ? "连接异常"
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
          <Camera size={14} aria-hidden="true" /> 联机即拍即修
          {session && (
            <span className={`tether-summary-badge ${watching ? "is-live" : ""}`}>
              {watching ? "Live · " : ""}已导入 {session.captured_count} 张
            </span>
          )}
        </>
      }
    >

      <label className="field">
        <span>相机监视文件夹</span>
        <input
          aria-label="相机监视文件夹"
          value={watchDir}
          disabled={watching}
          onChange={(event) => setWatchDir(event.target.value)}
        />
      </label>

      <label className="field">
        <span>拍摄导入文件夹</span>
        <input
          aria-label="拍摄导入文件夹"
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
        包含子文件夹
      </label>

      <div className="tether-live-card" aria-label="联机即拍即修配置">
        <label className="tether-live-toggle">
          <input
            type="checkbox"
            checked={liveConfig.autoGrade}
            onChange={(event) => onUpdateLiveConfig?.({ autoGrade: event.target.checked })}
          />
          <Sparkles size={13} aria-hidden="true" />
          <span>自动套配方即拍即修</span>
        </label>

        {liveConfig.autoGrade && (
          <div className="tether-live-recipe-row">
            <label className="field">
              <span>联机精修配方</span>
              <select
                aria-label="联机精修配方"
                value={liveConfig.gradeSource}
                onChange={(event) => onUpdateLiveConfig?.({ gradeSource: event.target.value })}
              >
                <option value="current_recipe">锁定当前精修配方（{activePresetLabel}）</option>
                {presets.map((preset) => (
                  <option key={preset.name} value={preset.name}>
                    预设 · {localizePresetName(preset.name, preset.display_name)}
                  </option>
                ))}
              </select>
            </label>
            {liveConfig.gradeSource === "current_recipe" && onUpdateLiveConfig && (
              <button
                type="button"
                className="btn btn-glass btn-xs tether-lock-btn"
                title="将当前画布最新调色/美颜参数重新锁定为后续新片默认配方"
                onClick={() => onUpdateLiveConfig({ gradeSource: "current_recipe" }, { relockCurrentRecipe: true })}
              >
                <Lock size={11} aria-hidden="true" /> 锁定当前配方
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
          <span>新片自动上屏 (Auto-Advance)</span>
        </label>
        <p className="tether-live-hint">
          {liveConfig.autoAdvance
            ? "开启后，新片稳定入库并完成首帧预热后自动切屏展示成片。"
            : "关闭后，新片将静默入库并套用配方，绝不打断你正在精修的旧片画布。"}
        </p>
      </div>

      <div className="delivery-controls">
        <p className="delivery-note">将相机联机软件的保存路径设为监视文件夹，原片全程只读。</p>
        <button
          type="button"
          className={`btn ${watching ? "btn-danger-soft" : "btn-secondary"}`}
          disabled={isStarting || (!watching && (!cleanWatchDir || !cleanSessionDir))}
          onClick={() => (watching ? onStop() : onStart(cleanWatchDir, cleanSessionDir, recursive, liveConfig))}
        >
          {watching ? <Square size={13} /> : <Camera size={13} />}
          {watching ? "停止联机" : isStarting ? "正在启动…" : "开始联机即拍"}
        </button>
      </div>

      {session && (
        <div className="delivery-status" role="status">
          <strong>{statusLabel}</strong> · 已导入 {session.captured_count} 张
          {session.failed_count > 0 ? ` · 失败 ${session.failed_count} 张` : ""}
          {session.auto_grade && (
            <span className="tether-status-chip">
              即拍即修：{localizePresetName(session.live_preset, session.live_preset || "当前配方")}
            </span>
          )}
          {lastCapture && (
            <div className="tether-last-capture">
              最新成片：{lastCapture.filename}
              {lastCapture.preview_warmed ? " · 首帧已预热" : ""}
            </div>
          )}
          {session.last_error && <span className="delivery-error">{session.last_error}</span>}
        </div>
      )}

      <div className="tether-live-card" aria-label="无线 FTP 直传接收">
        <div className="tether-live-recipe-row">
          <span className="tether-live-toggle">
            <Wifi size={13} aria-hidden="true" />
            <strong>无线 FTP 相机直传</strong>
          </span>
          <button
            type="button"
            className={`btn btn-xs ${ftpStatus?.running ? "btn-danger-soft" : "btn-glass"}`}
            disabled={ftpBusy}
            onClick={() => void handleToggleFtp()}
          >
            {ftpBusy ? "处理中…" : ftpStatus?.running ? "关闭无线 FTP" : "开启无线 FTP"}
          </button>
        </div>
        <p className="tether-live-hint">
          {ftpStatus?.running
            ? `已运行（只写安全模式）· 已收 ${ftpStatus.received_count} 张${ftpStatus.last_filename ? ` · 最新 ${ftpStatus.last_filename}` : ""}`
            : "适用于佳能/尼康/索尼/富士/松下/徕卡机身 Wi-Fi 直传至当前工作区或项目。"}
        </p>
        {ftpStatus?.running && (
          <div className="delivery-status" role="status">
            <div>
              <strong>
                {ftpStatus.host_ips[0] || "本机局域网"}:{ftpStatus.port}
              </strong>{" "}
              · 账号 <code>{ftpStatus.username}</code> / 密码 <code>{ftpStatus.password}</code>
            </div>
            <button
              type="button"
              className="btn btn-glass btn-xs"
              onClick={() => void handleCopyFtp()}
            >
              <Copy size={11} aria-hidden="true" /> 复制相机 FTP 参数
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

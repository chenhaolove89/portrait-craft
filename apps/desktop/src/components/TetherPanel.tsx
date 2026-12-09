import { useEffect, useState } from "react";
import { Camera, Lock, MonitorPlay, Sparkles, Square } from "lucide-react";
import { localizePresetName } from "../services/recipes";
import type { TetherLiveConfig } from "../services/useTetherAndDeliveryJobs";
import type { PresetConfig, TetherCapture, TetherSession } from "../types/api";

export interface TetherPanelProps {
  inputDir: string;
  outputDir: string;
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

export function TetherPanel({
  inputDir,
  outputDir,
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
  const [watchDir, setWatchDir] = useState(inputDir);
  const [sessionDir, setSessionDir] = useState(`${outputDir}\\captures`);
  const [recursive, setRecursive] = useState(false);
  useEffect(() => setWatchDir(inputDir), [inputDir]);
  useEffect(() => setSessionDir(`${outputDir}\\captures`), [outputDir]);

  const watching = session?.status === "watching";
  const statusLabel = session?.status === "watching"
    ? "监视中"
    : session?.status === "stopped"
      ? "已停止"
      : session?.status === "error"
        ? "连接异常"
        : "";
  const activePresetLabel = localizePresetName(currentPresetName, currentPresetName);

  return (
    <details className="delivery-panel tether-panel" open={defaultOpen || watching}>
      <summary>
        <Camera size={14} aria-hidden="true" /> 联机即拍即修
        {session && (
          <span className={`tether-summary-badge ${watching ? "is-live" : ""}`}>
            {watching ? "Live · " : ""}已导入 {session.captured_count} 张
          </span>
        )}
      </summary>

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
          disabled={isStarting || (!watching && (!watchDir.trim() || !sessionDir.trim()))}
          onClick={() => (watching ? onStop() : onStart(watchDir, sessionDir, recursive, liveConfig))}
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
    </details>
  );
}

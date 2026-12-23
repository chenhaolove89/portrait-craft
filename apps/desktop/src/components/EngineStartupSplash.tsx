import { AlertTriangle, Check, RefreshCw, Server, Sparkles } from "lucide-react";

export type EngineStartupStage =
  | "loading_ui"
  | "booting"
  | "connecting"
  | "verifying"
  | "loading_workspace"
  | "ready"
  | "failed";

export interface EngineStartupSplashProps {
  stage: Exclude<EngineStartupStage, "ready">;
  /** Zero-based index (0..3) of the step that failed when `stage === "failed"`. */
  failedAtStep?: 0 | 1 | 2 | 3;
  isRemote?: boolean;
  endpoint?: string | null;
  engineVersion?: string | null;
  elapsedSec?: number;
  error?: string | null;
  diagnosticDetail?: string | null;
  logPath?: string | null;
  canRestartNative?: boolean;
  retrying?: boolean;
  onRetry?: () => void;
  onContinueOffline?: () => void;
}

interface StageMeta {
  stepIndex: 0 | 1 | 2 | 3;
  percent: number | null;
  headline: string;
  detail: string;
}

function getStartupSteps(isRemote: boolean): readonly string[] {
  return isRemote
    ? ["读取服务器配置", "连接远端服务", "校验引擎健康", "载入项目工作区"]
    : ["启动引擎进程", "连接本地端口", "校验引擎健康", "载入项目工作区"];
}

function resolveStageMeta(
  stage: Exclude<EngineStartupStage, "ready">,
  options: {
    isRemote: boolean;
    endpoint?: string | null;
    engineVersion?: string | null;
    elapsedSec: number;
    error?: string | null;
    failedAtStep: 0 | 1 | 2 | 3;
  },
): StageMeta {
  const { isRemote, endpoint, engineVersion, elapsedSec, error, failedAtStep } = options;

  switch (stage) {
    case "loading_ui":
      return {
        stepIndex: 0,
        percent: null,
        headline: "正在初始化暗房工作台…",
        detail: "正在加载界面模块与本地工作区配置",
      };
    case "booting":
      return {
        stepIndex: 0,
        percent: 26,
        headline: isRemote ? "正在读取远端服务器配置…" : "正在启动本地 AI 修图引擎…",
        detail: isRemote
          ? endpoint
            ? `准备连接 ${endpoint}`
            : "检查已保存的服务器连接信息"
          : elapsedSec >= 5
            ? "首次启动或更新后解压 AI 组件可能需要 10–30 秒，请稍候"
            : "正在后台静默拉起本地推理服务",
      };
    case "connecting":
      return {
        stepIndex: 1,
        percent: 54,
        headline: isRemote ? "正在连接远端修图服务器…" : "正在等待本地服务端口就绪…",
        detail: endpoint
          ? `等待 ${endpoint} 响应握手`
          : isRemote
            ? "正在建立与远端引擎的连接"
            : "等待本地服务完成端口监听",
      };
    case "verifying":
      return {
        stepIndex: 2,
        percent: 78,
        headline: "正在校验引擎健康状态…",
        detail: engineVersion
          ? `引擎 v${engineVersion} 已响应，正在检查核心工具`
          : "检查 RAW 解码、人像精修与硬件加速组件",
      };
    case "loading_workspace":
      return {
        stepIndex: 3,
        percent: 92,
        headline: "引擎已启动，正在载入项目工作区…",
        detail: engineVersion
          ? `引擎 v${engineVersion} 启动成功 · 正在读取项目列表`
          : "服务连接成功 · 正在读取项目列表",
      };
    case "failed":
      return {
        stepIndex: failedAtStep,
        percent: 0,
        headline: isRemote ? "未能连接到远端修图服务器" : "本地 AI 修图引擎启动未成功",
        detail: error || "服务未能在预期时间内响应，请重试或先进入离线界面排查设置。",
      };
  }
}

export function EngineStartupSplash({
  stage,
  failedAtStep = 1,
  isRemote = false,
  endpoint = null,
  engineVersion = null,
  elapsedSec = 0,
  error = null,
  diagnosticDetail = null,
  logPath = null,
  canRestartNative = false,
  retrying = false,
  onRetry,
  onContinueOffline,
}: EngineStartupSplashProps) {
  const isFailed = stage === "failed";
  const steps = getStartupSteps(isRemote);
  const meta = resolveStageMeta(stage, {
    isRemote,
    endpoint,
    engineVersion,
    elapsedSec,
    error,
    failedAtStep,
  });

  return (
    <div
      className={`startup-splash-root ${isFailed ? "is-failed" : ""}`}
      data-startup-stage={stage}
    >
      <div className="startup-splash-ambient" aria-hidden="true" />

      <section className="startup-splash-card" aria-label="PortraitCraft 启动状态">
        <div className="startup-emblem-wrap">
          {isFailed ? (
            <div className="startup-emblem-ring is-failed" aria-hidden="true" />
          ) : (
            <div className="startup-emblem-ring is-spinning" aria-hidden="true" />
          )}
          <div className="startup-emblem-core">
            <img
              src="/assets/logo-mark.svg"
              alt=""
              width={52}
              height={52}
              className="startup-emblem-logo"
            />
            {isFailed && (
              <span className="startup-emblem-alert-badge" aria-hidden="true">
                <AlertTriangle size={13} />
              </span>
            )}
          </div>
        </div>

        <header className="startup-brand-header">
          <h1 className="startup-brand-title" translate="no">
            Portrait<strong>Craft</strong>
          </h1>
          <span className="startup-mode-badge">
            {isRemote ? (
              <>
                <Server size={11} aria-hidden="true" />
                <span>远端协作模式</span>
              </>
            ) : (
              <>
                <Sparkles size={11} aria-hidden="true" />
                <span>纯本地 AI 商业暗房</span>
              </>
            )}
          </span>
        </header>

        <ol className="startup-step-list" aria-label="引擎启动阶段">
          {steps.map((label, idx) => {
            const isStepFailed = isFailed && idx === meta.stepIndex;
            const isCompleted = isFailed ? idx < meta.stepIndex : idx < meta.stepIndex;
            const isActive = !isFailed && idx === meta.stepIndex;
            const stateClass = isStepFailed
              ? "is-failed"
              : isCompleted
                ? "is-done"
                : isActive
                  ? "is-active"
                  : "is-pending";
            return (
              <li key={label} className={`startup-step-item ${stateClass}`}>
                <span className="startup-step-dot" aria-hidden="true">
                  {isCompleted ? <Check size={10} strokeWidth={3} /> : null}
                </span>
                <span className="startup-step-label">{label}</span>
              </li>
            );
          })}
        </ol>

        {isFailed ? (
          <div className="startup-error-panel" role="alert">
            <div className="startup-error-title">
              <AlertTriangle size={15} aria-hidden="true" />
              <span>{meta.headline}</span>
            </div>
            <p className="startup-error-detail">{meta.detail}</p>
            {diagnosticDetail && diagnosticDetail !== meta.detail && (
              <pre className="startup-error-diag">{diagnosticDetail}</pre>
            )}
            {endpoint && (
              <p className="startup-error-endpoint tnum">
                目标服务：<code>{endpoint}</code>
              </p>
            )}
            {logPath && (
              <p className="startup-error-endpoint tnum">
                运行日志：<code>{logPath}</code>
              </p>
            )}
            <div className="startup-error-actions">
              {onRetry && (
                <button
                  type="button"
                  className="startup-btn startup-btn-primary"
                  disabled={retrying}
                  onClick={onRetry}
                >
                  <RefreshCw size={13} className={retrying ? "spin" : ""} aria-hidden="true" />
                  <span>{canRestartNative ? "重新启动并连接" : "重新检测连接"}</span>
                </button>
              )}
              {onContinueOffline && (
                <button
                  type="button"
                  className="startup-btn startup-btn-secondary"
                  disabled={retrying}
                  onClick={onContinueOffline}
                >
                  进入离线界面
                </button>
              )}
            </div>
          </div>
        ) : (
          <div className="startup-progress-panel">
            <div className="startup-status-copy" role="status" aria-live="polite">
              <p className="startup-status-headline">{meta.headline}</p>
              <p className="startup-status-detail">{meta.detail}</p>
            </div>

            {meta.percent === null ? (
              <progress
                className="startup-progress"
                aria-label={meta.headline}
              />
            ) : (
              <progress
                className="startup-progress"
                value={meta.percent}
                max={100}
                aria-label={meta.headline}
              />
            )}

            <div className="startup-meta-row tnum">
              <span className="startup-meta-left">
                {endpoint ? endpoint : `步骤 ${meta.stepIndex + 1} / ${steps.length}`}
              </span>
              <span className="startup-meta-right">
                {elapsedSec >= 1 ? `已用时 ${elapsedSec}s` : null}
                {meta.percent !== null ? (
                  <>
                    {elapsedSec >= 1 ? " · " : ""}
                    {meta.percent}%
                  </>
                ) : null}
              </span>
            </div>

            {elapsedSec >= 12 && onContinueOffline && (
              <div className="startup-slow-escape">
                <button
                  type="button"
                  className="startup-link-btn"
                  onClick={onContinueOffline}
                >
                  等待时间较长？先进入离线界面
                </button>
              </div>
            )}
          </div>
        )}
      </section>
    </div>
  );
}

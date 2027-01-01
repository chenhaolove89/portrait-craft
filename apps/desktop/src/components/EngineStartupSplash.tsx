import { tr } from "../i18n";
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
    ? [tr("engineStartupSplash.readServerSettings"), tr("engineStartupSplash.connectToServer"), tr("engineStartupSplash.checkHealth"), tr("engineStartupSplash.loadProjects")]
    : [tr("engineStartupSplash.startEngine"), tr("engineStartupSplash.connectLocally"), tr("engineStartupSplash.checkHealth"), tr("engineStartupSplash.loadProjects")];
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
        headline: tr("engineStartupSplash.startingDarkroom"),
        detail: tr("engineStartupSplash.loadingInterfaceAndWorkspaceSettings"),
      };
    case "booting":
      return {
        stepIndex: 0,
        percent: 26,
        headline: isRemote ? tr("engineStartupSplash.readingServerSettings") : tr("engineStartupSplash.startingLocalAiEngine"),
        detail: isRemote
          ? endpoint
            ? tr("engineStartupSplash.connectingTo", { endpoint })
            : tr("engineStartupSplash.checkingSavedCredentials")
          : elapsedSec >= 5
            ? tr("engineStartupSplash.initializationMayTakeLonger")
            : tr("engineStartupSplash.startingLocalInferenceInTheBackground"),
      };
    case "connecting":
      return {
        stepIndex: 1,
        percent: 54,
        headline: isRemote ? tr("engineStartupSplash.connectingToRemoteEngine") : tr("engineStartupSplash.waitingForLocalPort"),
        detail: !isRemote && elapsedSec >= 5
          ? tr("engineStartupSplash.initializationMayTakeLonger")
          : endpoint
            ? tr("engineStartupSplash.waitingForHandshakeWith", { endpoint })
            : isRemote
              ? tr("engineStartupSplash.connectingToRemoteEngine2")
              : tr("engineStartupSplash.waitingForLocalListener"),
      };
    case "verifying":
      return {
        stepIndex: 2,
        percent: 78,
        headline: tr("engineStartupSplash.checkingEngineHealth"),
        detail: engineVersion
          ? tr("engineStartupSplash.engineVRespondedCheckingTools", { engineVersion })
          : tr("engineStartupSplash.checkingRawDecodingRetouchingAndAcceleration"),
      };
    case "loading_workspace":
      return {
        stepIndex: 3,
        percent: 92,
        headline: tr("engineStartupSplash.engineReadyLoadingProjects"),
        detail: engineVersion
          ? tr("engineStartupSplash.engineVReadyLoadingProjects", { engineVersion })
          : tr("engineStartupSplash.connectedLoadingProjects"),
      };
    case "failed":
      return {
        stepIndex: failedAtStep,
        percent: 0,
        headline: isRemote ? tr("engineStartupSplash.couldNotConnectToRemoteEngine") : tr("engineStartupSplash.localAiEngineFailedToStart"),
        detail: error || tr("engineStartupSplash.serviceTimedOutRetryOrCheck"),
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

      <section className="startup-splash-card" aria-label={tr("engineStartupSplash.portraitCraftStartup")}>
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
                <span>{tr("engineStartupSplash.remoteSession")}</span>
              </>
            ) : (
              <>
                <Sparkles size={11} aria-hidden="true" />
                <span>{tr("engineStartupSplash.onDeviceAiDarkroom")}</span>
              </>
            )}
          </span>
        </header>

        <ol className="startup-step-list" aria-label={tr("engineStartupSplash.startupStages")}>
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
                {tr("engineStartupSplash.endpoint")}<code>{endpoint}</code>
              </p>
            )}
            {logPath && (
              <p className="startup-error-endpoint tnum">
                {tr("engineStartupSplash.log")}<code>{logPath}</code>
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
                  <span>{canRestartNative ? tr("engineStartupSplash.restartAndConnect") : tr("engineStartupSplash.checkConnection")}</span>
                </button>
              )}
              {onContinueOffline && (
                <button
                  type="button"
                  className="startup-btn startup-btn-secondary"
                  disabled={retrying}
                  onClick={onContinueOffline}
                >
                  {tr("engineStartupSplash.workOffline")}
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
                {endpoint ? endpoint : tr("engineStartupSplash.step", { value: meta.stepIndex + 1, count: steps.length })}
              </span>
              <span className="startup-meta-right">
                {elapsedSec >= 1 ? tr("engineStartupSplash.elapsedS", { elapsedSec }) : null}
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
                  {tr("engineStartupSplash.takingTooLongOpenOffline")}
                </button>
              </div>
            )}
          </div>
        )}
      </section>
    </div>
  );
}

import { useEffect, useRef, useState } from "react";
import {
  Activity,
  Check,
  CheckCircle2,
  CloudUpload,
  Cpu,
  Database,
  Droplets,
  Keyboard,
  Loader2,
  Lock,
  RefreshCw,
  Server,
  Settings,
  ShieldCheck,
  Smartphone,
  Trash2,
  X,
} from "lucide-react";
import {
  checkAppUpdate,
  clearTelemetryQueue,
  fetchAccelerationStatus,
  fetchHealth,
  fetchTelemetrySettings,
  flushTelemetryQueue,
  getNativeSessionInfo,
  installFoundationModels,
  testTelemetryServer,
  updateTelemetrySettings,
} from "../services/client";
import {
  GLASS_MATERIAL_OPTIONS,
  applyGlassMaterialToDocument,
  loadGlassMaterial,
  prefersReducedTransparency,
  resolveEffectiveGlassMaterial,
  storeGlassMaterial,
} from "../services/glassMaterial";
import type { GlassMaterialMode } from "../services/glassMaterial";
import {
  loadProjectHubPreferences,
  saveProjectHubPreferences,
} from "../services/projects";
import {
  dismissUpdateVersion,
  loadUpdatePreferences,
  markStartupUpdateChecked,
  setAutoUpdateEnabled,
} from "../services/updater";
import type {
  AccelerationStatus,
  HealthReport,
  TelemetryConnectionTestResponse,
  TelemetryMode,
  TelemetryStatusResponse,
  UpdateCheckResult,
} from "../types/api";
import { UpdateCheckSection } from "./UpdateCheckSection";
import { BackendServerCard } from "./BackendServerCard";
import { isRemoteOnlyBuild } from "../services/edition";

export type AppSettingsTab = "general" | "ai_engine" | "telemetry" | "security";

export interface AppSettingsDialogProps {
  open: boolean;
  initialTab?: AppSettingsTab;
  onClose: () => void;
  glassMaterial?: GlassMaterialMode;
  effectiveGlassMaterial?: GlassMaterialMode;
  reducedTransparency?: boolean;
  onChangeGlassMaterial?: (mode: GlassMaterialMode) => void;
  health?: HealthReport | null;
  healthError?: string | null;
  onRefreshHealth?: () => void;
  acceleration?: AccelerationStatus | null;
  onOpenModelCenter?: () => void;
  mobileP2pActive?: boolean;
  onOpenMobileP2p?: () => void;
  onOpenShortcuts?: () => void;
  activeProjectName?: string;
  onOpenProjectSettings?: () => void;
  onNotice?: (message: string) => void;
}

function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 B";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

const TELEMETRY_MODES: ReadonlyArray<{
  mode: TelemetryMode;
  title: string;
  subtitle: string;
}> = [
  {
    mode: "off",
    title: "关闭（纯离线默认）",
    subtitle: "零网络外联，不记录也不上传任何调色参数或图像数据。",
  },
  {
    mode: "anonymous_recipe",
    title: "仅匿名配方与性能遥测",
    subtitle: "仅记录导出的滑杆/预设 JSON 与耗时统计（约 5 KB/张，绝对不含任何图像像素），用于改进智能调色 Auto-Pilot。",
  },
  {
    mode: "training_flywheel",
    title: "模型进化共建（甲骨文训练飞轮）",
    subtitle: "上传脱敏参考原图（SHA-256 自动去重）+ 完整精修配方/手工修复笔触 + 局部 512×512 无损精修切片对，用于迭代微调皮肤/去反光/追色神经网络。",
  },
];

export function AppSettingsDialog({
  open,
  initialTab = "general",
  onClose,
  glassMaterial = "liquid",
  effectiveGlassMaterial = "liquid",
  reducedTransparency = false,
  onChangeGlassMaterial,
  health,
  healthError,
  onRefreshHealth,
  acceleration,
  onOpenModelCenter,
  mobileP2pActive = false,
  onOpenMobileP2p,
  onOpenShortcuts,
  activeProjectName,
  onOpenProjectSettings,
  onNotice,
}: AppSettingsDialogProps) {
  const dialogRef = useRef<HTMLDialogElement>(null);
  const [tab, setTab] = useState<AppSettingsTab>(initialTab);
  const [autoOpenLast, setAutoOpenLast] = useState<boolean>(
    () => loadProjectHubPreferences().autoOpenLastProject,
  );

  // Telemetry state
  const [telemetry, setTelemetry] = useState<TelemetryStatusResponse | null>(null);
  const [telLoading, setTelLoading] = useState(false);
  const [endpointDraft, setEndpointDraft] = useState("");
  const [apiKeyDraft, setApiKeyDraft] = useState("");
  const [testBusy, setTestBusy] = useState(false);
  const [testResult, setTestResult] = useState<TelemetryConnectionTestResponse | null>(null);
  const [flushBusy, setFlushBusy] = useState(false);
  const [telError, setTelError] = useState<string | null>(null);

  // Foundation & Updates state
  const [foundationBusy, setFoundationBusy] = useState(false);
  const [autoUpdate, setAutoUpdate] = useState<boolean>(() => loadUpdatePreferences().autoCheckEnabled);
  const [dismissedVer, setDismissedVer] = useState<string | null>(() => loadUpdatePreferences().dismissedVersion);
  const [updateChecking, setUpdateChecking] = useState(false);
  const [updateResult, setUpdateResult] = useState<UpdateCheckResult | null>(null);
  const [localHealth, setLocalHealth] = useState<HealthReport | null>(null);
  const [localAccel, setLocalAccel] = useState<AccelerationStatus | null>(null);
  const [localGlass, setLocalGlass] = useState<GlassMaterialMode>(() => loadGlassMaterial());

  useEffect(() => {
    if (open) setTab(initialTab);
  }, [initialTab, open]);

  useEffect(() => {
    const node = dialogRef.current;
    if (!node) return;
    if (open && !node.open) {
      try {
        node.showModal();
      } catch {
        node.setAttribute("open", "true");
      }
    } else if (!open && node.open) {
      node.close();
    }
  }, [open]);

  useEffect(() => {
    if (!open) return;
    setTelLoading(true);
    setTelError(null);
    void fetchTelemetrySettings()
      .then((res) => {
        setTelemetry(res);
        setEndpointDraft(res.endpoint_url || "");
        setApiKeyDraft("");
      })
      .catch((err) => {
        setTelError(err instanceof Error ? err.message : "读取遥测配置失败");
      })
      .finally(() => setTelLoading(false));
    if (!health) {
      void fetchHealth().then(setLocalHealth).catch(() => {});
    }
    if (!acceleration) {
      void fetchAccelerationStatus().then(setLocalAccel).catch(() => {});
    }
  }, [open, health, acceleration]);

  if (!open) return null;

  const resolvedHealth = health ?? localHealth;
  const resolvedAccel = acceleration ?? localAccel;
  const resolvedReducedTransp = onChangeGlassMaterial ? reducedTransparency : prefersReducedTransparency();
  const resolvedGlassPref = onChangeGlassMaterial ? glassMaterial : localGlass;
  const resolvedEffectiveGlass = onChangeGlassMaterial
    ? effectiveGlassMaterial
    : resolveEffectiveGlassMaterial(localGlass, resolvedReducedTransp);
  const handleSelectGlass = (mode: GlassMaterialMode) => {
    if (onChangeGlassMaterial) {
      onChangeGlassMaterial(mode);
      return;
    }
    setLocalGlass(mode);
    storeGlassMaterial(mode);
    applyGlassMaterialToDocument(resolveEffectiveGlassMaterial(mode, resolvedReducedTransp), resolvedReducedTransp);
  };

  const sessionInfo = getNativeSessionInfo();
  const gpuInfo = resolvedAccel?.hardware.gpu;
  const activeProvider = resolvedAccel?.hardware.selected_provider || "CPUExecutionProvider";

  async function applyTelemetryPatch(patch: Parameters<typeof updateTelemetrySettings>[0], noticeText?: string) {
    setTelError(null);
    try {
      const updated = await updateTelemetrySettings(patch);
      setTelemetry(updated);
      setEndpointDraft(updated.endpoint_url);
      if (patch.api_key || patch.clear_api_key) setApiKeyDraft("");
      if (noticeText) onNotice?.(noticeText);
    } catch (err) {
      const msg = err instanceof Error ? err.message : "保存遥测设置失败";
      setTelError(msg);
      onNotice?.(msg);
    }
  }

  async function handleSaveServerCredentials() {
    await applyTelemetryPatch(
      {
        endpoint_url: endpointDraft.trim(),
        ...(apiKeyDraft.trim() ? { api_key: apiKeyDraft.trim() } : {}),
      },
      "已保存甲骨文遥测服务器配置。",
    );
  }

  async function handleTestServer() {
    setTestBusy(true);
    setTestResult(null);
    setTelError(null);
    try {
      const res = await testTelemetryServer({
        endpoint_url: endpointDraft.trim(),
        ...(apiKeyDraft.trim() ? { api_key: apiKeyDraft.trim() } : {}),
      });
      setTestResult(res);
    } catch (err) {
      setTelError(err instanceof Error ? err.message : "连接测试失败");
    } finally {
      setTestBusy(false);
    }
  }

  async function handleFlushQueue() {
    setFlushBusy(true);
    setTelError(null);
    try {
      const res = await flushTelemetryQueue();
      setTelemetry(res.status);
      onNotice?.(
        res.error
          ? `已上传 ${res.uploaded} 组，失败 ${res.failed} 组：${res.error}`
          : `已成功同步 ${res.uploaded} 组脱敏训练样本到甲骨文服务器。`,
      );
    } catch (err) {
      setTelError(err instanceof Error ? err.message : "上传队列失败");
    } finally {
      setFlushBusy(false);
    }
  }

  async function handleClearQueue() {
    setTelError(null);
    try {
      const next = await clearTelemetryQueue();
      setTelemetry(next);
      onNotice?.("已清空本地待传遥测缓存队列。");
    } catch (err) {
      setTelError(err instanceof Error ? err.message : "清空缓存失败");
    }
  }

  async function handleInstallFoundation() {
    setFoundationBusy(true);
    try {
      const res = await installFoundationModels(false);
      onRefreshHealth?.();
      if (res.all_installed) {
        onNotice?.("5 项 Apache-2.0 基座模型已全部校验就绪。");
      }
    } catch (err) {
      onNotice?.(err instanceof Error ? err.message : "基础模型安装失败");
    } finally {
      setFoundationBusy(false);
    }
  }

  async function handleCheckUpdate() {
    setUpdateChecking(true);
    try {
      const res = await checkAppUpdate(true);
      setUpdateResult(res);
      if (res.checked) markStartupUpdateChecked();
    } catch (err) {
      onNotice?.(err instanceof Error ? err.message : "检查更新失败");
    } finally {
      setUpdateChecking(false);
    }
  }

  return (
    <dialog
      ref={dialogRef}
      className="health-dialog pc-glass-dialog"
      style={{ maxWidth: "760px", width: "92vw" }}
      aria-labelledby="app-settings-dialog-title"
      onCancel={(e) => {
        e.preventDefault();
        onClose();
      }}
    >
      <div className="health-dialog-shell">
        <header className="health-dialog-header">
          <div className="health-dialog-title">
            <Settings size={17} className="accent-icon" aria-hidden="true" />
            <h1 id="app-settings-dialog-title">系统设置与数据飞轮中心</h1>
          </div>
          <button
            type="button"
            className="btn btn-glass btn-icon"
            onClick={onClose}
            aria-label="关闭系统设置"
          >
            <X size={15} aria-hidden="true" />
          </button>
        </header>

        <div className="edit-tabs" role="tablist" aria-label="系统设置分类" style={{ marginBottom: "14px" }}>
          <button
            type="button"
            role="tab"
            aria-selected={tab === "general"}
            aria-pressed={tab === "general"}
            onClick={() => setTab("general")}
          >
            <Droplets size={13} aria-hidden="true" /> 外观与工作流
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={tab === "ai_engine"}
            aria-pressed={tab === "ai_engine"}
            onClick={() => setTab("ai_engine")}
          >
            <Cpu size={13} aria-hidden="true" /> AI 算力与互联
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={tab === "telemetry"}
            aria-pressed={tab === "telemetry"}
            onClick={() => setTab("telemetry")}
          >
            <Database size={13} aria-hidden="true" /> 数据遥测与飞轮
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={tab === "security"}
            aria-pressed={tab === "security"}
            onClick={() => setTab("security")}
          >
            <ShieldCheck size={13} aria-hidden="true" /> 安全、端口与更新
          </button>
        </div>

        {tab === "general" && (
          <div className="health-grid">
            <div className="health-model-box">
              <strong>界面液态玻璃材质</strong>
              <p className="empty-muted" style={{ margin: "4px 0 10px" }}>
                切换暗房毛玻璃透光层级{resolvedReducedTransp ? "（当前系统已开启降低透明度辅助功能）" : ""}。
              </p>
              <div className="settings-material-pills" role="group" aria-label="界面材质偏好">
                {GLASS_MATERIAL_OPTIONS.map((opt) => {
                  const selected = resolvedGlassPref === opt.mode;
                  const active = resolvedEffectiveGlass === opt.mode;
                  return (
                    <button
                      key={opt.mode}
                      type="button"
                      className={`settings-material-pill ${active ? "is-active" : ""}`}
                      onClick={() => handleSelectGlass(opt.mode)}
                    >
                      {selected && <Check size={11} aria-hidden="true" />}
                      <span>{opt.shortLabel}</span>
                    </button>
                  );
                })}
              </div>
            </div>

            <div className="health-model-box">
              <strong>启动与项目工作流偏好</strong>
              <label className="inline-check" style={{ marginTop: "8px", display: "flex", gap: "8px" }}>
                <input
                  type="checkbox"
                  checked={autoOpenLast}
                  onChange={(e) => {
                    const next = e.target.checked;
                    setAutoOpenLast(next);
                    saveProjectHubPreferences({ autoOpenLastProject: next });
                  }}
                />
                <span>启动软件时自动恢复上次打开的项目工作区</span>
              </label>
              <p className="empty-muted" style={{ marginTop: "8px" }}>
                内置 RAW 解码器已默认启用 18+ 款主流机身双光源（D65 / StdA 2856K）DCP 色彩矩阵与 2-EV 线性高光色度重建 + AgX 胶片感滚降。
              </p>
            </div>

            <div className="health-summary-row" style={{ gap: "8px", flexWrap: "wrap" }}>
              {onOpenShortcuts && (
                <button
                  type="button"
                  className="btn btn-glass btn-xs"
                  onClick={() => {
                    onClose();
                    onOpenShortcuts();
                  }}
                >
                  <Keyboard size={13} aria-hidden="true" /> 查看键盘快捷键速查 (?)
                </button>
              )}
              {activeProjectName && onOpenProjectSettings && (
                <button
                  type="button"
                  className="btn btn-glass btn-xs"
                  onClick={() => {
                    onClose();
                    onOpenProjectSettings();
                  }}
                >
                  当前项目设置（{activeProjectName}）
                </button>
              )}
            </div>
          </div>
        )}

        {tab === "ai_engine" && (
          <div className="health-grid">
            {isRemoteOnlyBuild() && (
              <BackendServerCard
                onConnected={() => {
                  onRefreshHealth?.();
                  void fetchAccelerationStatus().then(setLocalAccel).catch(() => {});
                }}
                onNotice={onNotice}
              />
            )}

            <div className="health-model-box">
              <strong>GPU 硬件加速与推理引擎</strong>
              <div className="health-summary-row" style={{ marginTop: "8px", gap: "8px", flexWrap: "wrap" }}>
                <span className="health-badge is-ok">
                  <Cpu size={13} aria-hidden="true" /> {gpuInfo?.name || "正在检测 GPU"}
                </span>
                <span className="health-badge">
                  Provider: <strong>{activeProvider}</strong>
                </span>
                {resolvedAccel && (
                  <span className="health-badge">
                    档位: {resolvedAccel.hardware.active_profile.tier_code} · 显存 {gpuInfo?.vram_total_mb ?? 0} MB
                  </span>
                )}
                <span className="health-badge is-ok">WebGL2 60fps 全算子暗房已启用</span>
              </div>
              <div style={{ display: "flex", gap: "8px", marginTop: "12px", flexWrap: "wrap" }}>
                {onOpenModelCenter && (
                  <button
                    type="button"
                    className="btn btn-accent btn-xs"
                    onClick={() => {
                      onClose();
                      onOpenModelCenter();
                    }}
                  >
                    <Cpu size={13} aria-hidden="true" /> 打开 AI 模型中心（20 槽位与云端 GPU）
                  </button>
                )}
                {onOpenMobileP2p && (
                  <button
                    type="button"
                    className="btn btn-glass btn-xs"
                    onClick={() => {
                      onClose();
                      onOpenMobileP2p();
                    }}
                  >
                    <Smartphone size={13} aria-hidden="true" /> 手机 P2P / Tailscale 互联（{mobileP2pActive ? "在线" : "未开启"}）
                  </button>
                )}
              </div>
            </div>

            <div className="health-model-box">
              <strong>Apache-2.0 基座与自研微模型</strong>
              <p className="empty-muted" style={{ margin: "4px 0 10px" }}>
                包含 52 维面部表情 + 3D 头姿、21 点精细美手、专用发丝分割、33 点全身骨骼与 5 个内置原生 CUDA/GPU 微模型。
              </p>
              <button
                type="button"
                className="btn btn-glass btn-xs"
                disabled={foundationBusy}
                onClick={() => void handleInstallFoundation()}
              >
                {foundationBusy ? <Loader2 size={13} className="ai-spin" /> : <CheckCircle2 size={13} />}
                <span>{foundationBusy ? "正在校验与补全基座模型…" : "校验 / 一键补全 5 项 MediaPipe 基座模型"}</span>
              </button>
            </div>
          </div>
        )}

        {tab === "telemetry" && (
          <div className="health-grid">
            <div className="health-model-box">
              <strong>数据采集级别（默认关闭 · 显式授权 Opt-in）</strong>
              <div style={{ display: "grid", gap: "8px", marginTop: "10px" }}>
                {TELEMETRY_MODES.map((item) => {
                  const selected = (telemetry?.mode ?? "off") === item.mode;
                  return (
                    <label
                      key={item.mode}
                      style={{
                        display: "flex",
                        alignItems: "flex-start",
                        gap: "10px",
                        padding: "10px 12px",
                        borderRadius: "10px",
                        border: selected
                          ? "1px solid rgba(214, 184, 141, 0.65)"
                          : "1px solid rgba(255, 255, 255, 0.08)",
                        background: selected ? "rgba(214, 184, 141, 0.10)" : "rgba(255, 255, 255, 0.02)",
                        cursor: "pointer",
                      }}
                    >
                      <input
                        type="radio"
                        name="telemetry-mode"
                        checked={selected}
                        disabled={telLoading}
                        onChange={() =>
                          void applyTelemetryPatch(
                            { mode: item.mode },
                            `数据遥测模式已切换为：${item.title}`,
                          )
                        }
                        style={{ marginTop: "3px" }}
                      />
                      <div>
                        <div style={{ fontWeight: 600, fontSize: "13px" }}>{item.title}</div>
                        <div className="empty-muted" style={{ fontSize: "12px", marginTop: "2px" }}>
                          {item.subtitle}
                        </div>
                      </div>
                    </label>
                  );
                })}
              </div>
            </div>

            <div className="health-model-box">
              <strong>
                <Server size={13} style={{ verticalAlign: "-2px", marginRight: "5px" }} />
                甲骨文服务器（Oracle Cloud）接收网关配置
              </strong>
              <div style={{ display: "grid", gap: "8px", marginTop: "10px" }}>
                <label className="field">
                  <span>服务器 HTTPS 地址（运行 `scripts/oracle_telemetry_receiver.py`）</span>
                  <input
                    type="text"
                    aria-label="甲骨文遥测服务器地址"
                    value={endpointDraft}
                    onChange={(e) => setEndpointDraft(e.target.value)}
                    placeholder="https://flywheel.your-oracle-server.com"
                  />
                </label>
                <label className="field">
                  <span>
                    Bearer 鉴权密钥{" "}
                    {telemetry?.has_api_key ? `（已保存：${telemetry.api_key_preview}）` : "（未设置）"}
                  </span>
                  <input
                    type="password"
                    aria-label="遥测服务器鉴权密钥"
                    value={apiKeyDraft}
                    onChange={(e) => setApiKeyDraft(e.target.value)}
                    placeholder={telemetry?.has_api_key ? "留空保持原密钥，输入新值覆盖…" : "输入 ORACLE_TELEMETRY_TOKEN…"}
                  />
                </label>

                <div style={{ display: "flex", gap: "8px", flexWrap: "wrap", alignItems: "center" }}>
                  <button
                    type="button"
                    className="btn btn-accent btn-xs"
                    onClick={() => void handleSaveServerCredentials()}
                  >
                    保存服务器配置
                  </button>
                  <button
                    type="button"
                    className="btn btn-glass btn-xs"
                    disabled={testBusy || !endpointDraft.trim()}
                    onClick={() => void handleTestServer()}
                  >
                    {testBusy ? <Loader2 size={12} className="ai-spin" /> : <Activity size={12} />}
                    <span>测试连通性</span>
                  </button>
                  {telemetry?.has_api_key && (
                    <button
                      type="button"
                      className="link-btn"
                      onClick={() => void applyTelemetryPatch({ clear_api_key: true }, "已清除遥测密钥")}
                    >
                      清除密钥
                    </button>
                  )}
                  <button
                    type="button"
                    className="btn btn-glass btn-xs"
                    title="复制在甲骨文服务器上启动接收网关的一行命令"
                    onClick={() => {
                      const cmd =
                        'ORACLE_TELEMETRY_TOKEN="<你的32位密钥>" ORACLE_TELEMETRY_STORAGE_DIR="/data/pc-flywheel" uv run --with fastapi --with uvicorn --with python-multipart python scripts/oracle_telemetry_receiver.py --port 8900';
                      void navigator.clipboard?.writeText(cmd);
                      onNotice?.("已复制甲骨文服务端启动命令到剪贴板。");
                    }}
                  >
                    复制甲骨文部署命令
                  </button>
                </div>

                {testResult && (
                  <p className={testResult.ok ? "health-hint-ok" : "health-hint-warn"} style={{ margin: 0 }}>
                    {testResult.message}
                    {typeof testResult.stored_bundles === "number"
                      ? ` · 服务端已归档 ${testResult.stored_bundles} 组样本`
                      : ""}
                  </p>
                )}

                {telemetry && telemetry.mode === "training_flywheel" && (
                  <div className="edit-checks" style={{ marginTop: "6px" }}>
                    <label>
                      <input
                        type="checkbox"
                        checked={telemetry.auto_upload}
                        onChange={(e) => void applyTelemetryPatch({ auto_upload: e.target.checked })}
                      />
                      导出完成后后台空闲自动上传
                    </label>
                    <label>
                      <input
                        type="checkbox"
                        checked={telemetry.include_downsampled_source}
                        onChange={(e) =>
                          void applyTelemetryPatch({ include_downsampled_source: e.target.checked })
                        }
                      />
                      包含 2048px 脱敏参考原图（SHA-256 去重）
                    </label>
                    <label>
                      <input
                        type="checkbox"
                        checked={telemetry.include_roi_patches}
                        onChange={(e) => void applyTelemetryPatch({ include_roi_patches: e.target.checked })}
                      />
                      包含 512×512 无损局部精修/手工修复切片对
                    </label>
                  </div>
                )}
              </div>
            </div>

            <div className="health-model-box">
              <strong>本地异步缓冲队列与硬性隐私护栏</strong>
              <div className="health-summary-row" style={{ marginTop: "8px", gap: "8px", flexWrap: "wrap" }}>
                <span className="health-badge">
                  待传队列：{telemetry?.queued_bundles ?? 0} 组（{formatBytes(telemetry?.queued_bytes ?? 0)}）
                </span>
                <span className="health-badge is-ok">累计上传：{telemetry?.uploaded_total ?? 0} 组</span>
                <span className="health-badge">
                  儿童保护熔断跳过：{telemetry?.skipped_child_safe_total ?? 0} 次
                </span>
              </div>
              <p className="empty-muted" style={{ fontSize: "12px", margin: "8px 0" }}>
                隐私红线（硬件级锁定不可关闭）：① 儿童人像或 `child_safe` 预设强制跳过一切图像采集；② 自动剥离 GPS 经纬度、机身序列号、作者署名与本地路径。
              </p>
              <div style={{ display: "flex", gap: "8px", flexWrap: "wrap" }}>
                <button
                  type="button"
                  className="btn btn-glass btn-xs"
                  disabled={flushBusy || !telemetry?.queued_bundles || !telemetry?.endpoint_url}
                  onClick={() => void handleFlushQueue()}
                >
                  {flushBusy ? <Loader2 size={12} className="ai-spin" /> : <CloudUpload size={12} />}
                  <span>立即同步待传队列 ({telemetry?.queued_bundles ?? 0})</span>
                </button>
                <button
                  type="button"
                  className="btn btn-glass btn-xs"
                  disabled={!telemetry?.queued_bundles}
                  onClick={() => void handleClearQueue()}
                >
                  <Trash2 size={12} aria-hidden="true" /> 清空本地队列
                </button>
              </div>
              {(telError || telemetry?.last_error) && (
                <p className="health-hint-warn" style={{ marginTop: "8px" }}>
                  {telError || telemetry?.last_error}
                </p>
              )}
            </div>
          </div>
        )}

        {tab === "security" && (
          <div className="health-grid">
            <div className="health-model-box">
              <strong>
                <Lock size={13} style={{ verticalAlign: "-2px", marginRight: "5px" }} />
                本地进程级安全隔离与动态端口协商
              </strong>
              <div className="health-summary-row" style={{ marginTop: "8px", gap: "8px", flexWrap: "wrap" }}>
                <span className="health-badge is-ok">绑定地址：{sessionInfo.baseUrl}</span>
                <span className="health-badge is-ok">端口：{sessionInfo.port}（冲突自动动态分配）</span>
                <span className="health-badge is-ok">
                  {sessionInfo.tokenProtected ? "256-bit 一次性启动口令已激活" : "开发回环模式"}
                </span>
                <span className="health-badge is-ok">WebView CSP 策略已启用</span>
              </div>
            </div>

            {healthError ? (
              <div className="health-alert is-error">
                <div>
                  <strong>后端服务未连接</strong>
                  <p>{healthError}</p>
                </div>
              </div>
            ) : resolvedHealth ? (
              <>
                <div className="health-tool-list">
                  {[
                    ...(resolvedHealth.tools.rawpy ? [resolvedHealth.tools.rawpy] : []),
                    resolvedHealth.tools.photocraft,
                    resolvedHealth.tools.darktable,
                    resolvedHealth.tools.lightcraft,
                  ].map((tool) => (
                    <div key={tool.tool} className="health-tool-row">
                      <span>{tool.tool}</span>
                      <span className={tool.available ? "is-ok" : "is-warn"}>
                        {tool.available ? tool.version || "可用" : "未检测到"}
                      </span>
                    </div>
                  ))}
                </div>

                <UpdateCheckSection
                  currentVersion={resolvedHealth.version}
                  updateResult={updateResult}
                  checking={updateChecking}
                  autoCheckEnabled={autoUpdate}
                  dismissedVersion={dismissedVer}
                  onCheckNow={() => void handleCheckUpdate()}
                  onToggleAutoCheck={(enabled) => {
                    setAutoUpdate(enabled);
                    setAutoUpdateEnabled(enabled);
                  }}
                  onDismissVersion={(ver) => {
                    dismissUpdateVersion(ver);
                    setDismissedVer(ver);
                  }}
                />
              </>
            ) : null}
          </div>
        )}

        <footer className="health-dialog-footer">
          {onRefreshHealth && (
            <button type="button" className="btn btn-glass" onClick={onRefreshHealth}>
              <RefreshCw size={14} aria-hidden="true" /> 刷新状态
            </button>
          )}
          <button type="button" className="btn btn-glass-accent" onClick={onClose}>
            完成
          </button>
        </footer>
      </div>
    </dialog>
  );
}

import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import licensingPySrc from "../../../../backend/src/portrait_craft/core/licensing.py?raw";
import mainTsxSrc from "../main.tsx?raw";
import { waitForNativeBackendReady, type NativeBackendStatus } from "../services/client";
import desktopProjectShellSrc from "./DesktopProjectShell.tsx?raw";
import { EngineStartupSplash } from "./EngineStartupSplash";
import { ProjectHubView } from "./ProjectHubView";

describe("EngineStartupSplash & startup flow regressions", () => {
  it("renders indeterminate native <progress> and polite live region during initial loading_ui stage", () => {
    const html = renderToStaticMarkup(<EngineStartupSplash stage="loading_ui" />);

    expect(html).toContain('data-startup-stage="loading_ui"');
    expect(html).toContain("正在初始化暗房工作台");
    expect(html).toContain('role="status"');
    expect(html).toContain('aria-live="polite"');
    expect(html).toMatch(/<progress[^>]*class="startup-progress"[^>]*><\/progress>/);
    expect(html).not.toMatch(/<progress[^>]*\bvalue=/);
    expect(html).not.toMatch(/<progress[^>]*\btabindex=/);
  });

  it("renders determinate multi-stage progress, elapsed time, version, and slow-start escape link", () => {
    const bootingHtml = renderToStaticMarkup(
      <EngineStartupSplash
        stage="booting"
        endpoint="http://127.0.0.1:8765"
        elapsedSec={6}
        onContinueOffline={vi.fn()}
      />,
    );
    expect(bootingHtml).toContain("正在启动本地 AI 修图引擎");
    expect(bootingHtml).toContain("引擎仍在初始化");
    expect(bootingHtml).toContain('value="26"');
    expect(bootingHtml).toContain('max="100"');
    expect(bootingHtml).toContain("已用时 6s");
    expect(bootingHtml).not.toContain("等待时间较长？先进入离线界面");

    const slowConnectingHtml = renderToStaticMarkup(
      <EngineStartupSplash
        stage="connecting"
        endpoint="http://127.0.0.1:8765"
        elapsedSec={14}
        onContinueOffline={vi.fn()}
      />,
    );
    expect(slowConnectingHtml).toContain("正在等待本地服务端口就绪");
    expect(slowConnectingHtml).toContain("引擎仍在初始化");
    expect(slowConnectingHtml).toContain('value="54"');
    expect(slowConnectingHtml).toContain("等待时间较长？先进入离线界面");

    const workspaceHtml = renderToStaticMarkup(
      <EngineStartupSplash
        stage="loading_workspace"
        endpoint="http://127.0.0.1:8765"
        engineVersion="0.4.1-beta.5"
        elapsedSec={3}
      />,
    );
    expect(workspaceHtml).toContain("引擎已启动，正在载入项目工作区");
    expect(workspaceHtml).toContain("v0.4.1-beta.5");
    expect(workspaceHtml).toContain('value="92"');
  });

  it("renders accessible alert panel and retry/offline recovery controls on failure", () => {
    const localFailHtml = renderToStaticMarkup(
      <EngineStartupSplash
        stage="failed"
        failedAtStep={0}
        endpoint="http://127.0.0.1:8765"
        error="本地修图引擎进程未能保持运行"
        diagnosticDetail="[sidecar] fatal startup error: OSError: WinError 10013"
        logPath="C:\\Users\\demo\\AppData\\Local\\dev.portraitcraft.studio\\sidecar.log"
        canRestartNative
        onRetry={vi.fn()}
        onContinueOffline={vi.fn()}
      />,
    );
    expect(localFailHtml).toContain('role="alert"');
    expect(localFailHtml).toContain("本地 AI 修图引擎启动未成功");
    expect(localFailHtml).toContain("本地修图引擎进程未能保持运行");
    expect(localFailHtml).toContain("WinError 10013");
    expect(localFailHtml).toContain("sidecar.log");
    expect(localFailHtml).toContain("http://127.0.0.1:8765");
    expect(localFailHtml).toContain("重新启动并连接");
    expect(localFailHtml).toContain("进入离线界面");

    const remoteFailHtml = renderToStaticMarkup(
      <EngineStartupSplash
        stage="failed"
        failedAtStep={1}
        isRemote
        endpoint="https://studio.example.com:8765"
        error="远端服务器拒绝访问（HTTP 403）"
        canRestartNative={false}
        onRetry={vi.fn()}
        onContinueOffline={vi.fn()}
      />,
    );
    expect(remoteFailHtml).toContain("远端协作模式");
    expect(remoteFailHtml).toContain("未能连接到远端修图服务器");
    expect(remoteFailHtml).toContain("重新检测连接");
  });

  it("renders compact engine readiness pill inside ProjectHubView topbar", () => {
    const baseProps = {
      projects: [],
      loading: false,
      openingProjectId: null,
      error: null,
      lastProjectId: null,
      autoOpenLastProject: false,
      mobileP2pActive: false,
      onToggleAutoOpenLast: vi.fn(),
      onRefresh: vi.fn(),
      onOpenCreate: vi.fn(),
      onOpenProject: vi.fn(),
      onOpenSettings: vi.fn(),
      onChangeStatus: vi.fn(async () => {}),
      onDeleteProject: vi.fn(async () => {}),
      onOpenMobileP2p: vi.fn(),
    };

    const readyHtml = renderToStaticMarkup(
      <ProjectHubView
        {...baseProps}
        engineStatus={{
          state: "ready",
          version: "0.4.1-beta.5",
          accelerator: "NVIDIA RTX 4090",
          endpoint: "http://127.0.0.1:8765",
        }}
      />,
    );
    expect(readyHtml).toContain("hub-engine-pill is-ready");
    expect(readyHtml).toContain("引擎就绪");
    expect(readyHtml).toContain("NVIDIA RTX 4090");

    const offlineHtml = renderToStaticMarkup(
      <ProjectHubView
        {...baseProps}
        engineStatus={{
          state: "offline",
          endpoint: "http://127.0.0.1:8765",
        }}
        onRetryEngineStartup={vi.fn()}
      />,
    );
    expect(offlineHtml).toContain("hub-engine-pill is-offline");
    expect(offlineHtml).toContain("引擎未连接");
  });

  it("reports intermediate status updates through waitForNativeBackendReady onStatus callback", async () => {
    const seen: NativeBackendStatus[] = [];
    const checkStatus = vi
      .fn<() => Promise<NativeBackendStatus>>()
      .mockResolvedValueOnce({
        auto_started: true,
        managed_running: false,
        starting: true,
        reachable: false,
        url: "http://127.0.0.1:8765",
      })
      .mockResolvedValueOnce({
        auto_started: true,
        managed_running: true,
        starting: false,
        reachable: false,
        url: "http://127.0.0.1:8765",
      })
      .mockResolvedValueOnce({
        auto_started: true,
        managed_running: true,
        starting: false,
        reachable: true,
        url: "http://127.0.0.1:8765",
      });
    const checkHealth = vi.fn().mockResolvedValueOnce(true);

    const ok = await waitForNativeBackendReady({
      timeoutMs: 1000,
      pollIntervalMs: 5,
      checkStatus,
      checkHealth,
      onStatus: (status) => seen.push(status),
    });

    expect(ok).toBe(true);
    expect(seen).toHaveLength(3);
    expect(seen[0].starting).toBe(true);
    expect(seen[1].managed_running).toBe(true);
    expect(seen[1].reachable).toBe(false);
    expect(seen[2].reachable).toBe(true);
  });

  it("mounts EngineStartupSplash as Suspense fallback and gates DesktopProjectShell until ready", () => {
    expect(mainTsxSrc).toContain('<Suspense fallback={<EngineStartupSplash stage="loading_ui" />}>');
    expect(mainTsxSrc).toContain('./styles/startupSplash.css');
    expect(mainTsxSrc).not.toContain("fallback={null}");

    expect(desktopProjectShellSrc).toContain("<EngineStartupSplash");
    expect(desktopProjectShellSrc).toContain("restartNativeBackend");
    expect(desktopProjectShellSrc).toContain("engineStatus={hubEngineStatus}");
  });

  it("hides Windows console window when licensing.py probes nvidia-smi", () => {
    expect(licensingPySrc).toContain('if os.name == "nt":');
    expect(licensingPySrc).toContain('getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)');
  });
});

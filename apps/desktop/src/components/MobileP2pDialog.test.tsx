import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import { MobileP2pDialog } from "./MobileP2pDialog";
import { WorkbenchHeader } from "./WorkbenchPanels";
import {
  formatDesktopEndpointFingerprint,
  startMobileP2pHost,
  startMobileTsnetHost,
  type DesktopP2pHostStatus,
  type DesktopTsnetHostStatus,
} from "../services/mobileP2pHost";

const SAMPLE_STATUS: DesktopP2pHostStatus = {
  running: true,
  endpointId: "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
  pairingCode: "PCM2:eyJ2IjoyLCJlbmRwb2ludElkIjoiMDEyMzQ1NjcifQ",
  qrSvgDataUrl: "data:image/svg+xml;base64,PHN2Zz48L3N2Zz4=",
  relayUrl: "https://aps1-1.relay.n0.iroh-canary.iroh.link/",
  customRelayUrl: null,
  directAddrs: ["192.168.1.20:51234"],
  backendAddr: "127.0.0.1:8765",
  backendReachable: true,
  autoStart: true,
  usingEnvToken: false,
  activeStreams: 2,
  authenticatedRequests: 17,
  rejectedAttempts: 0,
};

const SAMPLE_TSNET_RUNNING: DesktopTsnetHostStatus = {
  sidecarAvailable: true,
  sidecarPath: "binaries/portrait-craft-tsnet.exe",
  running: true,
  backendState: "Running",
  needsLogin: false,
  authUrl: null,
  hostname: "portrait-studio-4090",
  dnsName: "portrait-studio-4090.tail9999.ts.net",
  tailscaleIps: ["100.88.12.34"],
  listenPort: 8765,
  controlUrl: null,
  backendAddr: "127.0.0.1:8765",
  backendReachable: true,
  autoStart: true,
  usingEnvToken: false,
  activeStreams: 1,
  authenticatedRequests: 42,
  rejectedAttempts: 2,
  peers: [
    {
      hostName: "portrait-craft-mobile",
      ips: ["100.88.12.99"],
      online: true,
      active: true,
      curAddr: "114.22.10.5:41641",
      routeMode: "tailscale_p2p",
      os: "android",
    },
  ],
  lanUrls: ["http://192.168.1.88:8765"],
  systemTailscale: { installed: false, running: false, ips: [] },
  unifiedPairingCode: "PCM3:eyJ2IjozLCJ0b2tlbiI6InRlc3R0b2tlbjEyMzQ1NiJ9",
  unifiedQrSvgDataUrl: "data:image/svg+xml;base64,PHN2Zz48L3N2Zz4=",
  lastError: null,
};

describe("Desktop Mobile P2P + Embedded Tailscale UI & IPC client", () => {
  it("renders the header Mobile P2P button with online indicator dot when active", () => {
    const html = renderToStaticMarkup(
      <WorkbenchHeader
        mode="edit"
        onMode={vi.fn()}
        assistantOpen={false}
        onToggleAssistant={vi.fn()}
        pendingJobs={0}
        offline={false}
        health={null}
        healthError={null}
        onRefreshHealth={vi.fn()}
        canUndo={false}
        canRedo={false}
        onUndo={vi.fn()}
        onRedo={vi.fn()}
        syncCount={0}
        onOpenShortcuts={vi.fn()}
        onOpenFiles={vi.fn()}
        onOpenFolder={vi.fn()}
        onNotice={vi.fn()}
        glassMaterial="liquid"
        effectiveGlassMaterial="liquid"
        reducedTransparency={false}
        onChangeGlassMaterial={vi.fn()}
        mobileP2pActive
        onOpenMobileP2p={vi.fn()}
      />,
    );

    expect(html).toContain("手机互联");
    expect(html).toContain("mobile-p2p-live-dot");
  });

  it("renders embedded Tailscale PCM3 unified QR code, Tailscale IP, and gateway metrics when running", () => {
    const html = renderToStaticMarkup(
      <MobileP2pDialog
        open
        onClose={vi.fn()}
        initialTsnetStatus={SAMPLE_TSNET_RUNNING}
        loaders={{ isSupported: () => true }}
      />,
    );

    expect(html).toContain("手机互联");
    expect(html).toContain("已连接");
    expect(html).toContain(SAMPLE_TSNET_RUNNING.unifiedQrSvgDataUrl!);
    expect(html).toContain(SAMPLE_TSNET_RUNNING.unifiedPairingCode!);
    expect(html).toContain("100.88.12.34");
    expect(html).toContain("portrait-studio-4090.tail9999.ts.net");
    expect(html).toContain("已响应 42 次");
    expect(html).toContain("已拦截 2 次");
  });

  it("renders interactive Tailscale OAuth authorization prompt when tsnet needs login", () => {
    const needsLoginStatus: DesktopTsnetHostStatus = {
      ...SAMPLE_TSNET_RUNNING,
      backendState: "NeedsLogin",
      needsLogin: true,
      authUrl: "https://login.tailscale.com/a/abc123def456",
      tailscaleIps: [],
      unifiedPairingCode: null,
      unifiedQrSvgDataUrl: null,
    };
    const html = renderToStaticMarkup(
      <MobileP2pDialog
        open
        onClose={vi.fn()}
        initialTsnetStatus={needsLoginStatus}
        loaders={{ isSupported: () => true }}
      />,
    );

    expect(html).toContain("等待授权");
    expect(html).toContain("前往浏览器授权登录 Tailscale");
    expect(html).toContain("复制授权链接");
  });

  it("preserves backup iroh QR code SVG, PCM2 pairing code, fingerprint, and live metrics when running", () => {
    const html = renderToStaticMarkup(
      <MobileP2pDialog
        open
        onClose={vi.fn()}
        initialStatus={SAMPLE_STATUS}
        loaders={{ isSupported: () => true }}
      />,
    );

    expect(html).toContain("在线监听中");
    expect(html).toContain(SAMPLE_STATUS.qrSvgDataUrl!);
    expect(html).toContain(SAMPLE_STATUS.pairingCode!);
    expect(html).toContain(formatDesktopEndpointFingerprint(SAMPLE_STATUS.endpointId));
    expect(html).toContain("已响应手机请求 17 次");
    expect(html).toContain("127.0.0.1:8765");
  });

  it("forwards custom relay and autoStart options through startMobileP2pHost IPC", async () => {
    const invokeMock = vi.fn(async () => SAMPLE_STATUS);
    const res = await startMobileP2pHost(
      { customRelayUrl: "https://relay.studio.local/", autoStart: true },
      invokeMock as unknown as <T>(cmd: string, args?: Record<string, unknown>) => Promise<T>,
    );

    expect(invokeMock).toHaveBeenCalledWith("mobile_p2p_start", {
      options: {
        customRelayUrl: "https://relay.studio.local/",
        autoStart: true,
      },
    });
    expect(res.running).toBe(true);
    expect(res.authenticatedRequests).toBe(17);
  });

  it("forwards Headscale controlUrl, authKey, and hostname through startMobileTsnetHost IPC", async () => {
    const invokeMock = vi.fn(async () => SAMPLE_TSNET_RUNNING);
    const res = await startMobileTsnetHost(
      {
        hostname: "studio-pc",
        controlUrl: "https://hs.studio.cn",
        authKey: "tskey-auth-12345",
        autoStart: true,
      },
      invokeMock as unknown as <T>(cmd: string, args?: Record<string, unknown>) => Promise<T>,
    );

    expect(invokeMock).toHaveBeenCalledWith("mobile_tsnet_start", {
      options: {
        hostname: "studio-pc",
        controlUrl: "https://hs.studio.cn",
        authKey: "tskey-auth-12345",
        autoStart: true,
      },
    });
    expect(res.backendState).toBe("Running");
    expect(res.unifiedPairingCode).toContain("PCM3:");
  });

  it("does not report online or render PCM3 QR when only system Tailscale is running without embedded tsnet/iroh", () => {
    const systemOnlyStatus: DesktopTsnetHostStatus = {
      ...SAMPLE_TSNET_RUNNING,
      running: false,
      backendState: "Stopped",
      tailscaleIps: [],
      lanUrls: [],
      systemTailscale: {
        installed: true,
        running: true,
        hostname: "my-pc",
        dnsName: "my-pc.tail9999.ts.net",
        ips: ["100.64.0.10"],
      },
      // Even if a stale pairing code were present, UI must not treat system-only Tailscale as online
      unifiedPairingCode: "PCM3:stale-code",
      unifiedQrSvgDataUrl: "data:image/svg+xml;base64,STALE",
    };
    const html = renderToStaticMarkup(
      <MobileP2pDialog
        open
        onClose={vi.fn()}
        initialTsnetStatus={systemOnlyStatus}
        loaders={{ isSupported: () => true }}
      />,
    );

    expect(html).toContain("未开启");
    expect(html).not.toContain("系统在线");
    expect(html).not.toContain("复用系统 Tailscale");
    expect(html).not.toContain("PCM3:stale-code");
    expect(html).toContain("一键开启内嵌 Tailscale 异地联机");
  });
});

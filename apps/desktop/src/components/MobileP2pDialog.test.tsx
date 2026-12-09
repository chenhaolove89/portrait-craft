import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import { MobileP2pDialog } from "./MobileP2pDialog";
import { WorkbenchHeader } from "./WorkbenchPanels";
import {
  formatDesktopEndpointFingerprint,
  startMobileP2pHost,
  type DesktopP2pHostStatus,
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

describe("Desktop Mobile P2P hole-punching UI & IPC client", () => {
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

  it("renders QR code SVG, PCM2 pairing code, fingerprint, and live metrics when running", () => {
    const html = renderToStaticMarkup(
      <MobileP2pDialog
        open
        onClose={vi.fn()}
        initialStatus={SAMPLE_STATUS}
        loaders={{ isSupported: () => true }}
      />,
    );

    expect(html).toContain("手机异地互联 (QUIC P2P 打洞)");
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
});

import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";
import { __setNativeSessionBindingForTests } from "../services/client";
import { initialCollaborationUrl } from "../services/collaboration";
import { getProjectCoverUrl, getProjectCoverUrls, listProjects } from "../services/projects";
import { fetchPublicReview, listReviewShares } from "../services/reviewShares";
import { AppSettingsDialog } from "./AppSettingsDialog";

describe("AppSettingsDialog — Unified Settings Center & Opt-in Oracle Telemetry", () => {
  afterEach(() => {
    __setNativeSessionBindingForTests(undefined, undefined);
    vi.unstubAllEnvs();
    vi.restoreAllMocks();
  });

  it("does not offer a standalone installer in the Microsoft Store distribution", () => {
    vi.stubEnv("MODE", "microsoft-store");
    const html = renderToStaticMarkup(
      <AppSettingsDialog open initialTab="updates" onClose={vi.fn()} />,
    );
    expect(html).not.toContain("软件更新");
    expect(html).not.toContain("检查更新");
    expect(html).toContain('id="pc-settings-panel-engine"');
  });

  it("renders all 5 PixCake-style sidebar sections (including standalone Project Hub glass switcher) and opt-in experience/engine/update controls", () => {
    // Project Hub omits onChangeGlassMaterial — dialog must still render Liquid Glass pills via fallback!
    const htmlGeneral = renderToStaticMarkup(
      <AppSettingsDialog
        open={true}
        initialTab="general"
        onClose={vi.fn()}
        onOpenShortcuts={vi.fn()}
      />,
    );
    expect(htmlGeneral).toContain(">设置<");
    expect(htmlGeneral).toContain("通用");
    expect(htmlGeneral).toContain("性能");
    expect(htmlGeneral).toContain("体验改善");
    expect(htmlGeneral).toContain("引擎状态");
    expect(htmlGeneral).toContain("软件更新");
    expect(htmlGeneral).toContain("界面材质");

    // Legacy tab alias 'telemetry' resolves cleanly to 'experience'
    const htmlTelemetry = renderToStaticMarkup(
      <AppSettingsDialog
        open={true}
        initialTab="telemetry"
        onClose={vi.fn()}
      />,
    );
    expect(htmlTelemetry).toContain("关闭（纯离线）");
    expect(htmlTelemetry).toContain("匿名配方改进");
    expect(htmlTelemetry).toContain("模型训练共建");
    expect(htmlTelemetry).toContain("本地同步队列");
    expect(htmlTelemetry).toContain("儿童人像及儿童柔护预设强制跳过一切图像采集");
    expect(htmlTelemetry).not.toContain("ORACLE_TELEMETRY_TOKEN");
    expect(htmlTelemetry).not.toContain("服务器 HTTPS 地址");

    // Legacy tab alias 'security' resolves cleanly to 'engine'
    const htmlEngine = renderToStaticMarkup(
      <AppSettingsDialog
        open={true}
        initialTab="security"
        onClose={vi.fn()}
      />,
    );
    expect(htmlEngine).toContain("回环服务地址");
    expect(htmlEngine).toContain("WebView CSP 策略已启用");
  });

  it("propagates dynamic loopback port & 256-bit session token to projects.ts & reviewShares.ts without leaking to public shares", async () => {
    const tok = "ephemeral_token_0123456789abcdef0123456789abcdef0123456789abcdef";
    __setNativeSessionBindingForTests("http://127.0.0.1:52199", tok);

    const cover = getProjectCoverUrl({
      project_id: "proj_1",
      has_cover_thumb: true,
      updated_at: "2026-12-11T00:00:00Z",
    });
    expect(cover).toContain("http://127.0.0.1:52199/projects/proj_1/cover?");
    expect(cover).toContain(`admin_token=${tok}`);

    const covers = getProjectCoverUrls({
      project_id: "proj_1",
      has_cover_thumb: true,
      cover_urls: ["/projects/proj_1/cover?slot=0", "/projects/proj_1/cover?slot=1"],
      updated_at: "2026-12-11T00:00:00Z",
    });
    expect(covers).toHaveLength(2);
    expect(covers[0]).toContain(`admin_token=${tok}`);

    const seenCalls: Array<{ url: string; headers: Record<string, string> }> = [];
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        seenCalls.push({
          url: String(input),
          headers: (init?.headers || {}) as Record<string, string>,
        });
        return new Response(JSON.stringify([]), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }),
    );

    await listProjects();
    await listReviewShares();
    await fetchPublicReview("pub_share_tok", "client_demo_1").catch(() => {});

    expect(seenCalls[0].url).toBe("http://127.0.0.1:52199/projects");
    expect(seenCalls[0].headers["X-Review-Admin-Token"]).toBe(tok);
    expect(seenCalls[1].url).toBe("http://127.0.0.1:52199/reviews");
    expect(seenCalls[1].headers["X-Review-Admin-Token"]).toBe(tok);
    // Public client share (sameOrigin=true) MUST NOT attach photographer's admin session token!
    expect(seenCalls[2].url).toBe("/public/shares/pub_share_tok?client_id=client_demo_1");
    expect(seenCalls[2].headers["X-Review-Admin-Token"]).toBeUndefined();

    // Collaboration local URL follows dynamically negotiated loopback port instead of stale :8765
    expect(initialCollaborationUrl()).toBe("http://127.0.0.1:52199");
  });
});

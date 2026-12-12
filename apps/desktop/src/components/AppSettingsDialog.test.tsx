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
    vi.restoreAllMocks();
  });

  it("renders all 4 unified settings tabs (including standalone Project Hub glass switcher) and opt-in telemetry / security controls", () => {
    // Project Hub omits onChangeGlassMaterial — dialog must still render Liquid Glass pills via fallback!
    const htmlGeneral = renderToStaticMarkup(
      <AppSettingsDialog
        open={true}
        initialTab="general"
        onClose={vi.fn()}
        onOpenShortcuts={vi.fn()}
      />,
    );
    expect(htmlGeneral).toContain("系统设置与数据飞轮中心");
    expect(htmlGeneral).toContain("外观与工作流");
    expect(htmlGeneral).toContain("AI 算力与互联");
    expect(htmlGeneral).toContain("数据遥测与飞轮");
    expect(htmlGeneral).toContain("安全、端口与更新");
    expect(htmlGeneral).toContain("界面液态玻璃材质");

    const htmlTelemetry = renderToStaticMarkup(
      <AppSettingsDialog
        open={true}
        initialTab="telemetry"
        onClose={vi.fn()}
      />,
    );
    expect(htmlTelemetry).toContain("关闭（纯离线默认）");
    expect(htmlTelemetry).toContain("仅匿名配方与性能遥测");
    expect(htmlTelemetry).toContain("模型进化共建（甲骨文训练飞轮）");
    expect(htmlTelemetry).toContain("甲骨文服务器（Oracle Cloud）接收网关配置");
    expect(htmlTelemetry).toContain("儿童人像或 `child_safe` 预设强制跳过一切图像采集");

    const htmlSecurity = renderToStaticMarkup(
      <AppSettingsDialog
        open={true}
        initialTab="security"
        onClose={vi.fn()}
      />,
    );
    expect(htmlSecurity).toContain("本地进程级安全隔离与动态端口协商");
    expect(htmlSecurity).toContain("WebView CSP 策略已启用");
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

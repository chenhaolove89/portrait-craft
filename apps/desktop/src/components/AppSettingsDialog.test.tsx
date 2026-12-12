import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import { AppSettingsDialog } from "./AppSettingsDialog";

describe("AppSettingsDialog — Unified Settings Center & Opt-in Oracle Telemetry", () => {
  it("renders all 4 unified settings tabs and opt-in telemetry / security controls", () => {
    const htmlGeneral = renderToStaticMarkup(
      <AppSettingsDialog
        open={true}
        initialTab="general"
        onClose={vi.fn()}
        onChangeGlassMaterial={vi.fn()}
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
});

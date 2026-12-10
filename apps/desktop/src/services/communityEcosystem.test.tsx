import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import {
  decodePc2ShareCode as decodeWebsitePc2,
  encodePc2ShareCode as encodeWebsitePc2,
} from "../../../../website/src/data/shareCodeV2";
import { CommunityPlazaView } from "../components/CommunityPlazaView";
import { DeepLinkInstallDialog } from "../components/DeepLinkInstallDialog";
import { FALLBACK_PRESETS_V2 } from "./fallbackPresetsV2";
import {
  buildGitHubSubmitUrl,
  decodePc2ShareCodeOffline,
  encodePc2ShareCode,
  isPortraitCraftDeepLink,
} from "./shareCodeV2";
import type { CommunityInstallPreview } from "../types/api";

describe("Phase 3 Open Community Ecosystem (Desktop)", () => {
  it("encodes and decodes PC2- compressed share codes while stripping non-portable keys", async () => {
    const sample = FALLBACK_PRESETS_V2.find((p) => p.id === "builtin:scene:fuji_classic_chrome")!;
    const code = await encodePc2ShareCode(sample);
    expect(code.startsWith("PC2-")).toBe(true);

    const rawUncompressedLen = JSON.stringify(sample).length;
    expect(code.length).toBeLessThan(rawUncompressedLen);

    const decoded = await decodePc2ShareCodeOffline(code);
    expect(decoded.kind).toBe("scene");
    expect(decoded.name).toBe(sample.name);
    expect(decoded.scopes).toEqual(sample.scopes);
    expect(decoded.payload.strengths).toEqual({});

    // Also decode directly from portraitcraft:// deep link
    const deepLink = `portraitcraft://preset/install?code=${encodeURIComponent(code)}`;
    expect(isPortraitCraftDeepLink(deepLink)).toBe(true);
    expect(isPortraitCraftDeepLink("https://evil.com/preset/install?code=PC2-abc")).toBe(false);

    const fromDeepLink = await decodePc2ShareCodeOffline(deepLink);
    expect(fromDeepLink.name).toBe(sample.name);

    const ghUrl = buildGitHubSubmitUrl(sample, code);
    expect(ghUrl).toContain("github.com/chenhaolove89/portrait-craft/issues/new");
    expect(ghUrl).toContain("labels=preset-share");
  });

  it("renders DeepLinkInstallDialog with scope transparency, child-safe badge, and LUT warning", () => {
    const preview: CommunityInstallPreview = {
      source_type: "pc2",
      source_label: "社区一键安装",
      has_external_lut: true,
      warnings: ["该预设引用了外部 3D LUT 资产。"],
      preset: {
        kind: "portrait",
        name: "幼童暖光护童预设",
        category: "亲子人像",
        author: { name: "StudioChen" },
        scopes: ["portrait.skin", "portrait.wrinkle_detail"],
        child_safe: true,
        payload: { strengths: { skin_smoothing: 0.18 }, adjustments: {} },
      },
    };

    const html = renderToStaticMarkup(
      <DeepLinkInstallDialog
        preview={preview}
        installing={false}
        onConfirm={vi.fn()}
        onCancel={vi.fn()}
      />,
    );

    expect(html).toContain("确认安装开放预设");
    expect(html).toContain("幼童暖光护童预设");
    expect(html).toContain("StudioChen");
    expect(html).toContain("皮肤与美白");
    expect(html).toContain("祛纹与面部细节");
    expect(html).toContain("护童锁已启用");
    expect(html).toContain("外部 3D LUT");
    expect(html).not.toContain("preset-tier-tag");
  });

  it("verifies Website shareCodeV2 and Desktop shareCodeV2 produce mutually readable PC2 codes", async () => {
    const builtin = FALLBACK_PRESETS_V2.find((p) => p.id === "builtin:portrait:child_safe")!;
    const sample = {
      ...builtin,
      author: { name: "Test Studio", url: "https://example.org/studio", license: "CC-BY-4.0" },
      default_strength: 0.65,
      role_profiles: {
        auto_adapt: true,
        multipliers: { child: 0.35 },
        role_overrides: { child: { skin_smoothing: 0.15 } },
      },
    };
    const fromDesktop = await decodeWebsitePc2(await encodePc2ShareCode(sample));
    expect(fromDesktop.role_profiles).toEqual(sample.role_profiles);
    const decoded = await decodePc2ShareCodeOffline(await encodeWebsitePc2(fromDesktop));
    expect(decoded.child_safe).toBe(true);
    expect(decoded.kind).toBe("portrait");
    expect(decoded.author).toEqual(sample.author);
    expect(decoded.default_strength).toBe(sample.default_strength);
    expect(decoded.role_profiles).toEqual(sample.role_profiles);
    expect(decoded.payload.strengths?.allow_liquify).not.toBe(true);
  });

  it("renders CommunityPlazaView filter tabs and third-party Open Feed manager", () => {
    const html = renderToStaticMarkup(
      <CommunityPlazaView
        activeTrialId={null}
        onStartTrial={vi.fn()}
        onCancelTrial={vi.fn()}
        onInstalledPreset={vi.fn()}
      />,
    );
    expect(html).toContain("开放社区预设广场");
    expect(html).toContain("第三方开放预设源 (feed.json)");
    expect(html).toContain("添加源");
    expect(html).not.toContain("preset-tier-tag");
  });
});

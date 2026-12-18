import { invoke, isTauri } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { useCallback, useEffect, useState } from "react";
import { ApiHttpError, confirmCommunityInstallV2, previewCommunityInstallV2 } from "./client";
import { decodePc2ShareCodeOffline, isPortraitCraftDeepLink } from "./shareCodeV2";
import type { CommunityInstallPreview, PresetV2 } from "../types/api";

const DEEP_LINK_EVENT = "portrait-craft://deep-link";

export function useDeepLinkInstall({
  onInstalled,
  onNotice,
  enabled = true,
}: {
  onInstalled: (preset: PresetV2) => void;
  onNotice: (message: string) => void;
  enabled?: boolean;
}) {
  const [pendingDeepLink, setPendingDeepLink] = useState<string | null>(null);
  const [preview, setPreview] = useState<CommunityInstallPreview | null>(null);
  const [installing, setInstalling] = useState(false);
  const [error, setError] = useState("");

  const openInstallPreview = useCallback(
    async (request: { deep_link?: string; code?: string; url?: string; expected_sha256?: string }): Promise<boolean> => {
      setError("");
      try {
        const res = await previewCommunityInstallV2(request);
        setPendingDeepLink(request.deep_link || request.code || request.url || null);
        setPreview(res);
        return true;
      } catch (err) {
        // Offline PC2 fallback when backend is unreachable
        const candidate = request.deep_link || request.code || "";
        if (!(err instanceof ApiHttpError) && candidate.includes("PC2-")) {
          try {
            const offlineReq = await decodePc2ShareCodeOffline(candidate);
            setPendingDeepLink(candidate);
            setPreview({
              source_type: "pc2",
              source_label: "社区一键安装 (离线解析)",
              has_external_lut: Boolean(offlineReq.payload.lut_bundle || offlineReq.payload.adjustments.lut),
              warnings: ["当前本地引擎离线，确认后将先暂存于内存并直接叠加。"],
              preset: offlineReq,
              share_code: candidate,
            });
            return true;
          } catch {
            // surface original error below
          }
        }
        onNotice(err instanceof Error ? `无法解析社区安装链接：${err.message}` : "无法解析社区安装链接。");
        return false;
      }
    },
    [onNotice],
  );

  useEffect(() => {
    if (!enabled) return;
    let active = true;
    let unlistenFn: (() => void) | null = null;

    // 1) Tauri native cold-start queue + warm-launch deep-link event
    if (isTauri()) {
      void invoke<string[]>("take_pending_deep_links")
        .then((urls) => {
          if (!active || !Array.isArray(urls) || urls.length === 0) return;
          const first = urls.find((u) => isPortraitCraftDeepLink(u));
          if (first) void openInstallPreview({ deep_link: first });
        })
        .catch(() => {});

      void listen<string>(DEEP_LINK_EVENT, (event) => {
        if (!active) return;
        if (typeof event.payload === "string" && isPortraitCraftDeepLink(event.payload)) {
          void invoke("take_pending_deep_links").catch(() => {});
          void openInstallPreview({ deep_link: event.payload });
        }
      })
        .then((unlisten) => {
          if (!active) unlisten();
          else unlistenFn = unlisten;
        })
        .catch(() => {});
    }

    // 2) Browser fallback (?install_deeplink=portraitcraft://... or ?preset=PC2-...)
    if (typeof window !== "undefined") {
      try {
        const currentUrl = new URL(window.location.href);
        const dl = currentUrl.searchParams.get("install_deeplink");
        const codeParam = currentUrl.searchParams.get("preset");
        let consumed = false;
        if (dl && isPortraitCraftDeepLink(dl)) {
          consumed = true;
          void openInstallPreview({ deep_link: dl });
        } else if (codeParam && (codeParam.startsWith("PC2-") || codeParam.startsWith("PC1-"))) {
          consumed = true;
          void openInstallPreview({ code: codeParam });
        }
        if (consumed) {
          currentUrl.searchParams.delete("install_deeplink");
          currentUrl.searchParams.delete("preset");
          const cleaned = `${currentUrl.pathname}${currentUrl.search}${currentUrl.hash}`;
          window.history.replaceState(window.history.state, "", cleaned);
        }
      } catch {
        // ignore invalid window search
      }
    }

    return () => {
      active = false;
      unlistenFn?.();
    };
  }, [enabled, openInstallPreview]);

  const confirmInstall = useCallback(async () => {
    if (!preview || installing) return;
    setInstalling(true);
    setError("");
    try {
      const payload =
        pendingDeepLink && isPortraitCraftDeepLink(pendingDeepLink)
          ? { deep_link: pendingDeepLink }
          : preview.share_code
            ? { code: preview.share_code }
            : preview.source_url
              ? { url: preview.source_url }
              : null;

      if (!payload) throw new Error("缺少安装源参数。");

      try {
        const res = await confirmCommunityInstallV2(payload);
        onInstalled(res.preset);
        onNotice(`已通过社区一键安装入库「${res.preset.name}」并叠加应用。`);
      } catch (installErr) {
        if (installErr instanceof ApiHttpError || !preview.preset) {
          throw installErr;
        }
        const now = new Date().toISOString();
        const draft = preview.preset;
        const offlinePreset: PresetV2 = {
          schema: "portrait-craft.preset",
          version: 2,
          id: `user:${draft.kind}:offline_${Date.now().toString(36)}`,
          kind: draft.kind,
          name: draft.name,
          category: draft.category || "社区分享",
          tags: draft.tags || ["社区分享"],
          description: draft.description || "",
          builtin: false,
          favorite: false,
          swatch: draft.swatch ?? null,
          author: draft.author || { name: "Community", license: "CC0-1.0" },
          origin: draft.origin || { source: "community" },
          scopes: draft.scopes,
          default_strength: draft.default_strength ?? 1.0,
          child_safe: Boolean(draft.child_safe),
          look: draft.look ?? null,
          role_profiles: draft.role_profiles ?? null,
          payload: draft.payload,
          combo_refs: draft.combo_refs ?? null,
          thumbnail: draft.thumbnail ?? null,
          created_at: now,
          updated_at: now,
        };
        onInstalled(offlinePreset);
        onNotice(`当前引擎离线，已将「${offlinePreset.name}」暂存于内存并直接叠加应用。`);
      }
      setPreview(null);
      setPendingDeepLink(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "安装社区预设失败。");
    } finally {
      setInstalling(false);
    }
  }, [installing, onInstalled, onNotice, pendingDeepLink, preview]);

  const dismiss = useCallback(() => {
    setPreview(null);
    setPendingDeepLink(null);
    setError("");
  }, []);

  return {
    preview,
    installing,
    error,
    openInstallPreview,
    confirmInstall,
    dismiss,
  };
}

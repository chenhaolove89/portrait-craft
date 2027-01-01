import { presetDefaults } from "../i18n/protocol";
import { tr } from "../i18n";
import { invoke, isTauri } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { useCallback, useEffect, useRef, useState } from "react";
import { ApiHttpError, confirmCommunityInstallV2, previewCommunityInstallV2 } from "./client";
import { FALLBACK_PRESETS } from "./fallbackPresets";
import {
  detectChangedScopes,
  enforceChildSafeOnRecipe,
  extractPresetPayloadFromRecipe,
  inferPresetKindFromScopes,
} from "./presetStack";
import { createNeutralRecipe, fromPreset, normalizeRecipe, parsePresetShareCode } from "./recipes";
import { decodePc2ShareCodeOffline, isPortraitCraftDeepLink } from "./shareCodeV2";
import type {
  CommunityInstallPreview,
  PresetScope,
  PresetV2,
  PresetV2CreatePayload,
  WorkbenchRecipe,
} from "../types/api";

const DEEP_LINK_EVENT = "portrait-craft://deep-link";

type ColdStartDeepLinkRequest = { deep_link?: string; code?: string };

let pendingColdStartRequest: ColdStartDeepLinkRequest | null = null;
let tauriColdStartPromise: Promise<void> | null = null;
let browserColdStartChecked = false;
let browserColdStartUrlCleaned = false;

function loadTauriColdStartOnce(): Promise<void> {
  if (!tauriColdStartPromise) {
    tauriColdStartPromise = invoke<string[]>("take_pending_deep_links")
      .then((urls) => {
        if (Array.isArray(urls) && urls.length > 0 && !pendingColdStartRequest) {
          const first = urls.find((u) => isPortraitCraftDeepLink(u));
          if (first) pendingColdStartRequest = { deep_link: first };
        }
      })
      .catch(() => {});
  }
  return tauriColdStartPromise;
}

function peekBrowserColdStart(): ColdStartDeepLinkRequest | null {
  if (typeof window === "undefined") return pendingColdStartRequest;
  if (!browserColdStartChecked) {
    browserColdStartChecked = true;
    try {
      const currentUrl = new URL(window.location.href);
      const dl = currentUrl.searchParams.get("install_deeplink");
      const codeParam = currentUrl.searchParams.get("preset");
      if (dl && isPortraitCraftDeepLink(dl)) {
        pendingColdStartRequest = { deep_link: dl };
      } else if (codeParam && (codeParam.startsWith("PC2-") || codeParam.startsWith("PC1-"))) {
        pendingColdStartRequest = { code: codeParam };
      }
    } catch {
      // ignore invalid window search
    }
  }
  return pendingColdStartRequest;
}

function cleanBrowserColdStartUrl() {
  if (browserColdStartUrlCleaned || typeof window === "undefined") return;
  browserColdStartUrlCleaned = true;
  try {
    const currentUrl = new URL(window.location.href);
    if (currentUrl.searchParams.has("install_deeplink") || currentUrl.searchParams.has("preset")) {
      currentUrl.searchParams.delete("install_deeplink");
      currentUrl.searchParams.delete("preset");
      const cleaned = `${currentUrl.pathname}${currentUrl.search}${currentUrl.hash}`;
      window.history.replaceState(window.history.state, "", cleaned);
    }
  } catch {
    // ignore invalid window search
  }
}

export function resetDeepLinkColdStartCacheForTests() {
  pendingColdStartRequest = null;
  tauriColdStartPromise = null;
  browserColdStartChecked = false;
  browserColdStartUrlCleaned = false;
}

export function buildConfirmInstallPayload(
  preview: Pick<CommunityInstallPreview, "source_type" | "source_url" | "share_code">,
  pendingDeepLink: string | null,
  pendingExpectedSha256?: string,
): { code?: string; url?: string; deep_link?: string; expected_sha256?: string } | null {
  if (pendingDeepLink && isPortraitCraftDeepLink(pendingDeepLink)) {
    return pendingExpectedSha256
      ? { deep_link: pendingDeepLink, expected_sha256: pendingExpectedSha256 }
      : { deep_link: pendingDeepLink };
  }
  const remoteUrl =
    preview.source_url ||
    (pendingDeepLink && /^https?:\/\//i.test(pendingDeepLink) ? pendingDeepLink : null);
  if (
    remoteUrl &&
    (preview.source_type === "remote_url" ||
      preview.source_type === "feed_entry" ||
      !preview.share_code)
  ) {
    return pendingExpectedSha256
      ? { url: remoteUrl, expected_sha256: pendingExpectedSha256 }
      : { url: remoteUrl };
  }
  if (preview.share_code) {
    return { code: preview.share_code };
  }
  if (remoteUrl) {
    return pendingExpectedSha256
      ? { url: remoteUrl, expected_sha256: pendingExpectedSha256 }
      : { url: remoteUrl };
  }
  return null;
}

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
  const [pendingExpectedSha256, setPendingExpectedSha256] = useState<string | undefined>(undefined);
  const [preview, setPreview] = useState<CommunityInstallPreview | null>(null);
  const [installing, setInstalling] = useState(false);
  const [error, setError] = useState("");
  const previewSeqRef = useRef(0);
  const mountedRef = useRef(true);
  const enabledRef = useRef(enabled);
  const installingRef = useRef(installing);
  const activeColdStartRef = useRef<ColdStartDeepLinkRequest | null>(null);
  enabledRef.current = enabled;
  installingRef.current = installing;

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      previewSeqRef.current += 1;
      if (activeColdStartRef.current && !pendingColdStartRequest) {
        pendingColdStartRequest = activeColdStartRef.current;
        activeColdStartRef.current = null;
      }
    };
  }, []);

  useEffect(() => {
    if (!enabled) {
      if (!installingRef.current) {
        previewSeqRef.current += 1;
        if (activeColdStartRef.current && !pendingColdStartRequest) {
          pendingColdStartRequest = activeColdStartRef.current;
          activeColdStartRef.current = null;
        }
        setPreview(null);
        setPendingDeepLink(null);
        setPendingExpectedSha256(undefined);
        setError("");
      }
      return;
    }
    return () => {
      if (!installingRef.current) {
        previewSeqRef.current += 1;
        if (activeColdStartRef.current && !pendingColdStartRequest) {
          pendingColdStartRequest = activeColdStartRef.current;
          activeColdStartRef.current = null;
        }
      }
    };
  }, [enabled]);

  const openInstallPreview = useCallback(
    async (
      request: { deep_link?: string; code?: string; url?: string; expected_sha256?: string },
      options?: { coldStart?: ColdStartDeepLinkRequest },
    ): Promise<boolean> => {
      if (!enabledRef.current || installingRef.current) return false;
      const seq = ++previewSeqRef.current;
      setError("");
      try {
        const res = await previewCommunityInstallV2(request);
        if (!mountedRef.current || !enabledRef.current || installingRef.current || previewSeqRef.current !== seq) {
          return false;
        }
        if (options?.coldStart) {
          if (pendingColdStartRequest === options.coldStart) {
            pendingColdStartRequest = null;
          }
          activeColdStartRef.current = options.coldStart;
          cleanBrowserColdStartUrl();
        } else {
          activeColdStartRef.current = null;
        }
        setPendingDeepLink(request.deep_link || request.code || request.url || null);
        setPendingExpectedSha256(request.expected_sha256);
        setPreview(res);
        return true;
      } catch (err) {
        if (!mountedRef.current || !enabledRef.current || installingRef.current || previewSeqRef.current !== seq) {
          return false;
        }
        // Offline PC2 / PC1 fallback strictly when backend is unreachable (never bypass backend HTTP validation errors)
        const candidate = request.deep_link || request.code || "";
        if (!(err instanceof ApiHttpError) && candidate.includes("PC2-")) {
          try {
            const offlineReq = await decodePc2ShareCodeOffline(candidate);
            if (!mountedRef.current || !enabledRef.current || installingRef.current || previewSeqRef.current !== seq) {
              return false;
            }
            if (options?.coldStart) {
              if (pendingColdStartRequest === options.coldStart) {
                pendingColdStartRequest = null;
              }
              activeColdStartRef.current = options.coldStart;
              cleanBrowserColdStartUrl();
            } else {
              activeColdStartRef.current = null;
            }
            setPendingDeepLink(candidate);
            setPendingExpectedSha256(request.expected_sha256);
            setPreview({
              source_type: "pc2",
              source_label: tr("useDeepLinkInstall.communityInstallOffline"),
              has_external_lut: Boolean(offlineReq.payload.lut_bundle || offlineReq.payload.adjustments.lut),
              warnings: [tr("useDeepLinkInstall.theLocalEngineIsOfflineConfirm")],
              preset: offlineReq,
              share_code: candidate,
            });
            return true;
          } catch {
            // surface original error below
          }
        }
        if (!(err instanceof ApiHttpError) && candidate.includes("PC1-")) {
          try {
            const entry = parsePresetShareCode(candidate);
            const neutral = createNeutralRecipe(fromPreset(FALLBACK_PRESETS[0]));
            const rawObj = (
              entry.recipe && typeof entry.recipe === "object" ? entry.recipe : {}
            ) as Partial<WorkbenchRecipe>;
            const normalized = normalizeRecipe({
              ...neutral,
              ...rawObj,
              preset:
                typeof rawObj.preset === "string" && rawObj.preset.trim()
                  ? rawObj.preset
                  : neutral.preset,
              strength_overrides: {
                ...neutral.strength_overrides,
                ...(rawObj.strength_overrides && typeof rawObj.strength_overrides === "object"
                  ? rawObj.strength_overrides
                  : {}),
              },
              adjustments: {
                ...neutral.adjustments,
                ...(rawObj.adjustments && typeof rawObj.adjustments === "object"
                  ? rawObj.adjustments
                  : {}),
              },
            });
            const isChildSafe = normalized.preset === "child_safe";
            const safeRecipe = enforceChildSafeOnRecipe(normalized, isChildSafe);
            const detectedScopes = detectChangedScopes(safeRecipe);
            const finalScopes: PresetScope[] = detectedScopes.length
              ? detectedScopes
              : ["portrait.skin", "scene.tone_color"];
            const offlinePc1Req: PresetV2CreatePayload = {
              kind: inferPresetKindFromScopes(finalScopes),
              name: entry.name,
              category: entry.category || presetDefaults.community,
              tags: [presetDefaults.code, "PC1"],
              origin: { source: "community", imported_at: new Date().toISOString() },
              scopes: finalScopes,
              child_safe: isChildSafe,
              payload: extractPresetPayloadFromRecipe(safeRecipe, finalScopes),
            };
            if (!mountedRef.current || !enabledRef.current || installingRef.current || previewSeqRef.current !== seq) {
              return false;
            }
            if (options?.coldStart) {
              if (pendingColdStartRequest === options.coldStart) {
                pendingColdStartRequest = null;
              }
              activeColdStartRef.current = options.coldStart;
              cleanBrowserColdStartUrl();
            } else {
              activeColdStartRef.current = null;
            }
            setPendingDeepLink(candidate);
            setPendingExpectedSha256(request.expected_sha256);
            setPreview({
              source_type: "pc1",
              source_label: tr("useDeepLinkInstall.pc1CodeOffline"),
              has_external_lut: Boolean(offlinePc1Req.payload.adjustments.lut),
              warnings: [tr("useDeepLinkInstall.theLocalEngineIsOfflineConfirm")],
              preset: offlinePc1Req,
              share_code: candidate,
            });
            return true;
          } catch {
            // surface original error below
          }
        }
        if (!mountedRef.current || !enabledRef.current || previewSeqRef.current !== seq) return false;
        if (options?.coldStart) {
          if (pendingColdStartRequest === options.coldStart) {
            pendingColdStartRequest = null;
          }
          activeColdStartRef.current = null;
          cleanBrowserColdStartUrl();
        }
        onNotice(err instanceof Error ? tr("useDeepLinkInstall.cannotParseTheCommunityInstallLink", { message: err.message }) : tr("useDeepLinkInstall.cannotParseTheCommunityInstallLink2"));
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
      void loadTauriColdStartOnce().then(() => {
        if (!active || !pendingColdStartRequest) return;
        const req = pendingColdStartRequest;
        void openInstallPreview(req, { coldStart: req });
      });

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
    } else {
      // 2) Browser fallback (?install_deeplink=portraitcraft://... or ?preset=PC2-...)
      const browserColdStart = peekBrowserColdStart();
      if (browserColdStart) {
        void openInstallPreview(browserColdStart, { coldStart: browserColdStart });
      }
    }

    return () => {
      active = false;
      unlistenFn?.();
    };
  }, [enabled, openInstallPreview]);

  const confirmInstall = useCallback(async () => {
    if (!preview || installingRef.current) return;
    previewSeqRef.current += 1;
    activeColdStartRef.current = null;
    installingRef.current = true;
    setInstalling(true);
    setError("");
    try {
      const payload = buildConfirmInstallPayload(preview, pendingDeepLink, pendingExpectedSha256);
      if (!payload) throw new Error(tr("useDeepLinkInstall.missingInstallationSource"));

      try {
        const res = await confirmCommunityInstallV2(payload);
        if (!mountedRef.current) return;
        onInstalled(res.preset);
        onNotice(tr("useDeepLinkInstall.installedFromTheCommunityAndApplied", { name: res.preset.name }));
      } catch (installErr) {
        if (!mountedRef.current) return;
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
          category: draft.category || presetDefaults.community,
          tags: draft.tags || [presetDefaults.community],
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
        onNotice(tr("useDeepLinkInstall.engineOfflineKeptInMemoryAnd", { name: offlinePreset.name }));
      }
      if (mountedRef.current) {
        setPreview(null);
        setPendingDeepLink(null);
        setPendingExpectedSha256(undefined);
      }
    } catch (err) {
      if (mountedRef.current) {
        setError(err instanceof Error ? err.message : tr("communityPlazaView.presetInstallationFailed"));
      }
    } finally {
      installingRef.current = false;
      if (mountedRef.current) {
        setInstalling(false);
      }
    }
  }, [onInstalled, onNotice, pendingDeepLink, pendingExpectedSha256, preview]);

  const dismiss = useCallback(() => {
    if (installingRef.current) return;
    previewSeqRef.current += 1;
    activeColdStartRef.current = null;
    setPreview(null);
    setPendingDeepLink(null);
    setPendingExpectedSha256(undefined);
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

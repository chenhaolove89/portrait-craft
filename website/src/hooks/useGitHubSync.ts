import { useEffect, useState } from "react";
import { OFFICIAL_PRESETS, parsePresetInputAsync, type PresetItem } from "../data/presets";

export const GITHUB_REPO = "chenhaolove89/portrait-craft";
export const REPO_URL = `https://github.com/${GITHUB_REPO}`;
export const RELEASES_URL = `${REPO_URL}/releases`;
export const LATEST_RELEASE_URL = `${RELEASES_URL}/latest`;
export const LATEST_MSI_FALLBACK_URL = `${RELEASES_URL}/download/v0.2.2/Portrait.Craft_0.2.2_x64_en-US.msi`;
export const LATEST_EXE_FALLBACK_URL = `${RELEASES_URL}/download/v0.2.2/Portrait.Craft_0.2.2_x64-setup.exe`;
export const LATEST_APK_FALLBACK_URL = `${RELEASES_URL}/latest/download/Portrait-Craft-Mobile-android-arm64.apk`;
export const NEW_PRESET_ISSUE_URL = `${REPO_URL}/issues/new?template=preset-share.yml&labels=preset-share`;

export interface GitHubSyncState {
  latestTag: string;
  apkTag: string;
  msiUrl: string;
  msiSize: string;
  exeUrl: string;
  exeSize: string;
  shaUrl: string;
  shaName: string;
  apkUrl: string;
  apkSize: string;
  totalDownloads: number | null;
  stars: number | null;
  presets: PresetItem[];
  communityCount: number;
}

const formatMb = (bytes?: number): string =>
  bytes && bytes > 0 ? `${(bytes / (1024 * 1024)).toFixed(1)} MB` : "";

const parseIssueField = (body: string, heading: string): string => {
  const escaped = heading.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const match = body.match(new RegExp(`###\\s*${escaped}\\s*\\r?\\n+([\\s\\S]*?)(?=\\r?\\n###\\s|$)`, "i"));
  if (!match) return "";
  const val = match[1].trim();
  return val === "_No response_" ? "" : val;
};

const extractSafeImageUrl = (text: string): string => {
  if (!text) return "";
  return (
    text.match(/!\[[^\]]*\]\((https:\/\/[^)\s]+)\)/i)?.[1] ||
    text.match(/src=["'](https:\/\/[^"'\s]+)["']/i)?.[1] ||
    ""
  );
};

interface GhAsset {
  name: string;
  size: number;
  download_count?: number;
  browser_download_url: string;
}

interface GhRelease {
  tag_name?: string;
  draft?: boolean;
  html_url?: string;
  assets?: GhAsset[];
}

interface GhIssue {
  number: number;
  title?: string;
  body?: string;
  pull_request?: unknown;
  user?: { login?: string };
}

export function useGitHubSync(): GitHubSyncState {
  const [state, setState] = useState<GitHubSyncState>({
    latestTag: "v0.2.2",
    apkTag: "v0.2.2",
    msiUrl: LATEST_MSI_FALLBACK_URL,
    msiSize: "",
    exeUrl: LATEST_EXE_FALLBACK_URL,
    exeSize: "",
    shaUrl: RELEASES_URL,
    shaName: "",
    apkUrl: LATEST_APK_FALLBACK_URL,
    apkSize: "",
    totalDownloads: null,
    stars: null,
    presets: OFFICIAL_PRESETS,
    communityCount: 0,
  });

  useEffect(() => {
    const controller = new AbortController();
    const headers = { Accept: "application/vnd.github+json" };

    // 1. Releases
    fetch(`https://api.github.com/repos/${GITHUB_REPO}/releases?per_page=8`, {
      headers,
      signal: controller.signal,
    })
      .then((r) => (r.ok ? r.json() : null))
      .then((releases: GhRelease[] | null) => {
        if (!Array.isArray(releases) || releases.length === 0) return;
        const totalDownloads = releases.reduce(
          (sum, rel) => sum + (rel.assets?.reduce((s, a) => s + (a.download_count || 0), 0) ?? 0),
          0
        );
        const latest = releases.find((r) => !r.draft) || releases[0];
        const tag = latest.tag_name || "v0.2.2";
        const assets = latest.assets || [];

        const msiAsset = assets.find((a) => /\.msi$/i.test(a.name));
        const exeAsset = assets.find((a) => /\.exe$/i.test(a.name));
        const shaAsset = assets.find((a) => /sha256/i.test(a.name));

        const apkRelease =
          releases.find((r) => !r.draft && r.assets?.some((a) => /\.apk$/i.test(a.name))) || latest;
        const apkCandidates = (apkRelease.assets || []).filter((a) => /\.apk$/i.test(a.name));
        const apkAsset = apkCandidates.find((a) => /_\d+\.\d+/i.test(a.name)) || apkCandidates[0];

        setState((prev) => ({
          ...prev,
          latestTag: tag,
          apkTag: apkRelease.tag_name || tag,
          msiUrl: msiAsset?.browser_download_url || latest.html_url || prev.msiUrl,
          msiSize: formatMb(msiAsset?.size),
          exeUrl: exeAsset?.browser_download_url || latest.html_url || prev.exeUrl,
          exeSize: formatMb(exeAsset?.size),
          shaUrl: shaAsset?.browser_download_url || prev.shaUrl,
          shaName: shaAsset?.name || "",
          apkUrl: apkAsset?.browser_download_url || LATEST_APK_FALLBACK_URL,
          apkSize: formatMb(apkAsset?.size),
          totalDownloads,
        }));
      })
      .catch(() => {});

    // 2. Repo Stars
    fetch(`https://api.github.com/repos/${GITHUB_REPO}`, { headers, signal: controller.signal })
      .then((r) => (r.ok ? r.json() : null))
      .then((repo: { stargazers_count?: number } | null) => {
        if (typeof repo?.stargazers_count === "number") {
          setState((prev) => ({ ...prev, stars: repo.stargazers_count ?? null }));
        }
      })
      .catch(() => {});

    // 3. Community Preset Issues
    fetch(`https://api.github.com/repos/${GITHUB_REPO}/issues?labels=preset-share&state=open&per_page=30`, {
      headers,
      signal: controller.signal,
    })
      .then((r) => (r.ok ? r.json() : null))
      .then(async (issues: GhIssue[] | null) => {
        if (!Array.isArray(issues)) return;
        const communityItems: PresetItem[] = [];
        for (const issue of issues) {
          if (issue.pull_request) continue;
          const body = String(issue.body || "");
          try {
            const payloadField =
              parseIssueField(body, "分享码 (PC2-/PC1-...) 或配方 JSON") ||
              parseIssueField(body, "分享码 (PC1-...) 或配方 JSON") ||
              body;
            const decoded = await parsePresetInputAsync(payloadField);
            communityItems.push({
              id: `gh-issue-${issue.number}`,
              name:
                parseIssueField(body, "预设名称") ||
                String(issue.title || "").replace(/^\[[^\]]+\]\s*/, "") ||
                decoded.name,
              kind: decoded.kind,
              scopes: decoded.scopes,
              childSafe: decoded.childSafe,
              tags: decoded.tags,
              category: parseIssueField(body, "风格分类") || decoded.category || "商业精修",
              metaTag: `社区投稿 · #${issue.number}`,
              description: decoded.description,
              preset: decoded.preset,
              strengths: decoded.strengths,
              adjustments: decoded.adjustments,
              source: "community",
              author: issue.user?.login || "community",
              previewImage: extractSafeImageUrl(parseIssueField(body, "效果对比样张（可选）") || body),
            });
          } catch {
            // Skip invalid issues
          }
        }
        if (communityItems.length > 0) {
          setState((prev) => ({
            ...prev,
            presets: [...communityItems, ...OFFICIAL_PRESETS],
            communityCount: communityItems.length,
          }));
        }
      })
      .catch(() => {});

    return () => controller.abort();
  }, []);

  return state;
}

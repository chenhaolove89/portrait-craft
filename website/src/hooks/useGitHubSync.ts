import { useEffect, useState } from "react";

export const GITHUB_REPO = "chenhaolove89/portrait-craft";
export const REPO_URL = `https://github.com/${GITHUB_REPO}`;
export const RELEASES_URL = `${REPO_URL}/releases`;
export const LATEST_MSI_FALLBACK_URL = `${RELEASES_URL}/download/v0.4.0/Portrait.Craft_0.4.0_x64_en-US.msi`;
export const LATEST_EXE_FALLBACK_URL = `${RELEASES_URL}/download/v0.4.0/Portrait.Craft_0.4.0_x64-setup.exe`;
export const LATEST_APK_FALLBACK_URL = `${RELEASES_URL}/latest/download/Portrait-Craft-Mobile-android-arm64.apk`;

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
}

const formatMb = (bytes?: number): string =>
  bytes && bytes > 0 ? `${(bytes / (1024 * 1024)).toFixed(1)} MB` : "";

interface GhAsset {
  name: string;
  size: number;
  download_count?: number;
  browser_download_url: string;
}

interface GhRelease {
  tag_name?: string;
  draft?: boolean;
  prerelease?: boolean;
  html_url?: string;
  assets?: GhAsset[];
}

export function useGitHubSync(): GitHubSyncState {
  const [state, setState] = useState<GitHubSyncState>({
    latestTag: "v0.4.0",
    apkTag: "v0.4.0",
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
  });

  useEffect(() => {
    const controller = new AbortController();
    const headers = { Accept: "application/vnd.github+json" };

    fetch(`https://api.github.com/repos/${GITHUB_REPO}/releases?per_page=15`, {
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
        const stableReleases = releases.filter((r) => !r.draft && !r.prerelease);
        const latest = stableReleases[0];
        if (!latest) return;
        const tag = latest.tag_name || "v0.4.0";
        const assets = latest.assets || [];

        const msiAsset = assets.find((a) => /\.msi$/i.test(a.name));
        const exeAsset = assets.find((a) => /\.exe$/i.test(a.name));
        const shaAsset = assets.find((a) => /sha256/i.test(a.name));

        const apkRelease =
          stableReleases.find((r) => r.assets?.some((a) => /\.apk$/i.test(a.name))) || latest;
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

    fetch(`https://api.github.com/repos/${GITHUB_REPO}`, { headers, signal: controller.signal })
      .then((r) => (r.ok ? r.json() : null))
      .then((repo: { stargazers_count?: number } | null) => {
        if (typeof repo?.stargazers_count === "number") {
          setState((prev) => ({ ...prev, stars: repo.stargazers_count ?? null }));
        }
      })
      .catch(() => {});

    return () => controller.abort();
  }, []);

  return state;
}

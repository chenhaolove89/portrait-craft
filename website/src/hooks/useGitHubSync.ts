import { useEffect, useState } from "react";

export const GITHUB_REPO = "chenhaolove89/portrait-craft";
export const REPO_URL = `https://github.com/${GITHUB_REPO}`;
export const RELEASES_URL = `${REPO_URL}/releases`;
export const LATEST_MSI_FALLBACK_URL = `${RELEASES_URL}/download/v0.4.0/Portrait.Craft_0.4.0_x64_en-US.msi`;
export const LATEST_EXE_FALLBACK_URL = `${RELEASES_URL}/download/v0.4.0/Portrait.Craft_0.4.0_x64-setup.exe`;
export const LATEST_APK_FALLBACK_URL = `${RELEASES_URL}/latest/download/Portrait-Craft-Mobile-android-arm64.apk`;

export interface BetaReleaseState {
  tag: string;
  releaseUrl: string;
  winUrl: string | null;
  winExt: ".msi" | ".exe";
  winSize: string;
  apkUrl: string | null;
  apkSize: string;
  shaUrl: string;
}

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
  beta: BetaReleaseState | null;
  totalDownloads: number | null;
  stars: number | null;
}

const formatFileSize = (bytes?: number): string => {
  if (!bytes || bytes <= 0) return "";
  const gib = 1024 * 1024 * 1024;
  if (bytes >= gib) return `${(bytes / gib).toFixed(2)} GB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
};

const SEMVER_TAG_RE =
  /^v?(\d+)\.(\d+)\.(\d+)(?:-(alpha|beta|rc)(?:\.(\d+))?)?$/i;

const STAGE_RANK: Record<string, number> = {
  alpha: 1,
  beta: 2,
  rc: 3,
  stable: 4,
};

export function compareSemverTags(a: string, b: string): number {
  const ma = SEMVER_TAG_RE.exec(a.trim());
  const mb = SEMVER_TAG_RE.exec(b.trim());
  if (!ma || !mb) return 0;
  for (let i = 1; i <= 3; i += 1) {
    const diff = Number(ma[i]) - Number(mb[i]);
    if (diff !== 0) return diff;
  }
  const stageA = STAGE_RANK[(ma[4] || "stable").toLowerCase()] ?? 0;
  const stageB = STAGE_RANK[(mb[4] || "stable").toLowerCase()] ?? 0;
  if (stageA !== stageB) return stageA - stageB;
  return Number(ma[5] || 0) - Number(mb[5] || 0);
}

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
    beta: null,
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

        // Pick newest non-draft prerelease that is strictly newer than the latest stable release
        const betaCandidates = releases
          .filter(
            (r) =>
              !r.draft &&
              r.prerelease &&
              typeof r.tag_name === "string" &&
              compareSemverTags(r.tag_name, tag) > 0 &&
              (r.assets?.length ?? 0) > 0
          )
          .sort((a, b) => compareSemverTags(b.tag_name || "", a.tag_name || ""));

        let beta: BetaReleaseState | null = null;
        const latestBeta = betaCandidates[0];
        if (latestBeta?.tag_name) {
          const bAssets = latestBeta.assets || [];
          const bMsi = bAssets.find((a) => /\.msi$/i.test(a.name));
          const bExe = bAssets.find((a) => /\.exe$/i.test(a.name));
          const bWin = bMsi || bExe;
          const bApkList = bAssets.filter((a) => /\.apk$/i.test(a.name));
          const bApk = bApkList.find((a) => /_\d+\.\d+/i.test(a.name)) || bApkList[0];
          const bSha = bAssets.find((a) => /sha256/i.test(a.name));
          if (bWin || bApk) {
            beta = {
              tag: latestBeta.tag_name,
              releaseUrl: latestBeta.html_url || `${RELEASES_URL}/tag/${latestBeta.tag_name}`,
              winUrl: bWin?.browser_download_url || null,
              winExt: bMsi ? ".msi" : ".exe",
              winSize: formatFileSize(bWin?.size),
              apkUrl: bApk?.browser_download_url || null,
              apkSize: formatFileSize(bApk?.size),
              shaUrl: bSha?.browser_download_url || latestBeta.html_url || RELEASES_URL,
            };
          }
        }

        setState((prev) => ({
          ...prev,
          latestTag: tag,
          apkTag: apkRelease.tag_name || tag,
          msiUrl: msiAsset?.browser_download_url || latest.html_url || prev.msiUrl,
          msiSize: formatFileSize(msiAsset?.size),
          exeUrl: exeAsset?.browser_download_url || latest.html_url || prev.exeUrl,
          exeSize: formatFileSize(exeAsset?.size),
          shaUrl: shaAsset?.browser_download_url || prev.shaUrl,
          shaName: shaAsset?.name || "",
          apkUrl: apkAsset?.browser_download_url || LATEST_APK_FALLBACK_URL,
          apkSize: formatFileSize(apkAsset?.size),
          beta,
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

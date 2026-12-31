import { useEffect, useState } from "react";

export const GITHUB_REPO = "chenhaolove89/portrait-craft";
export const REPO_URL = `https://github.com/${GITHUB_REPO}`;
export const RELEASES_URL = `${REPO_URL}/releases`;
export const LATEST_MSI_FALLBACK_URL = `${RELEASES_URL}/download/v0.4.1/Portrait.Craft.Personal_0.4.1_x64_en-US.msi`;
export const LATEST_EXE_FALLBACK_URL = `${RELEASES_URL}/download/v0.4.1/Portrait.Craft.Personal_0.4.1_x64-setup.exe`;
export const LATEST_APK_FALLBACK_URL = `${RELEASES_URL}/latest/download/Portrait-Craft-Mobile-android-arm64.apk`;

interface MacDownload {
  version: string;
  metal?: boolean;
  dmgUrl: string;
  dmgSize: string;
  releaseUrl: string;
  shaUrl: string | null;
}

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
  macStable: MacDownload;
  macPreview: MacDownload | null;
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

interface ReleasesSnapshotPayload {
  generatedAt?: string;
  stars?: number | null;
  releases?: GhRelease[];
}

// Stable DMGs ship with the corresponding Windows release. Mac betas have separate tags.
const MAC_PREFIX = "mac-preview-";
const MAC_STABLE_VERSION = "0.4.1";
const MAC_STABLE_BASE = `${RELEASES_URL}/download/v${MAC_STABLE_VERSION}`;
const MAC_STABLE_GUIDE = `${REPO_URL}/blob/mac-stable-${MAC_STABLE_VERSION}/docs/apple-silicon-gpu.md`;

// Only this tested Metal build is public on the site. Other mac-metal tags
// are independent experiments, even when they share the same version.
const METAL_VERSION = "0.4.2-beta.2";
const METAL_BUILD = "b7b9d2e4";
const METAL_TAG = `mac-metal-${METAL_VERSION}-${METAL_BUILD}`;
const METAL_BASE = `${RELEASES_URL}/download/${METAL_TAG}`;
const METAL_BYTES = 450767310;
const METAL_PREVIEW: MacDownload = {
  version: METAL_VERSION,
  metal: true,
  dmgUrl: `${METAL_BASE}/Portrait-Craft-Preview-${METAL_VERSION}-metal-${METAL_BUILD}-arm64.dmg`,
  dmgSize: formatFileSize(METAL_BYTES),
  releaseUrl: `${RELEASES_URL}/tag/${METAL_TAG}`,
  shaUrl: `${METAL_BASE}/SHA256SUMS.txt`,
};

function newestMacDownload(releases: GhRelease[], preview: boolean): MacDownload | null {
  let latest: MacDownload | null = null;
  for (const release of releases) {
    const tag = release.tag_name;
    if (release.draft || !tag || Boolean(release.prerelease) !== preview) continue;
    if (preview && !tag.startsWith(MAC_PREFIX)) continue;
    const version = preview ? tag.slice(MAC_PREFIX.length) : tag.replace(/^v/, "");
    const parsed = SEMVER_TAG_RE.exec(version);
    if (!parsed || Boolean(parsed[4]) !== preview) continue;
    // Older archives predate this Apple Silicon build. A stale snapshot must not offer them.
    if (!preview && compareSemverTags(version, MAC_STABLE_VERSION) < 0) continue;
    if (latest && compareSemverTags(version, latest.version) <= 0) continue;
    const assets = release.assets || [];
    const dmg = assets.find((a) => /[-_](arm64|aarch64)\.dmg$/i.test(a.name));
    if (!dmg?.browser_download_url) continue;
    const sha = assets.find((a) => /^SHA256SUMS_macOS\.txt$/i.test(a.name))
      ?? assets.find((a) => /^SHA256SUMS\.txt$/i.test(a.name));
    latest = {
      version,
      dmgUrl: dmg.browser_download_url,
      dmgSize: formatFileSize(dmg.size),
      releaseUrl: tag === `v${MAC_STABLE_VERSION}`
        ? MAC_STABLE_GUIDE
        : release.html_url || `${RELEASES_URL}/tag/${tag}`,
      shaUrl: sha?.browser_download_url || null,
    };
  }
  return latest;
}

function newestMacPreview(releases: GhRelease[]): MacDownload | null {
  const preview = newestMacDownload(releases, true);
  if (preview && compareSemverTags(preview.version, METAL_VERSION) > 0) return preview;

  const assets = releases.find((r) => r.tag_name === METAL_TAG && r.prerelease && !r.draft)?.assets;
  const hasDmg = assets?.some((a) => a.browser_download_url === METAL_PREVIEW.dmgUrl && a.size === METAL_BYTES);
  const hasSum = assets?.some((a) => a.browser_download_url === METAL_PREVIEW.shaUrl && a.size > 0);
  return hasDmg && hasSum ? METAL_PREVIEW : preview;
}

const CACHE_KEY = "pc-site-gh-sync-v4";

const DEFAULT_STATE: GitHubSyncState = {
  latestTag: "v0.4.1",
  apkTag: "v0.4.1",
  msiUrl: LATEST_MSI_FALLBACK_URL,
  msiSize: "",
  exeUrl: LATEST_EXE_FALLBACK_URL,
  exeSize: "",
  shaUrl: RELEASES_URL,
  shaName: "",
  apkUrl: LATEST_APK_FALLBACK_URL,
  apkSize: "",
  macStable: {
    version: MAC_STABLE_VERSION,
    dmgUrl: `${MAC_STABLE_BASE}/Portrait-Craft-Personal-${MAC_STABLE_VERSION}-arm64.dmg`,
    dmgSize: "",
    releaseUrl: MAC_STABLE_GUIDE,
    shaUrl: `${MAC_STABLE_BASE}/SHA256SUMS_macOS.txt`,
  },
  macPreview: METAL_PREVIEW,
  beta: null,
  totalDownloads: null,
  stars: null,
};

function readCachedState(): GitHubSyncState {
  if (typeof window === "undefined") return DEFAULT_STATE;
  try {
    const raw = window.localStorage.getItem(CACHE_KEY);
    if (!raw) return DEFAULT_STATE;
    const parsed = JSON.parse(raw) as Partial<GitHubSyncState> | null;
    if (!parsed || typeof parsed !== "object" || typeof parsed.latestTag !== "string") {
      return DEFAULT_STATE;
    }
    return {
      ...DEFAULT_STATE,
      ...parsed,
      macStable: parsed.macStable?.dmgUrl ? parsed.macStable : DEFAULT_STATE.macStable,
      macPreview: parsed.macPreview?.dmgUrl ? parsed.macPreview : null,
      beta:
        parsed.beta && typeof parsed.beta === "object" && typeof parsed.beta.tag === "string"
          ? parsed.beta
          : null,
    };
  } catch {
    return DEFAULT_STATE;
  }
}

function writeCachedState(state: GitHubSyncState): void {
  if (typeof window === "undefined") return;
  try {
    window.localStorage.setItem(CACHE_KEY, JSON.stringify(state));
  } catch {
    // ignore storage quota/privacy mode errors
  }
}

export function applyReleasesToState(
  releases: GhRelease[],
  prev: GitHubSyncState = DEFAULT_STATE,
  starsOverride?: number | null
): GitHubSyncState | null {
  if (!Array.isArray(releases) || releases.length === 0) return null;
  const totalDownloads = releases.reduce(
    (sum, rel) => sum + (rel.assets?.reduce((s, a) => s + (a.download_count || 0), 0) ?? 0),
    0
  );
  const stableReleases = releases.filter((r) => !r.draft && !r.prerelease);
  const latest = stableReleases[0];
  const macStable = newestMacDownload(releases, false) ?? prev.macStable;
  const candidate = newestMacPreview(releases);
  const macPreview = candidate && compareSemverTags(candidate.version, macStable.version) > 0
    ? candidate
    : null;
  if (!latest) return { ...prev, macStable, macPreview };
  const tag = latest.tag_name || "v0.4.1";
  const assets = latest.assets || [];

  const msiAsset = assets.find((a) => /\.msi$/i.test(a.name));
  const exeAsset = assets.find((a) => /\.exe$/i.test(a.name));
  const shaAsset = assets.find((a) => /^SHA256SUMS\.txt$/i.test(a.name));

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
        r.assets?.some((a) => /\.(exe|msi|apk)$/i.test(a.name))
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
    const bSha = bAssets.find((a) => /^SHA256SUMS\.txt$/i.test(a.name));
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

  return {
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
    macStable,
    macPreview,
    beta,
    totalDownloads,
    stars: typeof starsOverride === "number" ? starsOverride : prev.stars,
  };
}

export function useGitHubSync(): GitHubSyncState {
  const [state, setState] = useState<GitHubSyncState>(readCachedState);

  useEffect(() => {
    const controller = new AbortController();
    const headers = { Accept: "application/vnd.github+json" };
    let liveReleasesLoaded = false;

    const commitReleases = (
      releases: GhRelease[],
      source: "snapshot" | "live",
      starsOverride?: number | null
    ) => {
      if (source === "snapshot" && liveReleasesLoaded) return;
      if (source === "live") liveReleasesLoaded = true;
      setState((prev) => {
        const next = applyReleasesToState(releases, prev, starsOverride);
        if (!next) return prev;
        writeCachedState(next);
        return next;
      });
    };

    // 1) Primary: same-origin static snapshot built & refreshed by GitHub Pages CDN
    //    (immune to api.github.com 60 req/hr unauthenticated rate limits and GFW/proxy resets)
    fetch(`${import.meta.env.BASE_URL}releases-snapshot.json`, {
      cache: "no-cache",
      signal: controller.signal,
    })
      .then((r) => (r.ok ? r.json() : null))
      .then((snapshot: ReleasesSnapshotPayload | null) => {
        if (!snapshot || !Array.isArray(snapshot.releases)) return;
        commitReleases(snapshot.releases, "snapshot", snapshot.stars);
      })
      .catch(() => {});

    // 2) Secondary: best-effort live refresh from GitHub API for real-time counts & brand-new tags
    fetch(`https://api.github.com/repos/${GITHUB_REPO}/releases?per_page=15`, {
      headers,
      signal: controller.signal,
    })
      .then((r) => (r.ok ? r.json() : null))
      .then((releases: GhRelease[] | null) => {
        if (!Array.isArray(releases) || releases.length === 0) return;
        commitReleases(releases, "live");
      })
      .catch(() => {});

    fetch(`https://api.github.com/repos/${GITHUB_REPO}`, { headers, signal: controller.signal })
      .then((r) => (r.ok ? r.json() : null))
      .then((repo: { stargazers_count?: number } | null) => {
        if (typeof repo?.stargazers_count === "number") {
          setState((prev) => {
            const next = { ...prev, stars: repo.stargazers_count ?? null };
            writeCachedState(next);
            return next;
          });
        }
      })
      .catch(() => {});

    return () => controller.abort();
  }, []);

  return state;
}

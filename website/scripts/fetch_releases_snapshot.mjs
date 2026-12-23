#!/usr/bin/env node
/**
 * Fetches GitHub Releases & star count during website build / Pages deployment
 * and writes a compact same-origin snapshot to `website/public/releases-snapshot.json`.
 *
 * Served directly from GitHub Pages CDN so visitors behind shared IPs, proxies,
 * or GitHub API rate limits (60 req/hr unauthenticated) always see up-to-date
 * Stable and Public Beta downloads reliably on first load.
 */

import { mkdir, writeFile } from "node:fs/promises";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const OUT_PATH = resolve(__dirname, "../public/releases-snapshot.json");
const REPO = process.env.GITHUB_REPOSITORY || "chenhaolove89/portrait-craft";
const TOKEN = process.env.GH_TOKEN || process.env.GITHUB_TOKEN || "";

const headers = {
  Accept: "application/vnd.github+json",
  "User-Agent": "portrait-craft-website-snapshot",
  ...(TOKEN ? { Authorization: `Bearer ${TOKEN}` } : {}),
};

async function fetchJson(url) {
  const res = await fetch(url, { headers });
  if (!res.ok) {
    throw new Error(`HTTP ${res.status} fetching ${url}`);
  }
  return res.json();
}

async function main() {
  try {
    const [releasesRaw, repoRaw] = await Promise.all([
      fetchJson(`https://api.github.com/repos/${REPO}/releases?per_page=15`),
      fetchJson(`https://api.github.com/repos/${REPO}`).catch(() => null),
    ]);

    if (!Array.isArray(releasesRaw) || releasesRaw.length === 0) {
      throw new Error("Empty releases response from GitHub API");
    }

    const releases = releasesRaw.map((rel) => ({
      tag_name: rel.tag_name ?? "",
      draft: Boolean(rel.draft),
      prerelease: Boolean(rel.prerelease),
      html_url: rel.html_url ?? "",
      assets: Array.isArray(rel.assets)
        ? rel.assets.map((asset) => ({
            name: asset.name ?? "",
            size: typeof asset.size === "number" ? asset.size : 0,
            download_count: typeof asset.download_count === "number" ? asset.download_count : 0,
            browser_download_url: asset.browser_download_url ?? "",
          }))
        : [],
    }));

    const payload = {
      generatedAt: new Date().toISOString(),
      stars: typeof repoRaw?.stargazers_count === "number" ? repoRaw.stargazers_count : null,
      releases,
    };

    await mkdir(dirname(OUT_PATH), { recursive: true });
    await writeFile(OUT_PATH, `${JSON.stringify(payload, null, 2)}\n`, "utf8");
    console.log(
      `[releases-snapshot] Wrote ${releases.length} releases (stars=${payload.stars}) to ${OUT_PATH}`
    );
  } catch (err) {
    console.warn(
      `[releases-snapshot] Skipped live fetch (${err instanceof Error ? err.message : String(err)}); keeping existing snapshot if present.`
    );
  }
}

await main();

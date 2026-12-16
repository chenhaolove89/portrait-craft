import type { FolderInspection } from "../types/api";
import { getApiBaseUrl, getBackendConnectionProfile } from "./client";
import {
  isNativeLocalMediaAvailable,
  scanLocalMediaFolder,
  uploadLocalAssetToActiveBackend,
} from "./localMedia";

export type RemoteAssetRef =
  | { kind: "local_path"; path: string; variant?: "proxy_2k" | "original" }
  | { kind: "nas_path"; nas_mount: string; rel_path: string; variant?: "proxy_2k" | "original" }
  | { kind: "object_key"; asset_id: string; variant: "proxy_2k" | "original" };

export interface NasPrefixMapping {
  /** Local client mount prefix (e.g. `Z:\\RAW` or `/Volumes/StudioNAS/RAW`). */
  localPrefix: string;
  /** Read-only NAS mount alias configured on the remote 5090 server (e.g. `studio_raw`). */
  nasMount: string;
}

const NAS_MAPPING_STORAGE_KEY = "portrait-craft.nas-prefix-mappings.v1";

const resolvedAssetCache = new Map<string, RemoteAssetRef>();
const inflightUploads = new Map<string, Promise<RemoteAssetRef>>();
let memoryNasMappings: NasPrefixMapping[] | null = null;

function normalizePathSlashes(raw: string): string {
  return raw.trim().replace(/\\/g, "/").replace(/\/+$/, "");
}

export function loadNasPrefixMappings(): NasPrefixMapping[] {
  if (memoryNasMappings) return memoryNasMappings.map((m) => ({ ...m }));
  try {
    if (typeof window === "undefined" || !window.localStorage) return [];
    const raw = window.localStorage.getItem(NAS_MAPPING_STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    const valid: NasPrefixMapping[] = parsed
      .filter(
        (item): item is NasPrefixMapping =>
          Boolean(item) &&
          typeof item.localPrefix === "string" &&
          item.localPrefix.trim().length > 0 &&
          typeof item.nasMount === "string" &&
          item.nasMount.trim().length > 0,
      )
      .map((item) => ({
        localPrefix: normalizePathSlashes(item.localPrefix),
        nasMount: item.nasMount.trim(),
      }));
    memoryNasMappings = valid;
    return valid.map((m) => ({ ...m }));
  } catch {
    return [];
  }
}

export function saveNasPrefixMappings(mappings: NasPrefixMapping[]): void {
  const cleaned = mappings
    .filter((m) => m.localPrefix.trim() && m.nasMount.trim())
    .map((m) => ({
      localPrefix: normalizePathSlashes(m.localPrefix),
      nasMount: m.nasMount.trim(),
    }));
  memoryNasMappings = cleaned;
  clearRemoteAssetCache();
  try {
    if (typeof window !== "undefined" && window.localStorage) {
      window.localStorage.setItem(NAS_MAPPING_STORAGE_KEY, JSON.stringify(cleaned));
    }
  } catch {
    // ignore storage errors
  }
}

export function clearRemoteAssetCache(): void {
  resolvedAssetCache.clear();
  inflightUploads.clear();
}

export function isRemoteBackendMode(): boolean {
  const profile = getBackendConnectionProfile();
  return profile.mode === "lan_server" || profile.mode === "cloud_saas";
}

/**
 * Match a local file path against configured NAS share prefix mappings for zero-copy LAN 5090 rendering.
 */
export function matchNasAssetRef(
  localPath: string,
  mappings: ReadonlyArray<NasPrefixMapping> = loadNasPrefixMappings(),
): RemoteAssetRef | null {
  const normFile = normalizePathSlashes(localPath);
  const normFileLower = normFile.toLowerCase();

  // Prefer the longest matching prefix when nested mounts exist.
  const ordered = [...mappings].sort((a, b) => b.localPrefix.length - a.localPrefix.length);
  for (const mapping of ordered) {
    const prefix = normalizePathSlashes(mapping.localPrefix);
    if (!prefix) continue;
    const prefixLower = prefix.toLowerCase();
    if (normFileLower.startsWith(`${prefixLower}/`)) {
      const rel = normFile.slice(prefix.length + 1);
      if (rel && !rel.split("/").some((seg) => seg === "" || seg === "." || seg === "..")) {
        return {
          kind: "nas_path",
          nas_mount: mapping.nasMount,
          rel_path: rel,
          variant: "original",
        };
      }
    }
  }
  return null;
}

/**
 * L0 local folder scan for thin-client remote mode (zero server round-trip).
 */
export async function inspectFolderLocallyForRemoteMode(
  folder: string,
  recursive = false,
): Promise<FolderInspection> {
  const scan = await scanLocalMediaFolder(folder, recursive);
  const images = scan.items.map((item) => ({
    filename: item.filename,
    path: item.path,
    is_raw: item.is_raw,
  }));
  const rawCount = scan.raw_files;
  const rasterCount = Math.max(0, scan.total_files - rawCount);
  return {
    folder: scan.root,
    exists: true,
    total_files: scan.total_files,
    supported_images: scan.total_files,
    raw_count: rawCount,
    raster_count: rasterCount,
    images,
    warnings: [],
  };
}

export interface RemoteAssetResolverDeps {
  isRemote?: () => boolean;
  isNative?: () => boolean;
  getBaseUrl?: () => string;
  getNasMappings?: () => NasPrefixMapping[];
  uploadAsset?: typeof uploadLocalAssetToActiveBackend;
}

/**
 * Resolve a local photo path to a transport-agnostic `RemoteAssetRef` when connected to a
 * LAN RTX 5090 or Cloud SaaS server. Returns `null` in `local_sidecar` mode so requests use `input_path`.
 */
export async function resolveRemoteAssetForPath(
  localPath: string,
  variant: "proxy_2k" | "original" = "original",
  deps?: RemoteAssetResolverDeps,
): Promise<RemoteAssetRef | null> {
  const remote = deps?.isRemote ? deps.isRemote() : isRemoteBackendMode();
  if (!remote) return null;

  const trimmed = localPath.trim();
  if (!trimmed) return null;

  // 1. Prefer zero-copy studio NAS mount mapping whenever matched (even outside Tauri)
  const nasMatch = matchNasAssetRef(trimmed, deps?.getNasMappings ? deps.getNasMappings() : undefined);
  if (nasMatch) {
    return nasMatch;
  }

  // 2. Otherwise use native Tauri Rust chunked upload with SHA-256 instant deduplication
  const native = deps?.isNative ? deps.isNative() : isNativeLocalMediaAvailable();
  if (!native) return null;

  const base = deps?.getBaseUrl ? deps.getBaseUrl() : getApiBaseUrl();
  const cacheKey = `${base}|${variant}|${trimmed}`;
  const cached = resolvedAssetCache.get(cacheKey);
  if (cached) return cached;

  const inflight = inflightUploads.get(cacheKey);
  if (inflight) return inflight;

  const uploader = deps?.uploadAsset ?? uploadLocalAssetToActiveBackend;
  const promise = uploader(trimmed, variant)
    .then((uploaded) => {
      const ref: RemoteAssetRef = {
        kind: "object_key",
        asset_id: uploaded.asset.asset_id,
        variant: uploaded.asset.variant,
      };
      resolvedAssetCache.set(cacheKey, ref);
      return ref;
    })
    .finally(() => {
      inflightUploads.delete(cacheKey);
    });

  inflightUploads.set(cacheKey, promise);
  return promise;
}

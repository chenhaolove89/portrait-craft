import { nativeFailure } from "../i18n/native";
import { tr } from "../i18n";
import { invoke, isTauri } from "@tauri-apps/api/core";
import { getApiBaseUrl, getBackendConnectionProfile } from "./client";

export interface LocalMediaItem {
  path: string;
  filename: string;
  extension: string;
  is_raw: boolean;
  size_bytes: number;
  modified_epoch_ms: number;
  companion_raw_path: string | null;
}

export interface LocalFolderScanResult {
  root: string;
  recursive: boolean;
  total_files: number;
  raw_files: number;
  total_bytes: number;
  items: LocalMediaItem[];
}

export interface LocalPreviewResult {
  path: string;
  is_raw: boolean;
  mime_type: string;
  width: number | null;
  height: number | null;
  preview_bytes: number;
  data_url: string;
}

export interface LocalFileFingerprint {
  path: string;
  filename: string;
  size_bytes: number;
  sha256: string;
}

export interface ChunkedUploadResult {
  deduplicated: boolean;
  uploaded_bytes: number;
  chunks_sent: number;
  sha256: string;
  asset: {
    kind: "object_key";
    asset_id: string;
    variant: "proxy_2k" | "original";
  };
  record?: Record<string, unknown> | null;
}

export function isNativeLocalMediaAvailable(): boolean {
  return isTauri();
}

export async function scanLocalMediaFolder(
  dir: string,
  recursive = false,
): Promise<LocalFolderScanResult> {
  if (!isTauri()) {
    throw new Error(tr("localMedia.fastRawScanningRequiresTheTauri"));
  }
  return invoke<LocalFolderScanResult>("scan_local_media_folder", { dir, recursive }).catch(nativeFailure);
}

export async function extractLocalRawPreview(path: string): Promise<LocalPreviewResult> {
  if (!isTauri()) {
    throw new Error(tr("localMedia.embeddedRawPreviewExtractionRequiresThe"));
  }
  return invoke<LocalPreviewResult>("extract_local_raw_preview", { path }).catch(nativeFailure);
}

export async function computeLocalFileSha256(path: string): Promise<LocalFileFingerprint> {
  if (!isTauri()) {
    throw new Error(tr("localMedia.streamingSha256RequiresTheDesktop"));
  }
  return invoke<LocalFileFingerprint>("compute_local_file_sha256", { path }).catch(nativeFailure);
}

export async function uploadLocalAssetToActiveBackend(
  path: string,
  variant: "proxy_2k" | "original" = "original",
  chunkSize?: number,
): Promise<ChunkedUploadResult> {
  if (!isTauri()) {
    throw new Error(tr("localMedia.nativeChunkedUploadsRequireTheDesktop"));
  }
  const profile = getBackendConnectionProfile();
  return invoke<ChunkedUploadResult>("upload_local_asset_chunked", {
    endpoint: getApiBaseUrl(),
    token: profile.token ?? null,
    path,
    variant,
    chunkSize: chunkSize ?? null,
  }).catch(nativeFailure);
}

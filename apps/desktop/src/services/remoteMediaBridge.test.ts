import { afterEach, describe, expect, it, vi } from "vitest";
import { configureBackendConnection } from "./client";
import {
  clearRemoteAssetCache,
  matchNasAssetRef,
  resolveRemoteAssetForPath,
  saveNasPrefixMappings,
} from "./remoteMediaBridge";

describe("remoteMediaBridge — NAS zero-copy mapping & deduplicated chunked upload", () => {
  afterEach(() => {
    clearRemoteAssetCache();
    saveNasPrefixMappings([]);
    configureBackendConnection(null);
  });

  it("matches longest Windows/macOS NAS prefix cleanly and rejects traversal", () => {
    const mappings = [
      { localPrefix: "Z:\\Studio", nasMount: "studio_root" },
      { localPrefix: "Z:\\Studio\\WeddingRAW", nasMount: "studio_raw" },
    ];
    expect(matchNasAssetRef("Z:\\Studio\\WeddingRAW\\2026\\DSC01.ARW", mappings)).toEqual({
      kind: "nas_path",
      nas_mount: "studio_raw",
      rel_path: "2026/DSC01.ARW",
      variant: "original",
    });
    expect(matchNasAssetRef("Z:\\Studio\\WeddingRAW\\..\\secret.ARW", mappings)).toBeNull();
    expect(matchNasAssetRef("D:\\LocalOnly\\IMG_1.JPG", mappings)).toBeNull();
  });

  it("returns null in local_sidecar mode without touching remote uploader", async () => {
    const uploader = vi.fn();
    const res = await resolveRemoteAssetForPath("D:\\Photos\\A.ARW", "proxy_2k", {
      isRemote: () => false,
      isNative: () => true,
      uploadAsset: uploader,
    });
    expect(res).toBeNull();
    expect(uploader).not.toHaveBeenCalled();
  });

  it("deduplicates concurrent and repeated uploads per backend URL and variant", async () => {
    const uploader = vi.fn(async () => ({
      deduplicated: false,
      uploaded_bytes: 102400,
      chunks_sent: 1,
      sha256: "a".repeat(64),
      asset: {
        kind: "object_key" as const,
        asset_id: "a".repeat(64),
        variant: "proxy_2k" as const,
      },
    }));

    const deps = {
      isRemote: () => true,
      isNative: () => true,
      getBaseUrl: () => "http://192.168.1.50:8765",
      getNasMappings: () => [],
      uploadAsset: uploader,
    };

    const [r1, r2] = await Promise.all([
      resolveRemoteAssetForPath("D:\\Shoot\\P01.ARW", "proxy_2k", deps),
      resolveRemoteAssetForPath("D:\\Shoot\\P01.ARW", "proxy_2k", deps),
    ]);
    const r3 = await resolveRemoteAssetForPath("D:\\Shoot\\P01.ARW", "proxy_2k", deps);

    expect(uploader).toHaveBeenCalledTimes(1);
    expect(r1).toEqual({ kind: "object_key", asset_id: "a".repeat(64), variant: "proxy_2k" });
    expect(r2).toEqual(r1);
    expect(r3).toEqual(r1);
  });
});

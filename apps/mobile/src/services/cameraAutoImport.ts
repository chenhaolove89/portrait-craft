import { t } from "../i18n";
/**
 * Local on-device camera auto-import watcher (no home PC required).
 *
 * Watches either:
 * 1. A user-granted camera / SD-card / Sony Creators' App directory via Web File System Access API
 *    (`showDirectoryPicker`), automatically descending into standard `DCIM/100MSDCF` subfolders.
 * 2. A native filesystem path via Tauri 2 Rust commands (`scan_camera_watch_dir` + `read_watched_photo_b64`).
 *
 * Uses a two-poll size stability gate (`CameraFolderDiffTracker`) so half-written RAW/JPG files
 * are never imported mid-transfer, and seeds existing card photos on connect so old archives
 * never flood the active shoot project.
 */

import { isRawFilename } from "./rawLocalDecoder";

const SUPPORTED_RASTER_EXTS = [".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif"];

export function isSupportedCameraFile(filename: string): boolean {
  const lower = filename.trim().toLowerCase();
  if (isRawFilename(lower)) return true;
  return SUPPORTED_RASTER_EXTS.some((ext) => lower.endsWith(ext));
}

export interface WatchedFileDescriptor {
  key: string;
  filename: string;
  sizeBytes: number;
  modifiedMs: number;
}

/**
 * Pure deterministic diff tracker that ignores pre-existing SD card photos on attach
 * and emits newly captured files only once their byte size stabilizes across two polls.
 */
export class CameraFolderDiffTracker {
  private readonly knownKeys = new Set<string>();
  private readonly pendingSizes = new Map<string, number>();

  /** Seed files already present when starting a watch; optionally returns the latest N files immediately. */
  public seedExisting(
    files: WatchedFileDescriptor[],
    importLatestCount = 0,
  ): WatchedFileDescriptor[] {
    const sorted = [...files].sort(
      (a, b) => a.modifiedMs - b.modifiedMs || a.filename.localeCompare(b.filename),
    );
    const immediateCount = Math.max(0, Math.min(importLatestCount, sorted.length));
    const cutoff = sorted.length - immediateCount;
    for (let i = 0; i < sorted.length; i++) {
      this.knownKeys.add(sorted[i].key);
    }
    this.pendingSizes.clear();
    return immediateCount > 0 ? sorted.slice(cutoff) : [];
  }

  /** Compare the latest folder snapshot and return newly arrived files whose size is stable. */
  public poll(files: WatchedFileDescriptor[]): WatchedFileDescriptor[] {
    const ready: WatchedFileDescriptor[] = [];
    const seenThisTick = new Set<string>();

    const sorted = [...files].sort(
      (a, b) => a.modifiedMs - b.modifiedMs || a.filename.localeCompare(b.filename),
    );

    for (const item of sorted) {
      seenThisTick.add(item.key);
      if (this.knownKeys.has(item.key) || item.sizeBytes <= 0) {
        continue;
      }
      const prevSize = this.pendingSizes.get(item.key);
      if (prevSize !== undefined && prevSize === item.sizeBytes) {
        this.pendingSizes.delete(item.key);
        this.knownKeys.add(item.key);
        ready.push(item);
      } else {
        this.pendingSizes.set(item.key, item.sizeBytes);
      }
    }

    for (const pendingKey of Array.from(this.pendingSizes.keys())) {
      if (!seenThisTick.has(pendingKey)) {
        this.pendingSizes.delete(pendingKey);
      }
    }

    return ready;
  }
}

// Minimal local declarations for File System Access API so strict TS stays green everywhere.
export interface DirPickerFileHandle {
  kind: "file";
  name: string;
  getFile(): Promise<File>;
}

export interface DirPickerHandle {
  kind: "directory";
  name: string;
  values(): AsyncIterable<DirPickerFileHandle | DirPickerHandle>;
}

interface WindowWithDirPicker extends Window {
  showDirectoryPicker?: (options?: { mode?: "read" | "readwrite" }) => Promise<DirPickerHandle>;
  __TAURI_INTERNALS__?: unknown;
}

export function isDirectoryPickerSupported(): boolean {
  return (
    typeof window !== "undefined" &&
    typeof (window as WindowWithDirPicker).showDirectoryPicker === "function"
  );
}

export function isTauriNativeRuntime(): boolean {
  return typeof window !== "undefined" && Boolean((window as WindowWithDirPicker).__TAURI_INTERNALS__);
}

export async function pickCameraDirectoryHandle(): Promise<DirPickerHandle> {
  const picker = (window as WindowWithDirPicker).showDirectoryPicker;
  if (!picker) {
    throw new Error(t("watch.unsupported"));
  }
  return await picker({ mode: "read" });
}

interface ScannedHandleEntry extends WatchedFileDescriptor {
  handle: DirPickerFileHandle;
}

async function scanDirectoryHandlePhotos(root: DirPickerHandle): Promise<ScannedHandleEntry[]> {
  const results: ScannedHandleEntry[] = [];

  const scanOneDir = async (dir: DirPickerHandle, prefix: string, allowSubDcim: boolean) => {
    for await (const entry of dir.values()) {
      if (entry.kind === "file") {
        if (!isSupportedCameraFile(entry.name)) continue;
        try {
          const file = await entry.getFile();
          if (file.size <= 0) continue;
          results.push({
            key: `${prefix}/${entry.name}`,
            filename: entry.name,
            sizeBytes: file.size,
            modifiedMs: file.lastModified || 0,
            handle: entry,
          });
        } catch {
          // Skip transient locked files while camera is writing.
        }
      } else if (entry.kind === "directory" && allowSubDcim) {
        const upper = entry.name.toUpperCase();
        // Automatically descend into DCIM and camera subfolders like Sony's 100MSDCF.
        if (upper === "DCIM" || prefix.toUpperCase().endsWith("/DCIM")) {
          await scanOneDir(entry, `${prefix}/${entry.name}`, upper === "DCIM");
        }
      }
    }
  };

  const rootIsDcim = root.name.toUpperCase() === "DCIM";
  await scanOneDir(root, root.name, true);
  if (rootIsDcim) {
    for await (const entry of root.values()) {
      if (entry.kind === "directory") {
        await scanOneDir(entry, `${root.name}/${entry.name}`, false);
      }
    }
  }

  return results;
}

function base64ToUint8Array(b64: string): Uint8Array {
  const binary = atob(b64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) {
    bytes[i] = binary.charCodeAt(i);
  }
  return bytes;
}

interface NativeWatchedFile {
  path: string;
  filename: string;
  sizeBytes: number;
  modifiedMs: number;
  isRaw: boolean;
}

export interface AutoImportCallbacks {
  onNewFile: (file: File) => Promise<void> | void;
  onError: (message: string) => void;
}

/** Manages an active polling loop for either a FileSystemDirectoryHandle or a Tauri native path. */
export class LocalCameraAutoImporter {
  private timerId: number | null = null;
  private busy = false;
  private readonly tracker = new CameraFolderDiffTracker();

  public stop(): void {
    if (this.timerId !== null) {
      window.clearInterval(this.timerId);
      this.timerId = null;
    }
    this.busy = false;
  }

  public async startDirectoryHandleWatch(
    dirHandle: DirPickerHandle,
    callbacks: AutoImportCallbacks,
    options?: { importLatestCount?: number; pollMs?: number },
  ): Promise<void> {
    this.stop();
    const initial = await scanDirectoryHandlePhotos(dirHandle);
    const seedImports = this.tracker.seedExisting(initial, options?.importLatestCount ?? 0);
    const initialMap = new Map(initial.map((item) => [item.key, item]));

    for (const item of seedImports) {
      const entry = initialMap.get(item.key);
      if (entry) {
        const file = await entry.handle.getFile();
        await callbacks.onNewFile(file);
      }
    }

    this.timerId = window.setInterval(async () => {
      if (this.busy) return;
      this.busy = true;
      try {
        const scanned = await scanDirectoryHandlePhotos(dirHandle);
        const ready = this.tracker.poll(scanned);
        if (ready.length > 0) {
          const byKey = new Map(scanned.map((s) => [s.key, s]));
          for (const item of ready) {
            const entry = byKey.get(item.key);
            if (!entry) continue;
            const file = await entry.handle.getFile();
            await callbacks.onNewFile(file);
          }
        }
      } catch (err) {
        callbacks.onError(err instanceof Error ? err.message : t("watch.failed"));
      } finally {
        this.busy = false;
      }
    }, options?.pollMs ?? 1200);
  }

  public async startNativePathWatch(
    folderPath: string,
    callbacks: AutoImportCallbacks,
    options?: { importLatestCount?: number; pollMs?: number },
  ): Promise<void> {
    this.stop();
    const { invoke } = await import("@tauri-apps/api/core");

    const scanOnce = async (): Promise<NativeWatchedFile[]> => {
      return await invoke<NativeWatchedFile[]>("scan_camera_watch_dir", {
        dir: folderPath.trim(),
      });
    };

    const readAsFile = async (entry: NativeWatchedFile): Promise<File> => {
      const b64 = await invoke<string>("read_watched_photo_b64", { path: entry.path });
      const bytes = base64ToUint8Array(b64);
      const buffer = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer;
      const mime = entry.isRaw ? "application/octet-stream" : "image/jpeg";
      return new File([buffer], entry.filename, {
        type: mime,
        lastModified: entry.modifiedMs || Date.now(),
      });
    };

    const initial = await scanOnce();
    const toDesc = (list: NativeWatchedFile[]): WatchedFileDescriptor[] =>
      list.map((item) => ({
        key: item.path,
        filename: item.filename,
        sizeBytes: item.sizeBytes,
        modifiedMs: item.modifiedMs,
      }));

    const seedImports = this.tracker.seedExisting(toDesc(initial), options?.importLatestCount ?? 0);
    const initialByPath = new Map(initial.map((item) => [item.path, item]));
    for (const item of seedImports) {
      const target = initialByPath.get(item.key);
      if (target) {
        await callbacks.onNewFile(await readAsFile(target));
      }
    }

    this.timerId = window.setInterval(async () => {
      if (this.busy) return;
      this.busy = true;
      try {
        const scanned = await scanOnce();
        const ready = this.tracker.poll(toDesc(scanned));
        if (ready.length > 0) {
          const byPath = new Map(scanned.map((s) => [s.path, s]));
          for (const item of ready) {
            const target = byPath.get(item.key);
            if (!target) continue;
            await callbacks.onNewFile(await readAsFile(target));
          }
        }
      } catch (err) {
        callbacks.onError(err instanceof Error ? err.message : t("watch.importFailed"));
      } finally {
        this.busy = false;
      }
    }, options?.pollMs ?? 1200);
  }
}

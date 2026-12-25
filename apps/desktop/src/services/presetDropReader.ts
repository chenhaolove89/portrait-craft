/**
 * Recursively collects files from drag-and-drop DataTransfer payloads,
 * supporting both individual files and nested preset folders via `webkitGetAsEntry()`.
 */

export const MAX_DROPPED_PRESET_FILES = 128;
const MAX_FOLDER_DEPTH = 8;

interface EntryLike {
  isFile: boolean;
  isDirectory: boolean;
  name: string;
  fullPath?: string;
  file?: (success: (file: File) => void, error?: (err: unknown) => void) => void;
  createReader?: () => {
    readEntries: (success: (entries: EntryLike[]) => void, error?: (err: unknown) => void) => void;
  };
}

function readEntryAsFile(entry: EntryLike): Promise<File | null> {
  return new Promise((resolve) => {
    if (!entry.file) {
      resolve(null);
      return;
    }
    entry.file(
      (file) => {
        const rel = (entry.fullPath || "").replace(/^\/+/, "");
        if (rel && !(file as File & { webkitRelativePath?: string }).webkitRelativePath) {
          try {
            Object.defineProperty(file, "webkitRelativePath", {
              value: rel,
              configurable: true,
            });
          } catch {
            // ignore non-configurable host File implementation
          }
        }
        resolve(file);
      },
      () => resolve(null),
    );
  });
}

function readAllDirectoryEntries(entry: EntryLike): Promise<EntryLike[]> {
  return new Promise((resolve) => {
    const reader = entry.createReader?.();
    if (!reader) {
      resolve([]);
      return;
    }
    const collected: EntryLike[] = [];
    const readBatch = () => {
      reader.readEntries(
        (batch) => {
          if (!batch.length) {
            resolve(collected);
            return;
          }
          collected.push(...batch);
          readBatch();
        },
        () => resolve(collected),
      );
    };
    readBatch();
  });
}

const MAX_TRUNCATION_SCAN = 10_000;

export interface DroppedPresetFilesResult {
  files: File[];
  truncatedCount: number;
}

export function isIgnoredPresetMetadataFile(
  file: Pick<File, "name"> & { webkitRelativePath?: string },
): boolean {
  const raw = (file.webkitRelativePath || file.name || "").replace(/\\/g, "/");
  return raw
    .split("/")
    .some((segment) => segment === "__MACOSX" || segment === ".DS_Store" || segment.startsWith("._"));
}

async function walkEntry(
  entry: EntryLike,
  out: File[],
  depth: number,
  maxFiles: number,
  state: { truncatedCount: number },
): Promise<void> {
  if (depth > MAX_FOLDER_DEPTH) return;
  if (entry.name === "__MACOSX" || entry.name.startsWith("._") || entry.name === ".DS_Store") {
    return;
  }
  if (entry.isFile) {
    if (out.length >= maxFiles) {
      if (state.truncatedCount < MAX_TRUNCATION_SCAN) {
        state.truncatedCount += 1;
      }
      return;
    }
    const file = await readEntryAsFile(entry);
    if (file && !isIgnoredPresetMetadataFile(file)) {
      if (out.length < maxFiles) {
        out.push(file);
      } else if (state.truncatedCount < MAX_TRUNCATION_SCAN) {
        state.truncatedCount += 1;
      }
    }
    return;
  }
  if (entry.isDirectory) {
    if (out.length >= maxFiles && state.truncatedCount >= MAX_TRUNCATION_SCAN) {
      return;
    }
    const children = await readAllDirectoryEntries(entry);
    for (const child of children) {
      if (out.length >= maxFiles && state.truncatedCount >= MAX_TRUNCATION_SCAN) break;
      await walkEntry(child, out, depth + 1, maxFiles, state);
    }
  }
}

export async function extractDroppedFilesWithMeta(
  dataTransfer: DataTransfer,
  maxFiles = MAX_DROPPED_PRESET_FILES,
): Promise<DroppedPresetFilesResult> {
  const fallbackFiles = Array.from(dataTransfer.files || []);
  const items = dataTransfer.items ? Array.from(dataTransfer.items) : [];
  const entries: EntryLike[] = [];
  for (const item of items) {
    const getEntry = (item as DataTransferItem & { webkitGetAsEntry?: () => EntryLike | null }).webkitGetAsEntry;
    if (typeof getEntry === "function") {
      const entry = getEntry.call(item);
      if (entry) entries.push(entry);
    }
  }

  if (entries.length > 0) {
    const collected: File[] = [];
    const state = { truncatedCount: 0 };
    for (const entry of entries) {
      if (collected.length >= maxFiles && state.truncatedCount >= MAX_TRUNCATION_SCAN) break;
      await walkEntry(entry, collected, 0, maxFiles, state);
    }
    const hasDirectoryOrIgnoredMetadata = entries.some(
      (entry) =>
        entry.isDirectory ||
        entry.name === "__MACOSX" ||
        entry.name.startsWith("._") ||
        entry.name === ".DS_Store",
    );
    if (collected.length > 0 || state.truncatedCount > 0 || hasDirectoryOrIgnoredMetadata) {
      return { files: collected, truncatedCount: state.truncatedCount };
    }
  }

  const filteredFallback = fallbackFiles.filter((file) => !isIgnoredPresetMetadataFile(file));
  return {
    files: filteredFallback.slice(0, maxFiles),
    truncatedCount: Math.max(0, filteredFallback.length - maxFiles),
  };
}

export async function extractDroppedFiles(
  dataTransfer: DataTransfer,
  maxFiles = MAX_DROPPED_PRESET_FILES,
): Promise<File[]> {
  const { files } = await extractDroppedFilesWithMeta(dataTransfer, maxFiles);
  return files;
}

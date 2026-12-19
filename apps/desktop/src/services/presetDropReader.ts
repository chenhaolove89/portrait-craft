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

async function walkEntry(
  entry: EntryLike,
  out: File[],
  depth: number,
  maxFiles: number,
): Promise<void> {
  if (out.length >= maxFiles || depth > MAX_FOLDER_DEPTH) return;
  if (entry.name === "__MACOSX" || entry.name.startsWith("._") || entry.name === ".DS_Store") {
    return;
  }
  if (entry.isFile) {
    const file = await readEntryAsFile(entry);
    if (file && out.length < maxFiles) {
      out.push(file);
    }
    return;
  }
  if (entry.isDirectory) {
    const children = await readAllDirectoryEntries(entry);
    for (const child of children) {
      if (out.length >= maxFiles) break;
      await walkEntry(child, out, depth + 1, maxFiles);
    }
  }
}

export async function extractDroppedFiles(
  dataTransfer: DataTransfer,
  maxFiles = MAX_DROPPED_PRESET_FILES,
): Promise<File[]> {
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
    for (const entry of entries) {
      if (collected.length >= maxFiles) break;
      await walkEntry(entry, collected, 0, maxFiles);
    }
    const hasDirectoryOrIgnoredMetadata = entries.some(
      (entry) =>
        entry.isDirectory ||
        entry.name === "__MACOSX" ||
        entry.name.startsWith("._") ||
        entry.name === ".DS_Store",
    );
    if (collected.length > 0 || hasDirectoryOrIgnoredMetadata) {
      return collected;
    }
  }

  return fallbackFiles.slice(0, maxFiles);
}

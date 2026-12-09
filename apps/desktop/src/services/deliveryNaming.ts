import type { ExportFormat, FilenameTemplate } from "../types/api";

const INVALID_CHARS = /[\\/:*?"<>|\x00-\x1f]/g;
const SEQ_TOKEN = /\{seq(?::0?([1-8]))?\}/g;
const WINDOWS_RESERVED = new Set([
  "CON", "PRN", "AUX", "NUL",
  "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8", "COM9",
  "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
]);

export interface FilenamePreviewInput {
  path: string;
  presetName: string;
  rating: number;
}

export interface FilenamePreviewItem {
  sourceName: string;
  outputName: string;
}

export function todayYyyymmdd(now: Date = new Date()): string {
  const y = now.getFullYear();
  const m = String(now.getMonth() + 1).padStart(2, "0");
  const d = String(now.getDate()).padStart(2, "0");
  return `${y}${m}${d}`;
}

export function extractFileStem(pathOrName: string): string {
  const base = pathOrName.split(/[\\/]/).pop() ?? pathOrName;
  const dot = base.lastIndexOf(".");
  return dot > 0 ? base.slice(0, dot) : base;
}

export function sanitizeFilenameStem(raw: string, fallback = "portrait", maxLength = 140): string {
  let cleaned = raw.replace(/[\r\n]/g, "").trim();
  while (cleaned.includes("..")) {
    cleaned = cleaned.replace(/\.\./g, "_");
  }
  cleaned = cleaned.replace(INVALID_CHARS, "_").replace(/\s+/g, " ").replace(/^[ ._-]+|[ ._-]+$/g, "");
  if (!cleaned) {
    cleaned = fallback.replace(/\.\./g, "_").replace(INVALID_CHARS, "_").replace(/^[ ._-]+|[ ._-]+$/g, "") || "portrait";
  }
  if (WINDOWS_RESERVED.has(cleaned.toUpperCase())) {
    cleaned = `_${cleaned}`;
  }
  if (cleaned.length > maxLength) {
    cleaned = cleaned.slice(0, maxLength).replace(/[ ._-]+$/g, "") || "portrait";
  }
  return cleaned;
}

export function renderExportStem(
  template: FilenameTemplate | undefined,
  params: {
    origStem: string;
    seq: number;
    presetName: string;
    rating: number;
    dateStr?: string;
  },
): string {
  const safeOrig = sanitizeFilenameStem(params.origStem, "portrait");
  if (!template?.enabled) return safeOrig;
  const safePreset = sanitizeFilenameStem(params.presetName, "preset");
  const resolvedDate = template.date_str || params.dateStr || todayYyyymmdd();
  const safeRating = `${Math.max(0, Math.min(5, Math.round(params.rating)))}star`;
  const pattern = template.pattern.trim() || "{orig}";

  let rendered = pattern
    .replaceAll("{orig}", safeOrig)
    .replaceAll("{date}", resolvedDate)
    .replaceAll("{preset}", safePreset)
    .replaceAll("{rating}", safeRating);

  rendered = rendered.replace(SEQ_TOKEN, (_match, widthGroup?: string) => {
    const num = Math.max(0, Math.floor(params.seq));
    if (widthGroup) {
      return String(num).padStart(Number(widthGroup), "0");
    }
    return String(num);
  });

  return sanitizeFilenameStem(rendered, safeOrig);
}

export function previewDeliveryFilenames(
  items: readonly FilenamePreviewInput[],
  template: FilenameTemplate | undefined,
  exportFormat: ExportFormat,
  options?: { limit?: number; dateStr?: string },
): FilenamePreviewItem[] {
  const limit = options?.limit ?? 3;
  const ext = exportFormat.toLowerCase();
  const used = new Set<string>();
  const seqStart = Math.max(0, Math.floor(template?.seq_start ?? 1));

  return items.slice(0, limit).map((item, idx) => {
    const sourceName = item.path.split(/[\\/]/).pop() ?? item.path;
    const rawStem = renderExportStem(template, {
      origStem: extractFileStem(item.path),
      seq: seqStart + idx,
      presetName: item.presetName,
      rating: item.rating,
      dateStr: options?.dateStr,
    });
    let stem = rawStem;
    if (template?.enabled) {
      let key = stem.toLowerCase();
      let suffix = 2;
      while (used.has(key)) {
        const tag = `_${suffix}`;
        stem = `${rawStem.slice(0, Math.max(1, 140 - tag.length))}${tag}`;
        key = stem.toLowerCase();
        suffix += 1;
      }
      used.add(key);
    }
    return { sourceName, outputName: `${stem}.${ext}` };
  });
}

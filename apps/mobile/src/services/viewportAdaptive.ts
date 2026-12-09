/**
 * Screen-resolution-adaptive preview sizing, 1:1 ROI zoom crop math,
 * and bandwidth-saving lightweight RAW preview upload builder.
 */

import type { MobilePhotoSource, PreviewCropRect } from "../types/mobile";

const MIN_PREVIEW_EDGE = 768;
const MAX_PREVIEW_EDGE = 1600;
export const ROI_ZOOM_THRESHOLD = 1.85;

function clamp(v: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, v));
}

export function computeAdaptivePreviewMaxEdge(
  cssWidth?: number,
  cssHeight?: number,
  dpr?: number,
): number {
  const w =
    cssWidth ??
    (typeof window !== "undefined" ? window.innerWidth : 0);
  const h =
    cssHeight ??
    (typeof window !== "undefined" ? window.innerHeight : 0);
  const ratio =
    dpr ??
    (typeof window !== "undefined" ? window.devicePixelRatio || 1 : 2);

  if (!Number.isFinite(w) || !Number.isFinite(h) || w <= 0 || h <= 0) {
    return 1280;
  }

  const effectiveStageLongCss = Math.max(w, h * 0.68);
  const physicalTarget = effectiveStageLongCss * clamp(ratio, 1, 2.5);
  const snapped = Math.round(physicalTarget / 64) * 64;
  return clamp(snapped, MIN_PREVIEW_EDGE, MAX_PREVIEW_EDGE);
}

export function computeNormalizedRoiCropRect(params: {
  zoom: number;
  panX: number;
  panY: number;
  stageWidth: number;
  stageHeight: number;
  mediaWidth: number;
  mediaHeight: number;
}): PreviewCropRect | null {
  const { zoom, panX, panY, stageWidth, stageHeight, mediaWidth, mediaHeight } = params;
  if (
    !Number.isFinite(zoom) ||
    zoom < ROI_ZOOM_THRESHOLD ||
    stageWidth <= 0 ||
    stageHeight <= 0 ||
    mediaWidth <= 0 ||
    mediaHeight <= 0
  ) {
    return null;
  }

  const scaleToFit = Math.min(stageWidth / mediaWidth, stageHeight / mediaHeight);
  const baseW = mediaWidth * scaleToFit;
  const baseH = mediaHeight * scaleToFit;
  if (baseW <= 0 || baseH <= 0) return null;

  const halfStageW = stageWidth * 0.5;
  const halfStageH = stageHeight * 0.5;

  const uMinRaw = 0.5 + (-halfStageW - panX) / (baseW * zoom);
  const uMaxRaw = 0.5 + (halfStageW - panX) / (baseW * zoom);
  const vMinRaw = 0.5 + (-halfStageH - panY) / (baseH * zoom);
  const vMaxRaw = 0.5 + (halfStageH - panY) / (baseH * zoom);

  const padX = Math.max(0.02, (uMaxRaw - uMinRaw) * 0.06);
  const padY = Math.max(0.02, (vMaxRaw - vMinRaw) * 0.06);

  const x0 = clamp(uMinRaw - padX, 0, 0.92);
  const y0 = clamp(vMinRaw - padY, 0, 0.92);
  const x1 = clamp(uMaxRaw + padX, x0 + 0.08, 1);
  const y1 = clamp(vMaxRaw + padY, y0 + 0.08, 1);

  return {
    x: Number(x0.toFixed(4)),
    y: Number(y0.toFixed(4)),
    width: Number(clamp(x1 - x0, 0.08, 1 - x0).toFixed(4)),
    height: Number(clamp(y1 - y0, 0.08, 1 - y0).toFixed(4)),
  };
}

export async function buildSmartPreviewUploadFile(
  photo: MobilePhotoSource,
): Promise<File | null> {
  if (!photo.localFile) return null;
  if (!photo.isRaw || !photo.localPreviewUrl) {
    return photo.localFile;
  }

  try {
    const response = await fetch(photo.localPreviewUrl);
    const blob = await response.blob();
    if (blob.size > 0 && blob.size < photo.localFile.size * 0.65) {
      const stem = photo.name.replace(/\.[^.]+$/, "") || "mobile_raw";
      return new File([blob], `${stem}_smart_preview.jpg`, {
        type: blob.type.startsWith("image/") ? blob.type : "image/jpeg",
        lastModified: photo.localFile.lastModified,
      });
    }
  } catch {
    // Fall back to original localFile if preview blob cannot be read.
  }
  return photo.localFile;
}

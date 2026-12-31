import type { EditPreview, PortraitMask, PreviewCropRect } from "../types/api";

export type ZoomMode = "fit" | "100" | "200" | "custom";

/** Tie both the debounce and the issued request to the visible crop's lifetime. */
export function scheduleRoiRequest(start: () => void | (() => void)): () => void {
  let cancel: void | (() => void);
  const timer = setTimeout(() => {
    cancel = start();
  }, 110);
  return () => {
    clearTimeout(timer);
    cancel?.();
  };
}

export interface ViewportSize {
  width: number;
  height: number;
}

export interface ViewportTransform {
  zoomMode: ZoomMode;
  /** Native image pixels per CSS pixel inverse: CSS size = framed_size * scale. */
  scale: number;
  panX: number;
  panY: number;
}

export function computeFitScale(
  framedSize: readonly [number, number],
  stageSize: ViewportSize,
  paddingPx = 32,
): number {
  const [fw, fh] = framedSize;
  if (fw <= 0 || fh <= 0 || stageSize.width <= paddingPx || stageSize.height <= paddingPx) {
    return 1;
  }
  const availW = Math.max(32, stageSize.width - paddingPx);
  const availH = Math.max(32, stageSize.height - paddingPx);
  return Math.min(availW / fw, availH / fh, 1);
}

export function computeMinCustomScale(
  framedSize: readonly [number, number],
  stageSize: ViewportSize,
): number {
  return Math.max(0.01, Math.min(0.08, computeFitScale(framedSize, stageSize) * 0.5));
}

export function resolveEffectiveScale(
  zoomMode: ZoomMode,
  customScale: number,
  framedSize: readonly [number, number],
  stageSize: ViewportSize,
): number {
  if (zoomMode === "100") return 1;
  if (zoomMode === "200") return 2;
  if (zoomMode === "custom") {
    const minScale = computeMinCustomScale(framedSize, stageSize);
    return Math.max(minScale, Math.min(4, customScale));
  }
  return computeFitScale(framedSize, stageSize);
}

/** Clamp pan offsets so at least a comfortable margin of the image remains visible inside the stage. */
export function clampPan(
  panX: number,
  panY: number,
  framedSize: readonly [number, number],
  scale: number,
  stageSize: ViewportSize,
): { panX: number; panY: number } {
  const [fw, fh] = framedSize;
  const dispW = fw * scale;
  const dispH = fh * scale;
  const maxX = Math.max(0, (dispW - stageSize.width) * 0.5 + 80);
  const maxY = Math.max(0, (dispH - stageSize.height) * 0.5 + 80);
  return {
    panX: Math.max(-maxX, Math.min(maxX, panX)),
    panY: Math.max(-maxY, Math.min(maxY, panY)),
  };
}

/**
 * Compute the visible rectangle inside framed image coordinates (normalized 0..1)
 * for requesting a native-resolution ROI from the backend.
 */
export function computeVisibleCropRect(
  framedSize: readonly [number, number],
  stageSize: ViewportSize,
  scale: number,
  panX: number,
  panY: number,
): PreviewCropRect {
  const [fw, fh] = framedSize;
  if (fw <= 0 || fh <= 0 || stageSize.width <= 0 || stageSize.height <= 0 || scale <= 0) {
    return { x: 0, y: 0, width: 1, height: 1 };
  }
  const dispW = fw * scale;
  const dispH = fh * scale;
  // Center of image in stage coordinates is (stageW/2 + panX, stageH/2 + panY)
  const imgLeft = stageSize.width * 0.5 + panX - dispW * 0.5;
  const imgTop = stageSize.height * 0.5 + panY - dispH * 0.5;

  const visLeftPx = Math.max(0, (0 - imgLeft) / scale);
  const visTopPx = Math.max(0, (0 - imgTop) / scale);
  const visRightPx = Math.min(fw, (stageSize.width - imgLeft) / scale);
  const visBottomPx = Math.min(fh, (stageSize.height - imgTop) / scale);

  const x = Math.max(0, Math.min(0.99, visLeftPx / fw));
  const y = Math.max(0, Math.min(0.99, visTopPx / fh));
  const width = Math.max(0.01, Math.min(1 - x, (visRightPx - visLeftPx) / fw));
  const height = Math.max(0.01, Math.min(1 - y, (visBottomPx - visTopPx) / fh));
  return { x, y, width, height };
}

/** Check whether the current viewport rectangle is fully contained inside the already-rendered ROI buffer. */
export function isCropContainedInRoi(
  crop: PreviewCropRect,
  framedSize: readonly [number, number],
  roiBox: readonly [number, number, number, number] | null | undefined,
): boolean {
  if (!roiBox) return false;
  const [fw, fh] = framedSize;
  const [rx, ry, rw, rh] = roiBox;
  if (fw <= 0 || fh <= 0 || rw <= 0 || rh <= 0) return false;
  const reqX0 = crop.x * fw;
  const reqY0 = crop.y * fh;
  const reqX1 = (crop.x + crop.width) * fw;
  const reqY1 = (crop.y + crop.height) * fh;
  const margin = 4;
  return (
    reqX0 >= rx - margin &&
    reqY0 >= ry - margin &&
    reqX1 <= rx + rw + margin &&
    reqY1 <= ry + rh + margin
  );
}

/**
 * Retains full-frame mask metadata when accepting a native-resolution ROI preview response,
 * because the backend ROI endpoint omits fit-scale portrait/clothing mask previews.
 */
export function mergeRoiPreviewMetadata(
  basePreview: EditPreview | null,
  roiPreview: EditPreview,
): EditPreview {
  const detail = roiPreview.full_resolution_roi && roiPreview.roi_box &&
    roiPreview.local_mask && roiPreview.local_mask_layer_id
    ? { src: roiPreview.local_mask, layerId: roiPreview.local_mask_layer_id }
    : null;
  if (!basePreview) {
    return detail ? { ...roiPreview, local_mask: null, local_mask_layer_id: null, roi_local_mask: detail } : roiPreview;
  }
  return {
    ...roiPreview,
    clothing_mask: roiPreview.clothing_mask ?? basePreview.clothing_mask,
    portrait_mask: roiPreview.portrait_mask ?? basePreview.portrait_mask,
    portrait_mask_target: roiPreview.portrait_mask_target ?? basePreview.portrait_mask_target,
    // A panned tile can reuse the fit layer, never the previous tile's mask.
    local_mask: basePreview.local_mask,
    local_mask_layer_id: basePreview.local_mask_layer_id,
    roi_local_mask: detail,
    semantic_mask: roiPreview.semantic_mask ?? basePreview.semantic_mask,
    semantic_mask_key: roiPreview.semantic_mask_key ?? basePreview.semantic_mask_key,
    active_lut_3d_b64: roiPreview.active_lut_3d_b64 ?? basePreview.active_lut_3d_b64,
    active_lut_asset_id: roiPreview.active_lut_asset_id ?? basePreview.active_lut_asset_id,
    active_color_match_lut_b64: roiPreview.active_color_match_lut_b64 ?? basePreview.active_color_match_lut_b64,
    active_color_match_key: roiPreview.active_color_match_key ?? basePreview.active_color_match_key,
  };
}

/** Evaluates mask readiness from the retained fit preview before falling back to the active preview. */
export function isPreviewMaskPending(
  maskTarget: PortraitMask | null | undefined,
  editPreview: Pick<EditPreview, "portrait_mask_target"> | null,
  fitPreview: Pick<EditPreview, "portrait_mask_target"> | null,
): boolean {
  if (!maskTarget) return false;
  const source = fitPreview ?? editPreview;
  return source?.portrait_mask_target !== maskTarget;
}

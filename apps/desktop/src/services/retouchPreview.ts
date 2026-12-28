import type { WorkbenchRecipe } from "../types/api";

// The packed skin channel covers the whole face. It cannot identify acne,
// individual facial features, neck wrinkles, or skin below the chin.
export const GPU_RETOUCH_SMOOTH_WEIGHTS: Readonly<Record<string, number>> = {
  skin_smoothing: 1.0,
  neutral_gray: 1.0,
  preserve_texture: -0.45,
};

export const GPU_RETOUCH_WHITEN_WEIGHTS: Readonly<Record<string, number>> = {
  skin_whitening: 1.0,
};

const GPU_RETOUCH_TONE_KEYS = new Set([
  "warmth_shift",
  "highlight_recovery",
  "shadow_lift",
]);

export function isGpuLiveRetouchKey(key: string): boolean {
  return (
    key in GPU_RETOUCH_SMOOTH_WEIGHTS ||
    key in GPU_RETOUCH_WHITEN_WEIGHTS ||
    GPU_RETOUCH_TONE_KEYS.has(key)
  );
}

export function needsBackendRetouchPreview(current: WorkbenchRecipe, rendered: WorkbenchRecipe | null): boolean {
  if (!rendered) return false;
  if (current.face_edits !== rendered.face_edits &&
    JSON.stringify(current.face_edits) !== JSON.stringify(rendered.face_edits)) return true;
  const next = current.strength_overrides;
  const prev = rendered.strength_overrides;
  if (next === prev) return false;
  const keys = new Set([...Object.keys(next), ...Object.keys(prev)] as (keyof typeof next)[]);
  for (const key of keys) {
    if (next[key] !== prev[key] && !isGpuLiveRetouchKey(key)) return true;
  }
  return false;
}

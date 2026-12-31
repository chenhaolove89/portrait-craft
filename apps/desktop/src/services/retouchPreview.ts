import type { FaceDiagnostic, FaceRetouchOverrides, WorkbenchRecipe } from "../types/api";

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
  "skin_tone_unify",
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

// PreviewFaceRegion.face_index is bounded to [0, 31] in the API.
export const MAX_PREVIEW_FACES = 32;

const FACE_KEYS = new Set([
  ...Object.keys(GPU_RETOUCH_SMOOTH_WEIGHTS),
  ...Object.keys(GPU_RETOUCH_WHITEN_WEIGHTS),
  "skin_tone_unify",
]);

type Recipe = Pick<WorkbenchRecipe, "strength_overrides" | "face_edits">;
type RGB = [number, number, number];

function whiteningOffset(face: FaceDiagnostic, amount: number, unify: number): RGB {
  const curve = face.whitening_curve;
  const level = Math.max(0, Math.min(face.child_safe ? 0.25 : 1, amount));
  if (curve?.length === 4 && curve.every(row => row.length === 3 && row.every(Number.isFinite))) {
    const x = level * 4;
    const i = Math.min(3, Math.floor(x));
    const lo = i ? curve[i - 1] : [0, 0, 0];
    // The precision engine only adds cooperative light with whitening on.
    // Its base curve already includes the whitening part of max(w, 0.78*u).
    const lift = face.whitening_group_lift;
    const extra = level > 0 && !face.child_safe && lift?.length === 3 && lift.every(Number.isFinite)
      ? Math.max(0, 0.78 * unify - level) : 0;
    return curve[i].map((v, c) =>
      (lo[c] + (v - lo[c]) * (x - i) + (extra && lift ? extra * lift[c] : 0)) / 255,
    ) as RGB;
  }
  // Legacy engines expose the ITA gain but no measured RGB curve.
  const gain = level * face.effective_whitening_gain / 255;
  return [8 * gain, 7 * gain, 9 * gain];
}

export const GRAY_TILE_EDGE = 64;
const GRAY_AREA = GRAY_TILE_EDGE * GRAY_TILE_EDGE;
interface GrayTiles {
  samples: Uint8Array;
  present: boolean[];
}

const decodedTiles = new WeakMap<FaceDiagnostic[], GrayTiles>();

function grayTiles(faces: FaceDiagnostic[]): GrayTiles {
  const cached = decodedTiles.get(faces);
  if (cached) return cached;
  const samples = new Uint8Array(GRAY_AREA * faces.length).fill(128);
  const present = faces.map((face, i) => {
    const encoded = face.neutral_gray_map;
    if (encoded?.length !== Math.ceil(GRAY_AREA / 3) * 4) return false;
    try {
      const raw = atob(encoded);
      if (raw.length !== GRAY_AREA) return false;
      for (let j = 0; j < raw.length; j++) samples[i * GRAY_AREA + j] = raw.charCodeAt(j);
      return true;
    } catch {
      return false;
    }
  });
  const value = { samples, present };
  decodedTiles.set(faces, value);
  return value;
}

export interface LiveRetouchFaces {
  bounds: Float32Array;
  offsets: Float32Array;
  /** One vec4 per face: smoothing, soft-light, median lightness, vivid flag. */
  params: Float32Array;
  restoresTexture: boolean;
  graySamples: Uint8Array | null;
}

/** A global slider leaves a pinned face unchanged. Local edits require
 * both an aligned skin texture and a visible region for every changed face. */
export function resolveRetouchFaces(
  current: Recipe,
  rendered: Recipe,
  faces: FaceDiagnostic[] | undefined,
  hasMask: boolean,
): LiveRetouchFaces | null | false {
  const next = new Map((current.face_edits ?? []).map(e => [e.face_index, e.overrides]));
  const old = new Map((rendered.face_edits ?? []).map(e => [e.face_index, e.overrides]));
  for (const id of new Set([...next.keys(), ...old.keys()])) {
    const a = next.get(id) ?? {};
    const b = old.get(id) ?? {};
    for (const k of new Set([...Object.keys(a), ...Object.keys(b)]) as Set<keyof FaceRetouchOverrides>) {
      if (a[k] === b[k]) {
        // A merged skin mask alone cannot exclude a pinned face.
        if (a[k] != null && FACE_KEYS.has(k) && (!hasMask || !faces?.length)) return false;
        continue;
      }
      if (!FACE_KEYS.has(k) || !hasMask || !faces?.some(f => f.face_index === id)) return false;
    }
  }
  if (!faces?.length || !hasMask) return null;
  if (faces.length > MAX_PREVIEW_FACES) return false;

  const bounds = new Float32Array(faces.length * 4);
  const offsets = new Float32Array(faces.length * 4);
  const params = new Float32Array(faces.length * 4);
  let restoresTexture = false;
  let usesGray = false;
  const tiles = grayTiles(faces);
  for (const [i, face] of faces.entries()) {
    const { x, y, width, height } = face.box;
    bounds.set([x + width / 2, y + height / 2, 1 / Math.max(width, 1e-5), 1 / Math.max(height, 1e-5)], 4 * i);
    const a = next.get(face.face_index);
    const b = old.get(face.face_index);
    const now = current.strength_overrides;
    const base = rendered.strength_overrides;
    const limit = face.child_safe ? 0.35 : 1;
    const nextUnify = Math.min(limit, a?.skin_tone_unify ?? now.skin_tone_unify ?? 0);
    const oldUnify = Math.min(limit, b?.skin_tone_unify ?? base.skin_tone_unify ?? 0);
    const to = whiteningOffset(face, a?.skin_whitening ?? now.skin_whitening ?? 0, nextUnify);
    const from = whiteningOffset(face, b?.skin_whitening ?? base.skin_whitening ?? 0, oldUnify);
    const unify = nextUnify - oldUnify;
    offsets.set([to[0] - from[0], to[1] - from[1], to[2] - from[2], unify], 4 * i);
    let smooth = 0;
    let gray = 0;
    for (const [name, weight] of Object.entries(GPU_RETOUCH_SMOOTH_WEIGHTS)) {
      const key = name as "skin_smoothing" | "preserve_texture" | "neutral_gray";
      const amount = (a?.[key] ?? now[key] ?? 0) - (b?.[key] ?? base[key] ?? 0);
      if (key === "neutral_gray" && tiles.present[i]) gray = amount;
      else smooth += amount * weight;
    }
    restoresTexture ||= smooth < -1e-4;
    usesGray ||= Math.abs(gray) > 1e-4;
    params.set([smooth, gray, face.l_med, face.vivid_face_light ? 1 : 0], 4 * i);
  }
  return { bounds, offsets, params, restoresTexture, graySamples: usesGray ? tiles.samples : null };
}

export type CullFlag = "none" | "keep" | "reject";
export type CullRating = 0 | 1 | 2 | 3 | 4 | 5;
export type CullFilter = "all" | "unrated" | "keep" | "reject" | "fourPlus" | "five";

export interface ImageCulling {
  rating: CullRating;
  flag: CullFlag;
  comment?: string;
  updated_at: string;
}

export type CullingState = Record<string, ImageCulling>;
export type CullingPatch = Partial<Pick<ImageCulling, "rating" | "flag" | "comment">>;

const STORAGE_KEY = "portrait-craft.culling.v1";
const EMPTY_ENTRY: ImageCulling = { rating: 0, flag: "none", updated_at: "" };

function isRecord(value: unknown): value is Record<string, unknown> {
  return !!value && typeof value === "object" && !Array.isArray(value);
}

export function getCulling(state: CullingState, path: string): ImageCulling {
  return state[path] ?? EMPTY_ENTRY;
}

export function updateCulling(
  state: CullingState,
  path: string,
  patch: CullingPatch,
  now = new Date().toISOString(),
): CullingState {
  if (!path) return state;
  const current = getCulling(state, path);
  const rating = patch.rating ?? current.rating;
  const flag = patch.flag ?? current.flag;
  const comment = (patch.comment ?? current.comment ?? "").trim().slice(0, 2000);
  const next = { ...state };
  if (rating === 0 && flag === "none" && !comment) {
    delete next[path];
  } else {
    next[path] = { rating, flag, ...(comment ? { comment } : {}), updated_at: now };
  }
  return next;
}

export function matchesCullFilter(
  path: string,
  state: CullingState,
  filter: CullFilter,
): boolean {
  const entry = getCulling(state, path);
  switch (filter) {
    case "unrated": return entry.rating === 0;
    case "keep": return entry.flag === "keep";
    case "reject": return entry.flag === "reject";
    case "fourPlus": return entry.rating >= 4;
    case "five": return entry.rating === 5;
    default: return true;
  }
}

export function filterLibrary<T extends { path: string }>(
  images: readonly T[],
  state: CullingState,
  filter: CullFilter,
): T[] {
  return images.filter((image) => matchesCullFilter(image.path, state, filter));
}

export function loadCulling(): CullingState {
  try {
    const stored: unknown = JSON.parse(localStorage.getItem(STORAGE_KEY) || "null");
    if (!isRecord(stored) || stored.version !== 1 || !isRecord(stored.images)) return {};
    return Object.fromEntries(Object.entries(stored.images).flatMap(([path, value]) => {
      if (!path || !isRecord(value)) return [];
      const { rating, flag, comment, updated_at: updatedAt } = value;
      if (!Number.isInteger(rating) || (rating as number) < 0 || (rating as number) > 5) return [];
      if (flag !== "none" && flag !== "keep" && flag !== "reject") return [];
      const trimmedComment = typeof comment === "string" ? comment.trim().slice(0, 2000) : "";
      if (rating === 0 && flag === "none" && !trimmedComment) return [];
      return [[path, {
        rating: rating as CullRating,
        flag,
        ...(trimmedComment ? { comment: trimmedComment } : {}),
        updated_at: typeof updatedAt === "string" ? updatedAt : "",
      }]];
    }));
  } catch {
    return {};
  }
}

export function storeCulling(state: CullingState): void {
  localStorage.setItem(STORAGE_KEY, JSON.stringify({ version: 1, images: state }));
}

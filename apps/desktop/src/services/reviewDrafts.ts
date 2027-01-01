import { tr } from "../i18n";
import type { ReviewFlag, ReviewPublicGallery, ReviewSelection } from "../types/review";

export interface ReviewDraft {
  clientName: string;
  baseVersion: number;
  selections: Record<string, ReviewSelection>;
}

function key(token: string, clientId: string): string {
  return `portrait-craft.public-review.${token}.${clientId}`;
}

function generateClientId(): string {
  if (typeof crypto !== "undefined") {
    if (typeof crypto.randomUUID === "function") {
      return crypto.randomUUID().replaceAll("-", "");
    }
    if (typeof crypto.getRandomValues === "function") {
      const bytes = new Uint8Array(16);
      crypto.getRandomValues(bytes);
      return Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
    }
  }
  return `${Date.now().toString(36)}${Math.random().toString(36).slice(2)}${Math.random().toString(36).slice(2)}`.slice(0, 32);
}

export function reviewClientId(token: string, storage = localStorage): string {
  const storageKey = `portrait-craft.review-client.${token}`;
  const id = generateClientId();
  try {
    const existing = storage.getItem(storageKey);
    if (existing && /^[A-Za-z0-9_-]{16,64}$/.test(existing)) return existing;
    storage.setItem(storageKey, id);
  } catch {
    // Keep a stable per-page identity even when browser storage is unavailable.
  }
  return id;
}

export function initialReviewDraft(gallery: ReviewPublicGallery): ReviewDraft {
  return {
    clientName: gallery.submission?.client_name || "",
    baseVersion: gallery.submission?.version || 0,
    selections: Object.fromEntries(gallery.images.map((image) => {
      const submitted = gallery.submission?.selections.find((item) => item.image_id === image.image_id);
      return [image.image_id, submitted || {
        image_id: image.image_id,
        rating: image.photographer_rating,
        flag: image.photographer_flag,
        comment: "",
      }];
    })),
  };
}

export function loadReviewDraft(
  token: string,
  clientId: string,
  gallery: ReviewPublicGallery,
  storage = localStorage,
): ReviewDraft {
  const fallback = initialReviewDraft(gallery);
  try {
    const stored = JSON.parse(storage.getItem(key(token, clientId)) || "null") as Partial<ReviewDraft> | null;
    if (!stored || typeof stored !== "object") return fallback;
    const expected = new Set(gallery.images.map((image) => image.image_id));
    const rawSelections = stored.selections;
    const entries =
      rawSelections !== null &&
      typeof rawSelections === "object" &&
      !Array.isArray(rawSelections)
        ? Object.entries(rawSelections)
        : null;
    const valid =
      entries !== null &&
      entries.length === expected.size &&
      entries.every(
        ([entryKey, item]) =>
          item !== null &&
          typeof item === "object" &&
          entryKey === item.image_id &&
          expected.has(entryKey) &&
          Number.isInteger(item.rating) &&
          item.rating >= 0 &&
          item.rating <= 5 &&
          ["none", "keep", "reject"].includes(item.flag) &&
          typeof item.comment === "string" &&
          item.comment.length <= 2000,
      );
    if (!valid) return fallback;
    return {
      clientName: typeof stored.clientName === "string" ? stored.clientName.slice(0, 80) : fallback.clientName,
      baseVersion: typeof stored.baseVersion === "number" && Number.isSafeInteger(stored.baseVersion) && stored.baseVersion >= 0
        ? Math.floor(stored.baseVersion) : fallback.baseVersion,
      selections: rawSelections as Record<string, ReviewSelection>,
    };
  } catch {
    return fallback;
  }
}

export function storeReviewDraft(
  token: string,
  clientId: string,
  draft: ReviewDraft,
  storage = localStorage,
): void {
  storage.setItem(key(token, clientId), JSON.stringify(draft));
}

export function selectionLabel(flag: ReviewFlag): string {
  return flag === "keep" ? tr("publicReviewApp.keep") : flag === "reject" ? tr("publicReviewApp.exclude") : tr("publicReviewApp.unmarked");
}

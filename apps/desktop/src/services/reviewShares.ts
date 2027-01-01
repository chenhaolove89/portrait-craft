import { locale } from "../i18n";
import { tr } from "../i18n";
import { errorDetail } from "./errorDetail";
import { getApiBaseUrl, getSessionAuthHeaders } from "./client";
import type { DeliveryItem } from "../types/api";
import type {
  ReviewAdminGallery,
  ReviewApplyResult,
  ReviewCreated,
  ReviewPublicGallery,
  ReviewSelection,
  ReviewSubmission,
} from "../types/review";

export class ReviewRequestError extends Error {
  constructor(message: string, readonly status: number) {
    super(message);
    this.name = "ReviewRequestError";
  }
}

async function request<T>(path: string, init?: RequestInit, sameOrigin = false): Promise<T> {
  let response: Response;
  try {
    response = await fetch(sameOrigin ? path : `${getApiBaseUrl()}${path}`, {
      ...init,
      headers: {
        "Accept-Language": locale(),
        "Content-Type": "application/json",
        ...(sameOrigin ? {} : getSessionAuthHeaders()),
        ...init?.headers,
      },
    });
  } catch {
    throw new ReviewRequestError(tr("reviewShares.cannotReachTheReviewServiceCheck"), 0);
  }
  if (!response.ok) {
    let message = tr("reviewShares.reviewRequestFailed", { status: response.status });
    try {
      const decoded = errorDetail(await response.json(), message);
      message = decoded.message;
    } catch {
      // Preserve the HTTP status when the response is not JSON.
    }
    throw new ReviewRequestError(message, response.status);
  }
  return await response.json() as T;
}

export function createReviewShare(title: string, expiresInHours: number, items: DeliveryItem[]): Promise<ReviewCreated> {
  return request("/reviews", {
    method: "POST",
    body: JSON.stringify({ title, expires_in_hours: expiresInHours, items }),
  });
}

export function listReviewShares(): Promise<ReviewAdminGallery[]> {
  return request("/reviews");
}

export function revokeReviewShare(reviewId: string): Promise<ReviewAdminGallery> {
  return request(`/reviews/${encodeURIComponent(reviewId)}/revoke`, { method: "POST" });
}

export function applyReviewShare(reviewId: string, clientId?: string): Promise<ReviewApplyResult> {
  return request(`/reviews/${encodeURIComponent(reviewId)}/apply`, {
    method: "POST",
    body: JSON.stringify({ client_id: clientId || null }),
  });
}

export function fetchPublicReview(token: string, clientId: string): Promise<ReviewPublicGallery> {
  // Same-origin is intentional: the customer's device must never call its own 127.0.0.1.
  return request(`/public/shares/${encodeURIComponent(token)}?client_id=${encodeURIComponent(clientId)}`, undefined, true);
}

export function submitPublicReview(token: string, payload: {
  client_id: string;
  client_name: string;
  base_version: number;
  selections: ReviewSelection[];
}): Promise<ReviewSubmission> {
  return request(`/public/shares/${encodeURIComponent(token)}/responses`, {
    method: "POST", body: JSON.stringify(payload),
  }, true);
}

const LINKS_KEY = "portrait-craft.review-links.v1";

export function loadReviewLinks(): Record<string, string> {
  try {
    const value: unknown = JSON.parse(localStorage.getItem(LINKS_KEY) || "{}");
    if (!value || typeof value !== "object" || Array.isArray(value)) return {};
    return Object.fromEntries(Object.entries(value).filter((entry): entry is [string, string] =>
      typeof entry[1] === "string" && /^https?:\/\//.test(entry[1]),
    ));
  } catch {
    return {};
  }
}

export function rememberReviewLink(reviewId: string, shareUrl: string | null): void {
  const links = loadReviewLinks();
  if (shareUrl) links[reviewId] = shareUrl;
  else delete links[reviewId];
  try {
    localStorage.setItem(LINKS_KEY, JSON.stringify(links));
  } catch {
    // Ignore storage quota or privacy-mode errors so the caller still renders the one-time share URL.
  }
}

export const CATEGORIES = ["bug", "feature", "raw", "tether", "other"] as const;
export const PLATFORMS = ["windows", "mac", "android", "website"] as const;
export type CategoryKey = (typeof CATEGORIES)[number];
export type PlatformKey = (typeof PLATFORMS)[number];

export type FeedbackCode =
  | "NOT_FOUND" | "ORIGIN_DENIED" | "RATE_LIMITED"
  | "INVALID_JSON" | "INVALID_BODY" | "INVALID_FIELD"
  | "MESSAGE_TOO_SHORT" | "MESSAGE_TOO_LONG" | "UNAVAILABLE" | "TICKET_FAILED";

// Also sanitize older clients' submissions at the Worker boundary.
export function feedbackPageUrl(raw: string): string {
  try {
    const url = new URL(raw);
    if (url.protocol === "https:" || url.protocol === "http:") return url.origin + url.pathname;
  } catch {
    // An invalid source is optional. Never forward the raw value.
  }
  return "";
}

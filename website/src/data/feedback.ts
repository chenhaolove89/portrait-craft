import type { CategoryKey, FeedbackCode, PlatformKey } from "../../shared/feedback";
import type { en } from "../i18n/en";
import { REPO_URL } from "./links";

type FeedbackCopy = typeof en.feedback;

export function feedbackError(t: FeedbackCopy, code: unknown): string {
  const messages: Record<FeedbackCode, string> = t.errors;
  return typeof code === "string" && Object.hasOwn(messages, code)
    ? messages[code as FeedbackCode]
    : t.failed;
}

// Opening a public issue must never copy a private draft, contact or page URL into GitHub.
export function publicIssueUrl(t: FeedbackCopy, category: CategoryKey, platform: PlatformKey, version: string) {
  const params = new URLSearchParams({
    title: `[${t.categories[category]}] `,
    body: `${t.platform}: ${t.platforms[platform]}\n${t.version}: ${version}\n\n`,
  });
  return `${REPO_URL}/issues/new?${params}`;
}

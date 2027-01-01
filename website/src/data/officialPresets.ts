import type { Lang } from "../i18n";

interface Display {
  name: string;
  category: string;
  description: string;
  tags: string[];
}

interface OfficialFeed {
  entries: { id: string; share_code: string }[];
  display: Record<string, Partial<Record<Lang, Display>>>;
}

// A shared name, author or user-provided id alone never identifies an official preset.
export function officialDisplay(feed: OfficialFeed, code: string, lang: Lang) {
  const entry = feed.entries.find((item) => item.id.startsWith("official-plaza:") && item.share_code === code);
  return entry ? feed.display?.[entry.id]?.[lang] : undefined;
}

export async function fetchOfficialDisplay(code: string, lang: Lang, signal: AbortSignal) {
  const response = await fetch(`${import.meta.env.BASE_URL}community-presets-feed.json`, {
    referrerPolicy: "no-referrer",
    signal,
  });
  if (!response.ok) return;
  return officialDisplay(await response.json(), code, lang);
}

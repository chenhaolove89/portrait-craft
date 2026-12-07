/**
 * Parses a single local path or file:// URL dropped into the desktop viewport.
 * Preserves POSIX forward slashes and only normalizes Windows drive paths.
 */
export function parseDroppedFileUrl(raw: string): string | null {
  const trimmed = raw.trim();
  if (!trimmed || trimmed.startsWith("#")) return null;

  if (/^file:\/\//i.test(trimmed)) {
    try {
      const url = new URL(trimmed);
      if (url.protocol !== "file:") return null;
      const host = url.hostname.toLowerCase();
      if (host !== "" && host !== "localhost") return null;

      const decoded = decodeURIComponent(url.pathname);
      if (!decoded || decoded.startsWith("//")) return null;

      const winDriveMatch = /^\/([A-Za-z]:\/.*)$/.exec(decoded);
      if (winDriveMatch) {
        return winDriveMatch[1].replace(/\//g, "\\");
      }
      return decoded;
    } catch {
      return null;
    }
  }

  if (/^[A-Za-z]:[\\/]/.test(trimmed)) {
    return trimmed;
  }
  if (trimmed.startsWith("/") && !trimmed.startsWith("//")) {
    return trimmed;
  }
  return null;
}

/**
 * Extracts valid local file paths from a text/uri-list or text/plain drop payload.
 */
export function parseDroppedUriList(uriList: string): string[] {
  const paths: string[] = [];
  for (const line of uriList.split(/\r?\n/)) {
    const parsed = parseDroppedFileUrl(line);
    if (parsed) paths.push(parsed);
  }
  return paths;
}

import { formatMessage, hasMessage } from "./index";

// Rust returns only a stable identifier and optional diagnostics. Never parse the path or error text.
export function nativeMessage(value: unknown): string {
  const raw = value instanceof Error ? value.message : String(value);
  const split = raw.indexOf(": ");
  const code = split < 0 ? raw : raw.slice(0, split);
  if (!code.startsWith("native.") || !hasMessage(code)) return raw;
  return formatMessage(code) + (split < 0 ? "" : raw.slice(split));
}

export function nativeFailure(error: unknown): never {
  throw new Error(nativeMessage(error));
}

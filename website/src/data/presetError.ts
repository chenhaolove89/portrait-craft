import type { en } from "../i18n/en";

export class PresetError extends Error {
  readonly code: keyof typeof en.preset.errors;

  constructor(code: keyof typeof en.preset.errors) {
    super(code);
    this.code = code;
  }
}

// Required file fields must not depend on the visitor's current language.
export const WIRE_DEFAULTS = { name: "Untitled preset", category: "Community" };

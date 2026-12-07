import type { LutAsset, LutSettings } from "../types/api";

export const MAX_LUT_BYTES = 8_000_000;

export interface CubeFileContent {
  content: string;
  name: string;
}

export interface LutSelectionState {
  asset: LutAsset | null;
  missing: boolean;
}

/** Keep an unavailable asset reference visible instead of silently changing the recipe. */
export function resolveLutSelection(
  assets: LutAsset[], settings: LutSettings | null,
): LutSelectionState {
  const asset = settings
    ? assets.find((candidate) => candidate.id === settings.asset_id) ?? null
    : null;
  return { asset, missing: settings !== null && asset === null };
}

export async function readCubeFile(
  file: Pick<File, "name" | "size" | "text">,
): Promise<CubeFileContent> {
  if (!file.name.toLocaleLowerCase().endsWith(".cube")) {
    throw new Error("Choose a 3D .cube LUT file.");
  }
  if (file.size < 1 || file.size > MAX_LUT_BYTES) {
    throw new Error("The LUT must contain UTF-8 text and must not exceed 8 MB.");
  }
  const content = await file.text();
  if (new TextEncoder().encode(content).byteLength > MAX_LUT_BYTES) {
    throw new Error("The LUT exceeds the 8 MB UTF-8 text limit.");
  }
  return { content, name: file.name.slice(0, -5).slice(0, 100) || "Imported LUT" };
}

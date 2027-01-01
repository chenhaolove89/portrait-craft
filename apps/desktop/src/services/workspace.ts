import { readHistoryLabel, type HistoryMessage } from "../i18n/history";
import { tr } from "../i18n";
import type { ActivePresetSlot, ComputeMode, PresetScope, PresetStackState, WorkbenchRecipe } from "../types/api";
import type { ImportScope } from "./delivery";
import { normalizeRecipe } from "./recipes";
import { parseRecipeSyncBatch } from "./recipeSync";
import type { RecipeSyncBatch } from "./recipeSync";
import { isHistoryEdited } from "./workflowPipeline";

const STORAGE_KEY = "portrait-craft.workspace.v1";
const MAX_FULL_HISTORIES = 24;
const MAX_STORED_ENTRIES = 50;
// Stay below the common 5 MiB localStorage quota; culling and presets have separate keys.
const MAX_WORKSPACE_CHARACTERS = 4_500_000;

export interface EditHistoryEntry extends Partial<HistoryMessage> {
  id: string;
  label: string;
  created_at: string;
  recipe: WorkbenchRecipe;
  preset_stack?: PresetStackState;
  virtual_copy_id?: string;
}

export interface ImageEditHistory {
  /** A version restore or undo compaction can leave a retouched first entry. */
  initial_edited?: boolean;
  entries: EditHistoryEntry[];
  index: number;
  updated_at: string;
}

export interface PersistedWorkspace {
  version: 1;
  input_dir: string;
  output_dir: string;
  recursive?: boolean;
  compute_mode: ComputeMode;
  preview_path: string;
  import_scope?: ImportScope;
  imported_paths?: string[];
  active_recipe: WorkbenchRecipe;
  histories: Record<string, ImageEditHistory>;
  last_sync?: RecipeSyncBatch;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return !!value && typeof value === "object" && !Array.isArray(value);
}

function isColor(value: unknown): boolean {
  if (!isRecord(value)) return false;
  return Array.isArray(value.curve) && value.curve.length === 5 &&
    value.curve.every((point) => typeof point === "number" && Number.isFinite(point)) &&
    isRecord(value.hsl);
}

function isRecipe(value: unknown): value is WorkbenchRecipe {
  if (!isRecord(value) || !isRecord(value.adjustments)) return false;
  const settings = value.adjustments;
  return typeof value.preset === "string" && isRecord(value.strength_overrides) &&
    ["color", "subject", "background"].every((scope) => isColor(settings[scope])) &&
    isRecord(settings.detail) && isRecord(settings.framing) &&
    (value.face_edits === undefined || (Array.isArray(value.face_edits) &&
      value.face_edits.every((edit) => isRecord(edit) && Number.isInteger(edit.face_index) &&
        isRecord(edit.overrides)))) &&
    ["jpg", "png", "tiff", "webp"].includes(String(value.export_format)) &&
    typeof value.export_quality === "number" && Number.isFinite(value.export_quality) &&
    (value.export_max_edge === null || typeof value.export_max_edge === "number");
}

function sanitizePresetSlot(raw: unknown, expectedKind: "portrait" | "scene"): ActivePresetSlot | null {
  if (!isRecord(raw)) return null;
  if (
    typeof raw.presetId !== "string" || !raw.presetId.trim() ||
    typeof raw.name !== "string" || !raw.name.trim() ||
    raw.kind !== expectedKind ||
    !Array.isArray(raw.scopes) ||
    !isRecord(raw.baseline)
  ) {
    return null;
  }
  const scopes = raw.scopes.filter((item): item is PresetScope => typeof item === "string");
  if (!scopes.length) return null;
  const strength = typeof raw.strength === "number" && Number.isFinite(raw.strength)
    ? Math.max(0, Math.min(1.5, raw.strength))
    : 1;
  const manualDelta = isRecord(raw.manualDelta)
    ? (raw.manualDelta as ActivePresetSlot["manualDelta"])
    : {};
  return {
    presetId: raw.presetId.slice(0, 96),
    name: raw.name.slice(0, 60),
    kind: expectedKind,
    scopes,
    strength,
    enabled: raw.enabled !== false,
    childSafe: raw.childSafe === true,
    baseline: {
      strengths: isRecord(raw.baseline.strengths) ? (raw.baseline.strengths as ActivePresetSlot["baseline"]["strengths"]) : {},
      adjustments: isRecord(raw.baseline.adjustments) ? (raw.baseline.adjustments as ActivePresetSlot["baseline"]["adjustments"]) : {},
      ...(isRecord(raw.baseline.lut_bundle) &&
      typeof raw.baseline.lut_bundle.asset_id === "string" &&
      typeof raw.baseline.lut_bundle.name === "string" &&
      typeof raw.baseline.lut_bundle.strength === "number"
        ? {
            lut_bundle: {
              asset_id: raw.baseline.lut_bundle.asset_id,
              name: raw.baseline.lut_bundle.name,
              strength: raw.baseline.lut_bundle.strength,
              ...(typeof raw.baseline.lut_bundle.embedded_cube_relpath === "string"
                ? { embedded_cube_relpath: raw.baseline.lut_bundle.embedded_cube_relpath }
                : {}),
            },
          }
        : {}),
    },
    manualDelta,
    modified: raw.modified === true && Object.keys(manualDelta).length > 0,
  };
}

export function sanitizePresetStack(raw: unknown): PresetStackState | undefined {
  if (!isRecord(raw)) return undefined;
  const portrait = sanitizePresetSlot(raw.portrait, "portrait");
  const scene = sanitizePresetSlot(raw.scene, "scene");
  if (!portrait && !scene) return undefined;
  return { portrait, scene };
}

function historyWindowStart(length: number, index: number): number {
  return Math.max(0, Math.min(index, length - MAX_STORED_ENTRIES));
}

function parseHistories(value: unknown): Record<string, ImageEditHistory> {
  if (!value || typeof value !== "object") return {};
  const histories: Record<string, ImageEditHistory> = {};
  for (const [path, candidate] of Object.entries(value)) {
    if (!candidate || typeof candidate !== "object") continue;
    const history = candidate as Partial<ImageEditHistory>;
    if (!Array.isArray(history.entries)) continue;
    const allEntries = history.entries.filter((entry): entry is EditHistoryEntry =>
      !!entry && typeof entry.id === "string" && typeof entry.label === "string" &&
      typeof entry.created_at === "string" && isRecipe(entry.recipe),
    );
    const selected = Math.trunc(Number(history.index) || 0);
    const dropped = historyWindowStart(allEntries.length, selected);
    const entries = allEntries.slice(dropped, dropped + MAX_STORED_ENTRIES).map((entry) => {
      const cleanedStack = sanitizePresetStack(entry.preset_stack);
      const { preset_stack: _raw, virtual_copy_id: rawCopyId, label_key, label_params, label_param_keys, ...rest } = entry;
      const cleanedCopyId = typeof rawCopyId === "string" && rawCopyId.trim()
        ? rawCopyId.trim().slice(0, 64)
        : undefined;
      return {
        ...rest,
        ...readHistoryLabel({ label_key, label_params, label_param_keys }, entry.label),
        recipe: normalizeRecipe(entry.recipe),
        ...(cleanedStack ? { preset_stack: cleanedStack } : {}),
        ...(cleanedCopyId ? { virtual_copy_id: cleanedCopyId } : {}),
      };
    });
    if (!entries.length) continue;
    histories[path] = {
      entries,
      initial_edited: history.initial_edited === true || (dropped > 0 && isHistoryEdited({
        entries: allEntries, index: dropped, updated_at: "",
      })),
      index: Math.max(0, Math.min(selected - dropped, entries.length - 1)),
      updated_at: typeof history.updated_at === "string"
        ? history.updated_at
        : entries[entries.length - 1].created_at,
    };
  }
  return histories;
}

export function parseWorkspace(stored: unknown): PersistedWorkspace | null {
  if (!stored || typeof stored !== "object") return null;
  const workspace = stored as Partial<PersistedWorkspace>;
  if (workspace.version !== 1 || !isRecipe(workspace.active_recipe)) return null;
  const lastSync = parseRecipeSyncBatch(workspace.last_sync);
  const importedPaths = Array.isArray(workspace.imported_paths)
    ? Array.from(new Set(workspace.imported_paths.filter((item): item is string => typeof item === "string" && !!item.trim())))
    : [];
  const hasExplicitPaths = workspace.import_scope === "paths" && importedPaths.length > 0;
  return {
    version: 1,
    input_dir: typeof workspace.input_dir === "string" ? workspace.input_dir : "",
    output_dir: typeof workspace.output_dir === "string" ? workspace.output_dir : "",
    compute_mode: ["local", "cloud", "hybrid"].includes(workspace.compute_mode || "")
      ? workspace.compute_mode as ComputeMode
      : "local",
    preview_path: typeof workspace.preview_path === "string" ? workspace.preview_path : "",
    ...(workspace.recursive === true ? { recursive: true } : {}),
    ...(hasExplicitPaths ? { import_scope: "paths" as const, imported_paths: importedPaths } : {}),
    active_recipe: normalizeRecipe(workspace.active_recipe),
    histories: parseHistories(workspace.histories),
    ...(lastSync ? { last_sync: lastSync } : {}),
  };
}

export type WorkspaceRestoreAction =
  | { kind: "paths"; paths: string[] }
  | { kind: "folder"; folder: string; recursive: boolean }
  | { kind: "none" };

export function resolveWorkspaceRestoreAction(workspace: PersistedWorkspace | null): WorkspaceRestoreAction {
  if (!workspace) return { kind: "none" };
  if (workspace.import_scope === "paths" && workspace.imported_paths?.length) {
    return { kind: "paths", paths: workspace.imported_paths };
  }
  if (workspace.input_dir) {
    return { kind: "folder", folder: workspace.input_dir, recursive: workspace.recursive === true };
  }
  return { kind: "none" };
}

export function loadWorkspace(): PersistedWorkspace | null {
  try {
    return parseWorkspace(JSON.parse(localStorage.getItem(STORAGE_KEY) || "null"));
  } catch {
    return null;
  }
}

export function selectInspectedPreview(
  current: string,
  inspectedPaths: string[],
  preserveRestored = false,
): string {
  if (inspectedPaths.includes(current) || (preserveRestored && current)) return current;
  return inspectedPaths[0] || "";
}

export interface WorkspaceStorageResult {
  trimmed: boolean;
  characters: number;
}

function isDefaultRelight(value: WorkbenchRecipe["adjustments"]["relight"]): boolean {
  if (!value) return true;
  return (
    value.preset === "none" &&
    value.strength === 0 &&
    value.warmth === 0 &&
    value.shadow_lift === 0 &&
    value.preserve_background === 85 &&
    (value.ambient_dim === undefined || value.ambient_dim === 0) &&
    (value.shadow_contrast === undefined || value.shadow_contrast === 0) &&
    !value.key_light &&
    !value.rim_light
  );
}

function isDefaultRestore(value: WorkbenchRecipe["adjustments"]["restore"]): boolean {
  if (!value) return true;
  return (
    value.mode === "off" &&
    value.strength === 0 &&
    value.detail_preserve === 35 &&
    !value.face_restore_enabled &&
    value.face_restore_fidelity === 0.8 &&
    value.face_restore_strength === 65
  );
}

function isDefaultColorGrading(value: WorkbenchRecipe["adjustments"]["color_grading"]): boolean {
  if (!value) return true;
  const zeroWheel = (w: { saturation: number; luminance: number }) => w.saturation === 0 && w.luminance === 0;
  return (
    zeroWheel(value.shadows) &&
    zeroWheel(value.midtones) &&
    zeroWheel(value.highlights) &&
    value.blending === 50 &&
    value.balance === 0
  );
}

function isDefaultCameraCalibration(value: WorkbenchRecipe["adjustments"]["camera_calibration"]): boolean {
  if (!value) return true;
  return (
    value.shadow_tint === 0 &&
    value.red_hue === 0 &&
    value.red_saturation === 0 &&
    value.green_hue === 0 &&
    value.green_saturation === 0 &&
    value.blue_hue === 0 &&
    value.blue_saturation === 0
  );
}

function isDefaultDefringe(value: WorkbenchRecipe["adjustments"]["defringe"]): boolean {
  if (!value) return true;
  return value.purple_amount === 0 && value.green_amount === 0;
}

function isDefaultFrequencySeparation(value: WorkbenchRecipe["adjustments"]["frequency_separation"]): boolean {
  if (!value) return true;
  return (
    value.method === "median_bilateral" &&
    value.split_radius === 0.008 &&
    (value.radius_px === null || value.radius_px === undefined) &&
    value.low_strokes.length === 0 &&
    value.high_strokes.length === 0
  );
}

function isDefaultBackdrop(value: WorkbenchRecipe["adjustments"]["backdrop"]): boolean {
  if (!value) return true;
  return (
    value.cleanup_strength === 0 &&
    value.replace_mode === "none" &&
    value.replace_color === "#E6E9EE" &&
    value.gradient_edge_darken === 0.25 &&
    value.decontaminate_edges === 0.65 &&
    value.edge_match_strength === 0.3 &&
    (value.edge_extend === undefined || value.edge_extend === 0)
  );
}

function isDefaultWatermark(value: WorkbenchRecipe["watermark"]): boolean {
  if (!value) return true;
  return (
    !value.enabled &&
    value.kind === "text" &&
    value.text === "© PortraitCraft Studio" &&
    value.logo_path === null &&
    value.font_scale === 0.036 &&
    value.color === "#FFFFFF" &&
    value.opacity === 0.45 &&
    value.position === "bottom_right" &&
    value.margin_ratio === 0.04 &&
    value.rotation === 0
  );
}

function isDefaultFilenameTemplate(value: WorkbenchRecipe["filename_template"]): boolean {
  if (!value) return true;
  return !value.enabled && value.pattern === "{orig}" && value.seq_start === 1 && !value.date_str;
}

const COMPACTABLE_ZERO_STRENGTH_KEYS = [
  "neutral_gray",
  "skin_whitening",
  "skin_tone_unify",
  "body_skin_tone",
  "shine_removal",
  "eyeglass_glare_removal",
  "eye_bag_removal",
  "nasolabial_fold",
  "fine_wrinkle_removal",
  "smile_line_sculpt",
  "double_chin_removal",
  "neck_wrinkle_removal",
  "eye_white",
  "teeth_whitening",
  "lip_color",
  "eyebrow_detail",
  "eye_size",
  "nose_width",
  "mouth_width",
  "jaw_slim",
  "cheekbone_slim",
  "smooth_face_contour",
  "chin_length",
  "face_scale",
  "smile_lift",
  "hairline_height",
  "hair_part_fill",
  "hairline_fluff_fill",
  "hair_shine",
  "white_hair_darken",
  "hair_root_touchup",
  "hair_volume",
  "eye_distance",
  "lipstick",
  "blush",
  "eyeshadow",
  "aegyo_sal",
  "contour",
  "eyebrow_fill",
  "iris_clarity",
  "contact_lens_tint",
  "dewy_skin_highlight",
  "body_skin_smoothing",
  "body_skin_evenness",
  "underarm_cleanup",
  "clothing_dewrinkle",
  "clothing_lint_removal",
  "head_scale",
  "shoulder_width",
  "waist_slim",
  "arm_slim",
  "hip_width",
  "leg_slim",
  "leg_length",
] as const;

function compactStrengthOverrides(
  strengths: WorkbenchRecipe["strength_overrides"],
): WorkbenchRecipe["strength_overrides"] {
  const next = { ...strengths } as Record<string, unknown>;
  for (const key of COMPACTABLE_ZERO_STRENGTH_KEYS) {
    if (next[key] === 0) delete next[key];
  }
  if (next.lipstick_shade === "bean_paste") delete next.lipstick_shade;
  if (next.lipstick_finish === "satin") delete next.lipstick_finish;
  if (next.blush_shade === "peach") delete next.blush_shade;
  if (next.contact_lens_shade === "natural") delete next.contact_lens_shade;
  if (next.allow_face_reshape === false) delete next.allow_face_reshape;
  if (next.allow_body_reshape === false) delete next.allow_body_reshape;
  if (next.auto_subject_adaptation === false) delete next.auto_subject_adaptation;
  return next as unknown as WorkbenchRecipe["strength_overrides"];
}

function compactRecipeForStorage(recipe: WorkbenchRecipe): WorkbenchRecipe {
  const dropRelight = isDefaultRelight(recipe.adjustments.relight);
  const dropRestore = isDefaultRestore(recipe.adjustments.restore);
  const dropGrading = isDefaultColorGrading(recipe.adjustments.color_grading);
  const dropCalibration = isDefaultCameraCalibration(recipe.adjustments.camera_calibration);
  const dropDefringe = isDefaultDefringe(recipe.adjustments.defringe);
  const dropFreqSep = isDefaultFrequencySeparation(recipe.adjustments.frequency_separation);
  const dropBackdrop = isDefaultBackdrop(recipe.adjustments.backdrop);
  const adjustments = { ...recipe.adjustments };
  if (dropRelight) delete adjustments.relight;
  if (dropRestore) delete adjustments.restore;
  if (dropGrading) delete adjustments.color_grading;
  if (dropCalibration) delete adjustments.camera_calibration;
  if (dropDefringe) delete adjustments.defringe;
  if (dropFreqSep) delete adjustments.frequency_separation;
  if (dropBackdrop) delete adjustments.backdrop;
  const compacted: WorkbenchRecipe = {
    ...recipe,
    strength_overrides: compactStrengthOverrides(recipe.strength_overrides),
    adjustments,
  };
  if (isDefaultWatermark(compacted.watermark)) delete compacted.watermark;
  if (isDefaultFilenameTemplate(compacted.filename_template)) delete compacted.filename_template;
  if (compacted.export_color_space === "srgb") delete compacted.export_color_space;
  if (compacted.preserve_exif === true) delete compacted.preserve_exif;
  return compacted;
}

export function storeWorkspace(
  workspace: PersistedWorkspace,
  characterBudget = MAX_WORKSPACE_CHARACTERS,
): WorkspaceStorageResult {
  const budget = Math.max(1, Math.floor(characterBudget));
  const recentImages = Object.entries(workspace.histories)
    .sort(([, left], [, right]) => right.updated_at.localeCompare(left.updated_at));
  let trimmed = false;
  const histories: Record<string, ImageEditHistory> = Object.fromEntries(recentImages.map(([path, history], i) => {
    const keepUndo = i < MAX_FULL_HISTORIES;
    const dropped = keepUndo ? historyWindowStart(history.entries.length, history.index) : history.index;
    const count = keepUndo ? MAX_STORED_ENTRIES : 1;
    const entries = history.entries.slice(dropped, dropped + count).map((entry) => ({
      ...entry,
      recipe: compactRecipeForStorage(entry.recipe),
    }));
    if (entries.length < history.entries.length) trimmed = true;
    return [path, {
      ...history,
      entries,
      initial_edited: isHistoryEdited({ ...history, index: dropped }),
      index: Math.max(0, Math.min(history.index - dropped, entries.length - 1)),
    }];
  }));
  const activeRecipe = compactRecipeForStorage(workspace.active_recipe);
  const serialize = () => JSON.stringify({ ...workspace, active_recipe: activeRecipe, histories });
  let serialized = serialize();
  if (serialized.length > budget) {
    // Remove oldest undo snapshots first, never the selected snapshot for an image.
    const removable = Object.entries(histories).flatMap(([path, history]) =>
      history.entries.flatMap((entry, index) => index === history.index ? [] : [{ path, entry, index }]),
    ).sort((left, right) => left.entry.created_at.localeCompare(right.entry.created_at));
    let estimatedLength = serialized.length;
    const discarded = new Set<EditHistoryEntry>();
    for (const { entry } of removable) {
      if (estimatedLength <= budget) break;
      discarded.add(entry);
      // Removing an entry also removes one separating comma; index digits can only shrink.
      estimatedLength -= JSON.stringify(entry).length + 1;
      trimmed = true;
    }
    for (const history of Object.values(histories)) {
      const selected = history.entries[history.index];
      const first = history.entries.findIndex((entry) => !discarded.has(entry));
      if (first > 0) history.initial_edited = isHistoryEdited({ ...history, index: first });
      history.entries = history.entries.filter((entry) => !discarded.has(entry));
      history.index = history.entries.indexOf(selected);
    }
    serialized = serialize();
  }
  if (serialized.length > budget) {
    throw new Error(tr("workspace.browserStorageFullPreviousSavePreserved"));
  }
  localStorage.setItem(STORAGE_KEY, serialized);
  return { trimmed, characters: serialized.length };
}

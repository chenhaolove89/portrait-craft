import { tr } from "../i18n";
import type { ComputeMode, PresetStackState, WorkbenchRecipe } from "./api";

export type ProjectCullFlag = "none" | "keep" | "reject";
export type ProjectCullColorLabel = "none" | "red" | "yellow" | "green" | "blue" | "purple";
export type ProjectStatus = "draft" | "culling" | "retouching" | "delivered" | "archived";
export type ProjectOrigin = "desktop" | "mobile_sync" | "migrated_legacy";
export type ProjectPhotoOrigin = "local_folder" | "local_file" | "mobile_upload" | "tether";

export const PROJECT_STATUS_META: Record<
  ProjectStatus,
  { label: string; tone: "muted" | "info" | "accent" | "ok" | "archive" }
> = {
  draft: { get label() { return tr("projectHubView.awaitingImport"); }, tone: "muted" },
  culling: { get label() { return tr("projectHubView.culling"); }, tone: "info" },
  retouching: { get label() { return tr("projectHubView.retouching"); }, tone: "accent" },
  delivered: { get label() { return tr("projectHubView.delivered"); }, tone: "ok" },
  archived: { get label() { return tr("projectHubView.archived"); }, tone: "archive" },
};

export const PROJECT_STATUS_ORDER: readonly ProjectStatus[] = [
  "draft",
  "culling",
  "retouching",
  "delivered",
  "archived",
] as const;

export interface ProjectDefaultPresets {
  portrait_preset_id?: string | null;
  portrait_strength?: number;
  scene_preset_id?: string | null;
  scene_strength?: number;
  legacy_preset?: string | null;
}

export interface ProjectStats {
  total_images: number;
  kept_images: number;
  rejected_images: number;
  edited_images: number;
}

export interface ProjectImageInput {
  source_path: string;
  edited?: boolean | null;
  recipe: WorkbenchRecipe;
  rating: number;
  flag: ProjectCullFlag;
  color_label?: ProjectCullColorLabel;
  comment: string;
}

export interface ProjectImageSnapshot extends ProjectImageInput {
  filename: string;
  source_size_bytes: number;
  source_sha256: string;
}

export interface ProjectVersionRequest {
  project_id?: string;
  project_name: string;
  note: string;
  input_dir: string;
  output_dir: string;
  compute_mode: ComputeMode;
  selected_path: string;
  images: ProjectImageInput[];
}

export interface ProjectVersionSummary {
  version_id: string;
  version: number;
  note: string;
  created_at: string;
  image_count: number;
}

export interface ProjectVersionSnapshot {
  schema_version: 1;
  version_id: string;
  project_id: string;
  version: number;
  project_name: string;
  note: string;
  created_at: string;
  input_dir: string;
  output_dir: string;
  compute_mode: ComputeMode;
  selected_path: string;
  images: ProjectImageSnapshot[];
}

export interface ProjectSummary {
  project_id: string;
  project_name: string;
  client_name?: string;
  notes?: string;
  status?: ProjectStatus;
  origin?: ProjectOrigin;
  mobile_project_id?: string | null;
  input_dir: string;
  source_dirs?: string[];
  output_dir?: string;
  default_presets?: ProjectDefaultPresets;
  has_cover_thumb?: boolean;
  cover_url?: string | null;
  cover_urls?: string[];
  stats?: ProjectStats;
  created_at: string;
  updated_at: string;
  last_opened_at?: string | null;
  versions: ProjectVersionSummary[];
}

export interface ProjectCreateRequest {
  project_name: string;
  client_name?: string;
  notes?: string;
  status?: ProjectStatus;
  origin?: ProjectOrigin;
  input_dir?: string;
  output_dir?: string;
  default_presets?: ProjectDefaultPresets;
  recursive?: boolean;
}

export interface ProjectUpdateRequest {
  project_name?: string;
  client_name?: string;
  notes?: string;
  status?: ProjectStatus;
  output_dir?: string;
  default_presets?: ProjectDefaultPresets;
  cover_image_path?: string;
  mark_opened?: boolean;
}

export interface ProjectWorkspacePhoto {
  photo_id?: string | null;
  edited?: boolean | null;
  source_path: string;
  filename: string;
  origin: ProjectPhotoOrigin;
  mobile_photo_id?: string | null;
  source_sha256?: string | null;
  recipe: Record<string, unknown>;
  preset_stack?: PresetStackState | null;
  culling: Record<string, unknown>;
  history?: Record<string, unknown> | null;
  mobile_synced_at?: string | null;
  updated_at?: string | null;
}

export interface ProjectWorkspaceState {
  schema_version: 1;
  revision?: number;
  project_id: string;
  input_dir: string;
  source_dirs: string[];
  output_dir: string;
  compute_mode: ComputeMode;
  selected_path: string;
  import_scope: "folder" | "files" | "mixed";
  imported_paths?: string[] | null;
  active_recipe?: Record<string, unknown> | null;
  photos: Record<string, ProjectWorkspacePhoto>;
  last_sync?: Record<string, unknown> | null;
  offline_paths: string[];
  updated_at: string;
}

export interface ProjectWorkspaceUpdateRequest {
  base_revision?: number;
  removed_photo_ids?: string[];
  input_dir: string;
  source_dirs: string[];
  output_dir: string;
  compute_mode: ComputeMode;
  selected_path: string;
  import_scope: "folder" | "files" | "mixed";
  imported_paths?: string[] | null;
  active_recipe?: Record<string, unknown> | null;
  photos: Record<string, ProjectWorkspacePhoto>;
  last_sync?: Record<string, unknown> | null;
}

export interface ProjectImportRequest {
  folder?: string;
  paths?: string[];
  recursive?: boolean;
  apply_default_presets?: boolean;
}

export interface ProjectImportResult {
  project: ProjectSummary;
  added_count: number;
  skipped_count: number;
  added_paths: string[];
}

export interface ProjectRelinkRequest {
  old_prefix: string;
  new_dir: string;
}

export interface ProjectRelinkResult {
  project: ProjectSummary;
  relinked_count: number;
  still_missing_count: number;
  offline_paths: string[];
}

export interface ProjectSnapshotCreated {
  project: ProjectSummary;
  snapshot: ProjectVersionSummary;
}

export type ProjectCheckStatus = "unchanged" | "missing" | "changed" | "unavailable" | "missing_lut";

export interface ProjectImageCheck {
  source_path: string;
  status: ProjectCheckStatus;
  detail: string;
}

export interface ProjectRestoreResult {
  project: ProjectSummary;
  snapshot: ProjectVersionSnapshot;
  checks: ProjectImageCheck[];
  can_restore: boolean;
  issues: string[];
}

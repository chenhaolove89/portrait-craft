import type { ComputeMode, WorkbenchRecipe } from "./api";

export type ProjectCullFlag = "none" | "keep" | "reject";
export type ProjectCullColorLabel = "none" | "red" | "yellow" | "green" | "blue" | "purple";

export interface ProjectImageInput {
  source_path: string;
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
  input_dir: string;
  created_at: string;
  updated_at: string;
  versions: ProjectVersionSummary[];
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

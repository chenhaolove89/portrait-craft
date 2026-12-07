import type { WorkbenchRecipe } from "./api";
import type { ProjectCullFlag } from "./project";

export type ProjectRole = "owner" | "editor" | "viewer";

export interface CollaborationUser {
  user_id: string;
  username: string;
  display_name: string;
  is_admin: boolean;
}

export interface CollaborationSession {
  user: CollaborationUser;
  token: string;
  expires_at: string;
}

export interface StoredCollaborationSession extends CollaborationSession {
  server_url: string;
}

export interface CollaborationStatus {
  enabled: boolean;
  needs_bootstrap: boolean;
}

export interface AccountInput {
  username: string;
  display_name: string;
  password: string;
}

export interface ProjectMember {
  user_id: string;
  username: string;
  display_name: string;
  role: ProjectRole;
  joined_at: string;
}

export interface SharedProjectSummary {
  project_id: string;
  name: string;
  role: ProjectRole;
  revision: number;
  member_count: number;
  image_count: number;
  created_at: string;
  updated_at: string;
}

export interface SharedImageUpdate {
  base_revision: number;
  filename: string;
  source_sha256: string;
  source_size_bytes: number;
  recipe: WorkbenchRecipe;
  rating: number;
  flag: ProjectCullFlag;
  comment: string;
  original_upload_id?: string;
}

export interface OriginalUploadReceipt {
  upload_id: string;
  image_id: string;
  filename: string;
  source_sha256: string;
  source_size_bytes: number;
  original_available: boolean;
}

export interface OriginalStorageStatus {
  enabled: boolean;
  max_original_bytes: number;
}

export interface SharedImage extends Omit<SharedImageUpdate, "base_revision" | "original_upload_id"> {
  image_id: string;
  original_available: boolean;
  revision: number;
  updated_by: CollaborationUser;
  updated_at: string;
}

export interface ProjectEvent {
  revision: number;
  event_type: string;
  actor: CollaborationUser;
  created_at: string;
  image?: SharedImage | null;
  payload: Record<string, unknown>;
}

export interface ProjectEventPage {
  events: ProjectEvent[];
  revision: number;
  has_more: boolean;
}

export interface SharedProjectDetail extends SharedProjectSummary {
  members: ProjectMember[];
  images: SharedImage[];
}

export interface SourceFingerprint {
  source_path: string;
  filename: string;
  source_size_bytes: number;
  source_sha256: string;
}

export interface PendingSharedImage {
  image: SharedImage;
  reason: "missing_original" | "local_changes";
}

export type CollaborationConnection = "connecting" | "online" | "reconnecting" | "offline";

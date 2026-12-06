export type ComputeMode = "local" | "cloud" | "hybrid";

export interface RetouchStrengths {
  skin_smoothing: number;
  blemish_removal: number;
  under_eye_cleanup: number;
  dodge_burn: number;
  warmth_shift: number;
  highlight_recovery: number;
  shadow_lift: number;
  preserve_texture: number;
  allow_liquify: boolean;
  allow_face_reshape: boolean;
}

export interface PresetConfig {
  name: string;
  display_name: string;
  description: string;
  strengths: RetouchStrengths;
  look?: "natural" | "vivid";
  child_safe: boolean;
  export_format: "jpg" | "png";
  export_quality: number;
  create_psd: boolean;
  create_proof: boolean;
  recommended_compute: ComputeMode;
}

export interface LayerPlan {
  name: string;
  kind:
    | "base"
    | "raw_developed"
    | "retouch_blemish"
    | "retouch_skin"
    | "dodge_burn"
    | "color_grade";
  blend_mode: string;
  opacity: number;
  visible: boolean;
  notes: string;
}

export interface FaceDetectionSummary {
  faces_detected: number;
  subject_regions: Array<Record<string, number>>;
  provider: string;
  notes: string;
}

export interface ImageTaskResult {
  source_path: string;
  status: "pending" | "running" | "succeeded" | "failed";
  output_export_path: string | null;
  output_psd_path: string | null;
  output_proof_path: string | null;
  output_detail_proof_path: string | null;
  intermediate_tiff_path: string | null;
  compute_provider: string | null;
  layers: LayerPlan[];
  face_summary: FaceDetectionSummary | null;
  warnings: string[];
  duration_ms: number | null;
  error: string | null;
}

export type JobState =
  | "queued"
  | "running"
  | "completed"
  | "partial_failed"
  | "failed"
  | "cancelled";

export interface BatchJobStatus {
  job_id: string;
  kind: "batch" | "single";
  status: JobState;
  preset: string;
  compute_mode: ComputeMode;
  input_target: string;
  output_dir: string;
  total_images: number;
  completed_images: number;
  succeeded_images: number;
  failed_images: number;
  current_file: string | null;
  results: ImageTaskResult[];
  error: string | null;
  created_at: string;
  updated_at: string;
}

export interface FolderInspection {
  folder: string;
  exists: boolean;
  total_files: number;
  supported_images: number;
  raw_count: number;
  raster_count: number;
  warnings: string[];
}

export interface ToolDoctorStatus {
  tool: string;
  available: boolean;
  cli_path: string | null;
  gui_path?: string | null;
  version: string | null;
  error: string | null;
}

export interface HealthReport {
  status: string;
  version: string;
  tools: {
    photocraft: ToolDoctorStatus;
    darktable: ToolDoctorStatus;
    lightcraft: ToolDoctorStatus;
  };
  compute: {
    local: Record<string, unknown>;
    cloud: Record<string, unknown>;
  };
  mcp: {
    server_name: string;
    transports: string[];
    tool_count: number;
  };
}

export interface AgentEvent {
  event_type: "assistant_delta" | "tool_call" | "tool_result" | "done" | "error";
  content: string;
  tool_name: string | null;
  tool_args: Record<string, unknown> | null;
  tool_result: unknown;
  session_id: string | null;
  timestamp: string;
}

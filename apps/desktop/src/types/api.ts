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

export type Hue = "red" | "orange" | "yellow" | "green" | "aqua" | "blue" | "purple" | "magenta";
export type ToneCurve = [number, number, number, number, number];
export interface HueBand {
  hue: number;
  saturation: number;
  lightness: number;
  saturation_limit: number;
}

export interface ColorAdjustments {
  exposure: number;
  contrast: number;
  highlights: number;
  shadows: number;
  whites: number;
  blacks: number;
  temperature: number;
  tint: number;
  vibrance: number;
  saturation: number;
  black_point: number;
  white_point: number;
  gamma: number;
  curve: ToneCurve;
  hsl: Partial<Record<Hue, HueBand>>;
}

export interface DetailAdjustments {
  clarity: number;
  sharpening: number;
  noise_reduction: number;
  grain: number;
}

export interface FacialDetailModule {
  enabled: boolean;
  strength: number;
}

export interface FacialDetailSettings {
  flyaway_removal: FacialDetailModule;
  teeth_whitening: FacialDetailModule;
  catchlight: FacialDetailModule;
}

export interface Framing {
  rotation: 0 | 90 | 180 | 270;
  flip_horizontal: boolean;
  aspect_ratio: "original" | "1:1" | "3:2" | "2:3" | "4:3" | "3:4" | "4:5" | "16:9";
}

export interface EditSettings {
  color: ColorAdjustments;
  subject: ColorAdjustments;
  background: ColorAdjustments;
  detail: DetailAdjustments;
  facial_details: FacialDetailSettings;
  framing: Framing;
}

export interface ColorMatchSettings {
  reference_path: string;
  strength: number;
  histogram_match: boolean;
  protect_skin: boolean;
  method: "reinhard";
}

export interface WorkbenchRecipe {
  preset: string;
  strength_overrides: RetouchStrengths;
  adjustments: EditSettings;
  export_format: "jpg" | "png";
  export_quality: number;
  export_max_edge: number | null;
  create_psd: boolean;
  create_proof: boolean;
  color_match: ColorMatchSettings | null;
}

export interface EditPreview {
  before: string;
  after: string;
  histogram: number[];
  faces: number;
}

export interface PresetConfig {
  name: string;
  display_name: string;
  description: string;
  strengths: RetouchStrengths;
  look?: "natural" | "vivid";
  adjustments?: EditSettings;
  child_safe: boolean;
  export_format: "jpg" | "png";
  export_quality: number;
  export_max_edge?: number | null;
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
    | "retouch_detail"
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
  color_match_method: string | null;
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
  color_match: ColorMatchSettings | null;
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
  images: Array<{ filename: string; path: string; is_raw: boolean }>;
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

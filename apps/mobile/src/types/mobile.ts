import { t } from "../i18n";
/** Core TypeScript domain types for Portrait Craft Mobile. */

export type MobileComputeSource = "offline_local" | "home_rig";
export type UploadBandwidthMode = "smart_preview" | "original_raw";

export interface PreviewFaceBox {
  face_index: number;
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface PreviewCropRect {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface MobileRepairStroke {
  kind: "heal";
  size: number;
  feather: number;
  flow: number;
  points: [number, number][];
  engine: "auto";
}

export interface MobileReshapeStrengths {
  jaw_slim: number;
  face_scale: number;
  eye_size: number;
  nose_width: number;
  smile_lift: number;
  hairline_height: number;
  hair_volume: number;
  waist_slim: number;
  arm_slim: number;
  leg_slim: number;
  leg_length: number;
  swan_neck: number;
  trapezius_slim: number;
}

export type RelightPresetId =
  | "none"
  | "soft_fill"
  | "direct_flash"
  | "softbox_key"
  | "octabox_beauty"
  | "rim_contour"
  | "ring_fill"
  | "studio_left"
  | "studio_right"
  | "top_rim"
  | "warm_sunset";

export interface MobileSceneAiSettings {
  relightPreset: RelightPresetId;
  relightStrength: number;
  relightWarmth: number;
  colorMatchRefPath: string | null;
  colorMatchRefName: string | null;
  colorMatchStrength: number;
  colorMatchProtectSkin: boolean;
  repairs: MobileRepairStroke[];
}

export type PerFaceOverrideMap = Record<
  number,
  Partial<MobilePortraitStrengths & MobileReshapeStrengths>
>;

export type HueKey =
  | "red"
  | "orange"
  | "yellow"
  | "green"
  | "aqua"
  | "blue"
  | "purple"
  | "magenta";

export const HUE_BAND_ORDER: readonly HueKey[] = [
  "red",
  "orange",
  "yellow",
  "green",
  "aqua",
  "blue",
  "purple",
  "magenta",
] as const;

export const HUE_BAND_LABELS: Record<HueKey, { label: string; swatch: string }> = {
  red: { get label() { return t("hue.red"); }, swatch: "#d46a6a" },
  orange: { get label() { return t("hue.orange"); }, swatch: "#d8925a" },
  yellow: { get label() { return t("hue.yellow"); }, swatch: "#d4b55c" },
  green: { get label() { return t("hue.green"); }, swatch: "#68b684" },
  aqua: { get label() { return t("hue.aqua"); }, swatch: "#5aa8b4" },
  blue: { get label() { return t("hue.blue"); }, swatch: "#638cc9" },
  purple: { get label() { return t("hue.purple"); }, swatch: "#997cc2" },
  magenta: { get label() { return t("hue.magenta"); }, swatch: "#c67298" },
};

export interface MobileHslBand {
  /** Hue rotation in degrees [-45, 45] (matches backend HueBand). */
  hue: number;
  /** Saturation shift [-1, 1]. */
  saturation: number;
  /** Lightness shift [-1, 1]. */
  lightness: number;
}

export interface MobileColorRecipe {
  /** Exposure in EV [-4, 4]. */
  exposure: number;
  /** Contrast [-1, 1]. */
  contrast: number;
  /** Highlights [-1, 1]. */
  highlights: number;
  /** Shadows [-1, 1]. */
  shadows: number;
  /** Whites [-1, 1]. */
  whites: number;
  /** Blacks [-1, 1]. */
  blacks: number;
  /** Relative white-balance temperature [-1, 1], mapped to 2000K..10000K (0 = 5500K). */
  temperature: number;
  /** Green-Magenta tint [-1, 1]. */
  tint: number;
  /** Skin-aware vibrance [-1, 1]. */
  vibrance: number;
  /** Global saturation [-1, 1]. */
  saturation: number;
  /** Vignette amount [-100, 100] (negative darkens edges, positive brightens edges). */
  vignette: number;
  /** Per-band 8-channel HSL adjustments. */
  hsl: Record<HueKey, MobileHslBand>;
}

/** Heavy AI portrait retouching parameters executed on the paired home workstation. */
export interface MobilePortraitStrengths {
  skin_smoothing: number;
  neutral_gray: number;
  blemish_removal: number;
  eye_bag_removal: number;
  nasolabial_fold: number;
  teeth_whitening: number;
  skin_whitening: number;
  lip_wrinkle_smooth: number;
  white_hair_darken: number;
  hand_beautify: number;
  /** Mapped to backend adjustments.backdrop.edge_extend [0, 1]. */
  backdrop_edge_extend: number;
}

export interface HomeRigNodeInfo {
  hostname: string;
  version: string;
  gpu_name: string;
  vram_total_mb: number;
  effective_tier: string;
  foundation_ready: boolean;
  mobile_inbox_dir: string;
}

export type HomeRigTransportMode =
  | "lan_direct"
  | "system_tailscale"
  | "embedded_tsnet"
  | "p2p_hole_punch"
  | "direct_http";

export type P2pRouteMode =
  | "p2p_direct"
  | "encrypted_relay"
  | "negotiating"
  | "disconnected";

export type TsnetRouteMode =
  | "tailscale_p2p"
  | "tailscale_derp"
  | "negotiating"
  | "needs_login"
  | "disconnected";

export interface P2pPairingPayload {
  v: 2;
  endpointId: string;
  token: string;
  relayUrl?: string;
  directAddrs?: string[];
  host?: string;
}

export interface UnifiedTailscaleTarget {
  hostname: string;
  dnsName?: string;
  ips: string[];
  port: number;
  controlUrl?: string | null;
  embeddedTsnet: boolean;
}

export interface UnifiedIrohTarget {
  endpointId: string;
  relayUrl?: string;
  directAddrs?: string[];
}

export interface UnifiedPairingPayloadV3 {
  v: 3;
  host?: string;
  token: string;
  lanUrls: string[];
  tailscale?: UnifiedTailscaleTarget;
  iroh?: UnifiedIrohTarget;
}

export interface TsnetClientStatus {
  available: boolean;
  active: boolean;
  backendState: string;
  needsLogin: boolean;
  authUrl?: string | null;
  localProxyUrl?: string | null;
  targetAddr?: string | null;
  hostname?: string | null;
  dnsName?: string | null;
  tailscaleIps: string[];
  controlUrl?: string | null;
  routeMode: TsnetRouteMode;
  derpRegion?: string | null;
  remoteAddr?: string | null;
  rttMs?: number | null;
  lastError?: string | null;
}

export interface P2pTunnelStatus {
  active: boolean;
  localProxyUrl: string | null;
  targetEndpointId: string | null;
  clientEndpointId: string | null;
  routeMode: P2pRouteMode;
  selectedRemoteAddr: string | null;
  rttMs: number | null;
  relayUrl: string | null;
}

export interface HomeRigConnection {
  baseUrl: string;
  token: string;
  connected: boolean;
  latencyMs: number | null;
  nodeInfo: HomeRigNodeInfo | null;
  lastError: string | null;
  transportMode?: HomeRigTransportMode;
  p2pEndpointId?: string | null;
  p2pRouteMode?: P2pRouteMode | null;
  p2pRemoteAddr?: string | null;
  p2pRelayUrl?: string | null;
  tsnetRouteMode?: TsnetRouteMode | null;
  tsnetDerpRegion?: string | null;
  tsnetRemoteAddr?: string | null;
  tsnetControlUrl?: string | null;
  tsnetNeedsLogin?: boolean;
  tsnetAuthUrl?: string | null;
  unifiedTicket?: UnifiedPairingPayloadV3 | null;
}

export interface PairingPayload {
  v: 1;
  urls: string[];
  token: string;
  host?: string;
}

export interface RemoteFolderImage {
  filename: string;
  path: string;
  extension: string;
  size_bytes: number;
  is_raw: boolean;
}

export interface MobileHistogramRgb {
  r: number[];
  g: number[];
  b: number[];
  luma: number[];
  skin_zone?: { low: number; high: number; mean_luma?: number } | null;
}

export interface RemoteUploadResult {
  staged_path: string;
  filename: string;
  size_bytes: number;
  sha256: string;
  is_raw: boolean;
}

export interface RemoteWebpPreviewResponse {
  before: string;
  after: string;
  histogram_rgb?: MobileHistogramRgb | null;
  exif?: Record<string, unknown> | null;
  auto_lens_profile?: Record<string, unknown> | null;
  semantic_mask?: string | null;
  faces: number;
  face_regions?: PreviewFaceBox[];
  source_size: [number, number];
  framed_size: [number, number];
  roi_box?: [number, number, number, number] | null;
  full_resolution_roi?: boolean;
}

export interface MobileV2PresetSelection {
  portraitId?: string | null;
  sceneId?: string | null;
  comboId?: string | null;
}

export interface RemoteWorkstationPresetV2 {
  id: string;
  kind: "portrait" | "scene" | "combo" | "modifier";
  name: string;
  category: string;
  tags: string[];
  description: string;
  builtin: boolean;
  favorite: boolean;
  swatch: string;
  child_safe: boolean;
  origin_source: string;
  combo_refs?: {
    portrait_id?: string | null;
    scene_id?: string | null;
  } | null;
  preview_color?: Partial<
    Pick<
      MobileColorRecipe,
      "exposure" | "contrast" | "highlights" | "shadows" | "temperature" | "tint" | "vibrance" | "saturation"
    >
  >;
}

export type OfflineCategory = "all" | "film" | "wedding" | "portrait" | "outdoor" | "vintage" | "night";

export interface MobilePreset {
  id: string;
  name: string;
  badge: string;
  description: string;
  accent: string;
  backendPreset: string;
  color: Partial<MobileColorRecipe>;
  portrait?: Partial<MobilePortraitStrengths>;
  category?: Exclude<OfflineCategory, "all">;
}

export interface RawExifSummary {
  make?: string;
  model?: string;
  iso?: number;
  exposureTimeSec?: number;
  fNumber?: number;
  focalLengthMm?: number;
  orientation: number;
}

export interface MobilePhotoSource {
  id: string;
  projectId?: string;
  name: string;
  origin: "phone_local" | "home_folder" | "camera_watch" | "live_capture";
  /** Object URL or data URL for offline WebGL rendering. */
  localPreviewUrl: string | null;
  /** Local File object when picked from phone album / camera watch (for later home-rig upload). */
  localFile: File | null;
  /** Path on home workstation once uploaded or picked from a home folder. */
  remotePath: string | null;
  /** Latest WebP retouched preview returned by the home workstation. */
  remoteAfterUrl: string | null;
  /** Latest WebP original preview returned by the home workstation. */
  remoteBeforeUrl: string | null;
  /** Latest 1:1 full-resolution ROI patch returned while zoomed in. */
  remoteRoiUrl?: string | null;
  /** ROI patch bounding box [x, y, width, height] in framed_size pixel coordinates. */
  remoteRoiBox?: [number, number, number, number] | null;
  /** Framed pixel dimensions [width, height] reported by the workstation. */
  remoteFramedSize?: [number, number] | null;
  /** Detected left-to-right face regions for tap-to-select per-face retouching. */
  faceRegions?: PreviewFaceBox[];
  /** Whether the full raw file has been uploaded (vs lightweight smart preview). */
  uploadedFullRaw?: boolean;
  /** Whether the full original File/Blob is safely persisted in local IndexedDB storage. */
  hasPersistedOriginal?: boolean;
  /** SHA-256 of the uploaded file returned by the home workstation (used for desktop project ingest). */
  remoteSha256?: string | null;
  sizeBytes?: number;
  isRaw?: boolean;
  rawExif?: RawExifSummary | null;
  /** Time of the edit, independent of upload and retry delays. */
  editedAt?: string;
  /** Per-photo independent recipe inside a shoot project. */
  recipe?: MobileColorRecipe;
  strengths?: MobilePortraitStrengths;
  reshape?: MobileReshapeStrengths;
  sceneAi?: MobileSceneAiSettings;
  perFaceOverrides?: PerFaceOverrideMap;
  presetId?: string | null;
  backendPreset?: string;
  v2Selection?: MobileV2PresetSelection | null;
}

export interface MobileProjectPhotoRecord {
  id: string;
  projectId: string;
  name: string;
  origin: MobilePhotoSource["origin"];
  isRaw: boolean;
  sizeBytes?: number;
  rawExif?: RawExifSummary | null;
  remotePath?: string | null;
  remoteSha256?: string | null;
  uploadedFullRaw?: boolean;
  persistedPreviewDataUrl?: string | null;
  hasPersistedOriginal?: boolean;
  recipe: MobileColorRecipe;
  strengths: MobilePortraitStrengths;
  reshape?: MobileReshapeStrengths;
  sceneAi?: MobileSceneAiSettings;
  perFaceOverrides?: PerFaceOverrideMap;
  presetId: string | null;
  backendPreset: string;
  v2Selection?: MobileV2PresetSelection | null;
  addedAt: string;
  editedAt?: string;
}

export interface MobileProject {
  id: string;
  name: string;
  createdAt: string;
  updatedAt: string;
  /** Default preset automatically applied to newly arriving camera photos in this project. */
  autoPresetId: string | null;
  /** Last watched local/remote folder path hint for this shoot project. */
  watchFolderHint: string;
  photoCount: number;
  coverThumbUrl: string | null;
  /** Paired desktop project ID (`16-char hex`) once synced to the home workstation. */
  desktopProjectId?: string | null;
}

export interface CameraWatchStatus {
  active: boolean;
  mode: "none" | "directory_picker" | "tauri_native";
  label: string;
  importedCount: number;
  lastError: string | null;
}

export function createEmptyHsl(): Record<HueKey, MobileHslBand> {
  return {
    red: { hue: 0, saturation: 0, lightness: 0 },
    orange: { hue: 0, saturation: 0, lightness: 0 },
    yellow: { hue: 0, saturation: 0, lightness: 0 },
    green: { hue: 0, saturation: 0, lightness: 0 },
    aqua: { hue: 0, saturation: 0, lightness: 0 },
    blue: { hue: 0, saturation: 0, lightness: 0 },
    purple: { hue: 0, saturation: 0, lightness: 0 },
    magenta: { hue: 0, saturation: 0, lightness: 0 },
  };
}

export function createDefaultColorRecipe(): MobileColorRecipe {
  return {
    exposure: 0,
    contrast: 0,
    highlights: 0,
    shadows: 0,
    whites: 0,
    blacks: 0,
    temperature: 0,
    tint: 0,
    vibrance: 0,
    saturation: 0,
    vignette: 0,
    hsl: createEmptyHsl(),
  };
}

export interface MonitorAssistSettings {
  focusPeaking: boolean;
  zebra: boolean;
  grid: boolean;
  mirror: boolean;
}

export interface UvcCameraDevice {
  deviceId: string;
  label: string;
  isExternalUvc: boolean;
  isSonyCamera: boolean;
}

export interface RemoteTetherSession {
  session_id: string;
  status: "watching" | "stopped" | "error";
  watch_dir: string;
  session_dir: string;
  captured_count: number;
}

export function createDefaultMonitorAssist(): MonitorAssistSettings {
  return {
    focusPeaking: false,
    zebra: false,
    grid: true,
    mirror: false,
  };
}

export function createDefaultPortraitStrengths(): MobilePortraitStrengths {
  return {
    skin_smoothing: 0,
    neutral_gray: 0,
    blemish_removal: 0,
    eye_bag_removal: 0,
    nasolabial_fold: 0,
    teeth_whitening: 0,
    skin_whitening: 0,
    lip_wrinkle_smooth: 0,
    white_hair_darken: 0,
    hand_beautify: 0,
    backdrop_edge_extend: 0,
  };
}

export function createDefaultReshapeStrengths(): MobileReshapeStrengths {
  return {
    jaw_slim: 0,
    face_scale: 0,
    eye_size: 0,
    nose_width: 0,
    smile_lift: 0,
    hairline_height: 0,
    hair_volume: 0,
    waist_slim: 0,
    arm_slim: 0,
    leg_slim: 0,
    leg_length: 0,
    swan_neck: 0,
    trapezius_slim: 0,
  };
}

export function createDefaultSceneAiSettings(): MobileSceneAiSettings {
  return {
    relightPreset: "none",
    relightStrength: 0,
    relightWarmth: 0,
    colorMatchRefPath: null,
    colorMatchRefName: null,
    colorMatchStrength: 0.72,
    colorMatchProtectSkin: true,
    repairs: [],
  };
}

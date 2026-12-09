import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { isTauri } from "@tauri-apps/api/core";
import { ArrowRight, Copy, Undo2, Upload, X } from "lucide-react";
import { AIModelCenterDialog } from "./components/AIModelCenterDialog";
import { CenterViewport } from "./components/CenterViewport";
import { CollaborationPanel } from "./components/CollaborationPanel";
import { ColorMatchPanel } from "./components/ColorMatchPanel";
import { DeliveryJobs } from "./components/DeliveryJobs";
import { DeliveryPanel } from "./components/DeliveryPanel";
import { EditWorkbench } from "./components/EditWorkbench";
import { Filmstrip } from "./components/Filmstrip";
import { PhotoLibrary } from "./components/PhotoLibrary";
import { PresetLibrary } from "./components/PresetLibrary";
import { ProjectVersionPanel } from "./components/ProjectVersionPanel";
import { RecipeSyncDialog } from "./components/RecipeSyncDialog";
import type { SyncRunOptions } from "./components/RecipeSyncDialog";
import { ShortcutsDialog } from "./components/ShortcutsDialog";
import { TetherPanel } from "./components/TetherPanel";
import { DeliveryInspector, GalleryInspector, WorkbenchHeader } from "./components/WorkbenchPanels";
import type { WorkbenchMode } from "./components/WorkbenchPanels";
import { RightAgentDrawer } from "./components/RightAgentDrawer";
import type { DodgeBurnEditorState } from "./components/DodgeBurnCanvas";
import { DEFAULT_FREQ_SEP_STATE } from "./components/FrequencySeparationCanvas";
import type { FrequencySeparationEditorState } from "./components/FrequencySeparationCanvas";
import type { LiquifyEditorState } from "./components/LiquifyCanvas";
import type { LocalEditorState } from "./components/LocalBrushControls";
import {
  analyzeCulling,
  applyCullingStrategy,
  cancelJob,
  connectJobWebSocket,
  connectTetherWebSocket,
  fetchAccelerationStatus,
  fetchHealth,
  fetchPresets,
  fetchPresetThumbnails,
  inspectFolder,
  inspectPaths,
  inspectSessionIdentitiesForSync,
  listJobs,
  listTetherSessions,
  openInPhotoCraft,
  precomputeEditMaps,
  previewEdits,
  retryJob,
  sampleWhiteBalance,
  submitBatchJob,
  submitDeliveryJob,
  startTetherSession,
  stopTetherSession,
  verifyDelivery,
} from "./services/client";
import type { JobSocketHandle } from "./services/client";
import {
  applyAiDecisions,
  buildEffectiveCullView,
  EMPTY_MANUAL_OVERRIDES,
  filterLibrary,
  getCulling,
  loadCulling,
  mergePathsIntoBurstGroup,
  mergeUndoSnapshot,
  reconcilePendingAiDecisions,
  resolveCullAnalyzeTarget,
  resolveVisibleLibraryTarget,
  restoreCullingSnapshot,
  splitPathFromBurstGroup,
  storeCulling,
  toCullingDecisionSnapshots,
  updateCulling,
} from "./services/culling";
import type { AgentEditProposal } from "./services/agentEdits";
import type { CullFilter, CullingPatch, LibraryViewMode, ManualCullOverrides } from "./services/culling";
import { buildBatchPayload, chunkDeliveryItems, findDuplicateOutputStem } from "./services/delivery";
import type { DeliveryRule, ImportScope } from "./services/delivery";
import { saveWorkbench } from "./services/desktopWorkspace";
import { changePhotoSelection } from "./services/photoSelection";
import type { PhotoSelection, SelectionModifiers } from "./services/photoSelection";
import { syncRecipeFields } from "./services/recipeSync";
import type { SyncField } from "./services/recipeSync";
import { normalizeFraming } from "./services/framing";
import { defaultFrequencySeparation, fromPreset, localizePresetName } from "./services/recipes";
import { createLocalLayer, defaultRangeMask, updateLocalLayer } from "./services/local";
import {
  createVirtualCopy,
  deleteVirtualCopy,
  ensurePhotoVirtualCopies,
  loadVirtualCopies,
  renameVirtualCopy,
  saveVirtualCopies,
  switchVirtualCopy,
  syncActiveVirtualCopyRecipe,
} from "./services/virtualCopies";
import type { VirtualCopiesStore } from "./services/virtualCopies";
import {
  applyGlassMaterialToDocument,
  loadGlassMaterial,
  prefersReducedTransparency,
  resolveEffectiveGlassMaterial,
  storeGlassMaterial,
} from "./services/glassMaterial";
import type { GlassMaterialMode } from "./services/glassMaterial";
import { hasManualEdits, maskForTool, withoutManualEdits } from "./services/manualRepair";
import type { RepairEditorState } from "./services/manualRepair";
import {
  extractShortcutContext,
  resolveEditorKeyDown,
  resolveLibraryKeyDown,
} from "./services/shortcuts";
import { isPreviewMaskPending, mergeRoiPreviewMetadata } from "./services/viewport";
import type { ZoomMode } from "./services/viewport";
import { useSharedWorkspace } from "./services/useSharedWorkspace";
import { useEditHistory } from "./services/useEditHistory";
import { resolveWorkspaceRestoreAction, selectInspectedPreview } from "./services/workspace";
import type { PersistedWorkspace } from "./services/workspace";
import {
  inspectionFromSnapshot,
  mergeProjectCulling,
  mergeProjectHistories,
  snapshotRestoreScope,
} from "./services/projectSnapshots";
import type { ProjectRestoreResult } from "./types/project";
import type {
  AccelerationStatus,
  BatchJobStatus,
  BrushStroke,
  ComputeMode,
  CullAnalyzeReport,
  CullingDecisionSnapshot,
  CullStrategy,
  DeliveryItem,
  DeliveryVerification,
  DodgeBurnStroke,
  EditPreview,
  EditSettings,
  FaceDiagnostic,
  FaceRegion,
  FolderInspection,
  FreqSepHighStroke,
  FreqSepLowStroke,
  FreqSepSoloView,
  FrequencySeparationSettings,
  HealthReport,
  Framing,
  LocalAdjustment,
  ManualLiquifyStroke,
  PhotoCullAnalysis,
  PresetConfig,
  PreviewCropRect,
  RetouchStrengths,
  SessionFaceIdentity,
  SourcePoint,
  TetherCapture,
  TetherSession,
  WorkbenchRecipe,
} from "./types/api";

interface RenderedPreview {
  path: string;
  key: string;
  manualKey: string;
  framing: Framing;
}

function recipeRenderKey(recipe: WorkbenchRecipe): string {
  const { preset, strength_overrides, adjustments, face_edits, color_match } = recipe;
  return JSON.stringify([preset, strength_overrides, adjustments, face_edits, color_match]);
}

function cleanFolderPath(path: string): string {
  return path.trim().replace(/^"(.*)"$/, "$1");
}

function manualRenderKey(recipe: WorkbenchRecipe): string {
  const { repairs, mask_corrections, dodge_burn_strokes, frequency_separation, local_adjustments, liquify_strokes, liquify_freeze_strokes } = recipe.adjustments;
  return JSON.stringify([repairs, mask_corrections, dodge_burn_strokes, frequency_separation, local_adjustments, liquify_strokes, liquify_freeze_strokes]);
}

const ZERO_FEATURE_BODY_STRENGTHS: Pick<
  RetouchStrengths,
  | "neutral_gray"
  | "skin_whitening"
  | "skin_tone_unify"
  | "body_skin_tone"
  | "shine_removal"
  | "eyeglass_glare_removal"
  | "eye_bag_removal"
  | "nasolabial_fold"
  | "fine_wrinkle_removal"
  | "smile_line_sculpt"
  | "double_chin_removal"
  | "neck_wrinkle_removal"
  | "eye_white"
  | "teeth_whitening"
  | "lip_color"
  | "eyebrow_detail"
  | "eye_size"
  | "nose_width"
  | "mouth_width"
  | "jaw_slim"
  | "cheekbone_slim"
  | "chin_length"
  | "face_scale"
  | "smile_lift"
  | "hairline_height"
  | "hair_part_fill"
  | "hair_shine"
  | "hair_volume"
  | "eye_distance"
  | "lipstick"
  | "lipstick_shade"
  | "lipstick_finish"
  | "blush"
  | "blush_shade"
  | "eyeshadow"
  | "aegyo_sal"
  | "contour"
  | "body_skin_smoothing"
  | "body_skin_evenness"
  | "underarm_cleanup"
  | "clothing_dewrinkle"
  | "head_scale"
  | "shoulder_width"
  | "waist_slim"
  | "arm_slim"
  | "hip_width"
  | "leg_slim"
  | "leg_length"
  | "allow_body_reshape"
  | "auto_subject_adaptation"
> = {
  neutral_gray: 0,
  skin_whitening: 0,
  skin_tone_unify: 0,
  body_skin_tone: 0,
  shine_removal: 0,
  eyeglass_glare_removal: 0,
  eye_bag_removal: 0,
  nasolabial_fold: 0,
  fine_wrinkle_removal: 0,
  smile_line_sculpt: 0,
  double_chin_removal: 0,
  neck_wrinkle_removal: 0,
  eye_white: 0,
  teeth_whitening: 0,
  lip_color: 0,
  eyebrow_detail: 0,
  eye_size: 0,
  nose_width: 0,
  mouth_width: 0,
  jaw_slim: 0,
  cheekbone_slim: 0,
  chin_length: 0,
  face_scale: 0,
  smile_lift: 0,
  hairline_height: 0,
  hair_part_fill: 0,
  hair_shine: 0,
  hair_volume: 0,
  eye_distance: 0,
  lipstick: 0,
  lipstick_shade: "bean_paste",
  lipstick_finish: "satin",
  blush: 0,
  blush_shade: "peach",
  eyeshadow: 0,
  aegyo_sal: 0,
  contour: 0,
  body_skin_smoothing: 0,
  body_skin_evenness: 0,
  underarm_cleanup: 0,
  clothing_dewrinkle: 0,
  head_scale: 0,
  shoulder_width: 0,
  waist_slim: 0,
  arm_slim: 0,
  hip_width: 0,
  leg_slim: 0,
  leg_length: 0,
  allow_body_reshape: false,
  auto_subject_adaptation: false,
};

const FALLBACK_PRESETS: PresetConfig[] = [
  {
    name: "vivid_portrait",
    display_name: "Vivid Portrait",
    description: "Deeper backgrounds, warmer skin, and a separate light adjustment for each face.",
    strengths: {
      skin_smoothing: 0.33,
      blemish_removal: 0.62,
      under_eye_cleanup: 0.24,
      dodge_burn: 0.58,
      warmth_shift: 0.16,
      highlight_recovery: 0.25,
      shadow_lift: 0.28,
      preserve_texture: 0.96,
      ...ZERO_FEATURE_BODY_STRENGTHS,
      allow_liquify: false,
      allow_face_reshape: false,
    },
    look: "vivid",
    child_safe: true,
    export_format: "jpg",
    export_bit_depth: 8,
    tiff_compression: "none",
    export_quality: 95,
    create_psd: true,
    create_proof: true,
    recommended_compute: "local",
  },
  {
    name: "studio_portrait",
    display_name: "Studio Portrait",
    description: "Adult studio retouching with balanced graduated crease sculpting, ITA whitening, and natural jawline.",
    strengths: {
      skin_smoothing: 0.14,
      blemish_removal: 0.36,
      under_eye_cleanup: 0.32,
      dodge_burn: 0.32,
      warmth_shift: 0.06,
      highlight_recovery: 0.26,
      shadow_lift: 0.22,
      preserve_texture: 0.97,
      ...ZERO_FEATURE_BODY_STRENGTHS,
      neutral_gray: 0.36,
      skin_whitening: 0.46,
      skin_tone_unify: 0.58,
      shine_removal: 0.44,
      eye_bag_removal: 0.52,
      nasolabial_fold: 0.46,
      fine_wrinkle_removal: 0.62,
      smile_line_sculpt: 0.5,
      jaw_slim: 0.18,
      allow_liquify: false,
      allow_face_reshape: true,
    },
    look: "natural",
    child_safe: false,
    export_format: "jpg",
    export_bit_depth: 8,
    tiff_compression: "none",
    export_quality: 95,
    create_psd: true,
    create_proof: true,
    recommended_compute: "local",
  },
  {
    name: "commercial_portrait",
    display_name: "Commercial Glamour",
    description: "Flagship commercial finish: ITA whitening, dimple-safe graduated crease sculpting, natural slim jaw & 80%+ pore grain.",
    strengths: {
      skin_smoothing: 0.36,
      blemish_removal: 0.6,
      under_eye_cleanup: 0.38,
      dodge_burn: 0.38,
      warmth_shift: 0.06,
      highlight_recovery: 0.26,
      shadow_lift: 0.26,
      preserve_texture: 0.95,
      ...ZERO_FEATURE_BODY_STRENGTHS,
      neutral_gray: 0.56,
      skin_whitening: 0.74,
      skin_tone_unify: 0.84,
      body_skin_tone: 0.88,
      body_skin_smoothing: 0.34,
      body_skin_evenness: 0.48,
      underarm_cleanup: 0.52,
      clothing_dewrinkle: 0.38,
      shine_removal: 0.54,
      eye_bag_removal: 0.76,
      nasolabial_fold: 0.74,
      fine_wrinkle_removal: 0.9,
      smile_line_sculpt: 0.84,
      lip_color: 0.16,
      jaw_slim: 0.46,
      allow_liquify: false,
      allow_face_reshape: true,
    },
    look: "natural",
    child_safe: false,
    export_format: "jpg",
    export_bit_depth: 8,
    tiff_compression: "none",
    export_quality: 95,
    create_psd: true,
    create_proof: true,
    recommended_compute: "local",
  },
  {
    name: "natural_portrait",
    display_name: "Natural Portrait",
    description: "Authentic natural-texture portrait look retaining lifelike skin relief.",
    strengths: {
      skin_smoothing: 0.20,
      blemish_removal: 0.48,
      under_eye_cleanup: 0.24,
      dodge_burn: 0.24,
      warmth_shift: 0.08,
      highlight_recovery: 0.28,
      shadow_lift: 0.22,
      preserve_texture: 0.94,
      ...ZERO_FEATURE_BODY_STRENGTHS,
      neutral_gray: 0.22,
      shine_removal: 0.30,
      eye_bag_removal: 0.24,
      nasolabial_fold: 0.18,
      fine_wrinkle_removal: 0.22,
      smile_line_sculpt: 0.16,
      allow_liquify: false,
      allow_face_reshape: false,
    },
    child_safe: true,
    export_format: "jpg",
    export_bit_depth: 8,
    tiff_compression: "none",
    export_quality: 95,
    create_psd: true,
    create_proof: true,
    recommended_compute: "local",
  },
  {
    name: "natural_family",
    display_name: "Natural Family",
    description:
      "Balanced family-documentary look with natural skin texture preservation.",
    strengths: {
      skin_smoothing: 0.22,
      blemish_removal: 0.45,
      under_eye_cleanup: 0.22,
      dodge_burn: 0.2,
      warmth_shift: 0.08,
      highlight_recovery: 0.3,
      shadow_lift: 0.2,
      preserve_texture: 0.88,
      ...ZERO_FEATURE_BODY_STRENGTHS,
      allow_liquify: false,
      allow_face_reshape: false,
    },
    child_safe: true,
    export_format: "jpg",
    export_bit_depth: 8,
    tiff_compression: "none",
    export_quality: 95,
    create_psd: true,
    create_proof: true,
    recommended_compute: "local",
  },
  {
    name: "child_safe",
    display_name: "Child Safe",
    description: "Conservative preset protecting children's skin texture and features.",
    strengths: {
      skin_smoothing: 0.08,
      blemish_removal: 0.15,
      under_eye_cleanup: 0.08,
      dodge_burn: 0.12,
      warmth_shift: 0.05,
      highlight_recovery: 0.25,
      shadow_lift: 0.18,
      preserve_texture: 0.95,
      ...ZERO_FEATURE_BODY_STRENGTHS,
      allow_liquify: false,
      allow_face_reshape: false,
    },
    child_safe: true,
    export_format: "jpg",
    export_bit_depth: 8,
    tiff_compression: "none",
    export_quality: 95,
    create_psd: true,
    create_proof: true,
    recommended_compute: "local",
  },
  {
    name: "backlit_warm",
    display_name: "Backlit Warm",
    description: "Recovers bright highlights and lifts golden-hour facial shadows.",
    strengths: {
      skin_smoothing: 0.25,
      blemish_removal: 0.45,
      under_eye_cleanup: 0.28,
      dodge_burn: 0.25,
      warmth_shift: 0.18,
      highlight_recovery: 0.45,
      shadow_lift: 0.42,
      preserve_texture: 0.85,
      ...ZERO_FEATURE_BODY_STRENGTHS,
      allow_liquify: false,
      allow_face_reshape: false,
    },
    child_safe: true,
    export_format: "jpg",
    export_bit_depth: 8,
    tiff_compression: "none",
    export_quality: 95,
    create_psd: true,
    create_proof: true,
    recommended_compute: "local",
  },
];

interface AppProps {
  initialWorkspace: PersistedWorkspace | null;
  workspaceError: string | null;
}

export function App({ initialWorkspace, workspaceError }: AppProps) {
  const [initialRecipe] = useState(() => {
    const key = initialWorkspace?.preview_path || "__workspace__";
    const history = initialWorkspace?.histories[key];
    return history?.entries[history.index]?.recipe ?? initialWorkspace?.active_recipe ?? fromPreset(
      FALLBACK_PRESETS.find((preset) => preset.name === "natural_family") ?? FALLBACK_PRESETS[0],
    );
  });
  const [inputDir, setInputDir] = useState(initialWorkspace?.input_dir ?? "");
  const [outputDir, setOutputDir] = useState(initialWorkspace?.output_dir ?? "");
  const [mode, setMode] = useState<WorkbenchMode>("library");
  const [assistantOpen, setAssistantOpen] = useState(false);
  const [livePreview, setLivePreview] = useState(true);
  const [inspecting, setInspecting] = useState(false);
  const [recursive, setRecursive] = useState(false);
  const [importScope, setImportScope] = useState<ImportScope>(
    () => (initialWorkspace?.import_scope === "paths" && initialWorkspace.imported_paths?.length ? "paths" : "folder"),
  );
  const [importedPaths, setImportedPaths] = useState<string[]>(
    () => (initialWorkspace?.import_scope === "paths" ? (initialWorkspace.imported_paths ?? []) : []),
  );
  const [computeMode, setComputeMode] = useState<ComputeMode>(initialWorkspace?.compute_mode || "local");
  const [presets, setPresets] = useState<PresetConfig[]>(FALLBACK_PRESETS);
  const [inspection, setInspection] = useState<FolderInspection | null>(null);
  const [culling, setCulling] = useState(loadCulling);
  const cullingRef = useRef(culling);
  cullingRef.current = culling;
  const activeInspectionFolderRef = useRef("");
  const restoredSnapshotScopeRef = useRef(false);
  activeInspectionFolderRef.current = inspection?.folder ?? "";
  const [cullFilter, setCullFilter] = useState<CullFilter>("all");
  const [libraryViewMode, setLibraryViewMode] = useState<LibraryViewMode>("burst");
  const [cullReport, setCullReport] = useState<CullAnalyzeReport | null>(null);
  const [aiAnalyzing, setAiAnalyzing] = useState(false);
  const [aiProgress, setAiProgress] = useState<{
    completed: number;
    total: number;
    currentFile: string | null;
  } | null>(null);
  const [aiStrategy, setAiStrategy] = useState<CullStrategy>("best_per_burst");
  const [aiUndoSnapshot, setAiUndoSnapshot] = useState<Record<string, CullingDecisionSnapshot> | null>(null);
  const [manualOverrides, setManualOverrides] = useState<ManualCullOverrides>(EMPTY_MANUAL_OVERRIDES);
  const cullAbortRef = useRef<AbortController | null>(null);
  const [selection, setSelection] = useState<PhotoSelection | null>(null);
  const [syncScope, setSyncScope] = useState<{ sourcePath: string; targets: string[] } | null>(null);
  const [syncBusy, setSyncBusy] = useState(false);
  const [sessionToneConsistency, setSessionToneConsistency] = useState(false);
  const [sessionExposureWbSync, setSessionExposureWbSync] = useState(false);
  const [deliveryRule, setDeliveryRule] = useState<DeliveryRule>("keep");
  const [presetThumbsByPath, setPresetThumbsByPath] = useState<Record<string, Record<string, string>>>({});
  const [presetThumbsLoading, setPresetThumbsLoading] = useState(false);
  const thumbAbortRef = useRef<AbortController | null>(null);
  const [jobs, setJobs] = useState<BatchJobStatus[]>([]);
  const [deliveryVerification, setDeliveryVerification] = useState<DeliveryVerification | null>(null);
  const [tetherSession, setTetherSession] = useState<TetherSession | null>(null);
  const [tetherStarting, setTetherStarting] = useState(false);
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [health, setHealth] = useState<HealthReport | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [editorFeedback, setEditorFeedback] = useState<string | null>(workspaceError);
  const [previewPath, setPreviewPath] = useState(initialWorkspace?.preview_path || "");
  const [editPreview, setEditPreview] = useState<EditPreview | null>(null);
  const [fitPreview, setFitPreview] = useState<EditPreview | null>(null);
  const [agentPreview, setAgentPreview] = useState<{
    id: string;
    baseRecipe: WorkbenchRecipe;
    preview: EditPreview;
  } | null>(null);
  const [showClothingMask, setShowClothingMask] = useState(false);
  const [zoomMode, setZoomMode] = useState<ZoomMode>("fit");
  const [holdingBefore, setHoldingBefore] = useState(false);
  const [panKeyActive, setPanKeyActive] = useState(false);
  const [filmstripCollapsed, setFilmstripCollapsed] = useState(false);
  const [shortcutsOpen, setShortcutsOpen] = useState(false);
  const [aiModelCenterOpen, setAiModelCenterOpen] = useState(false);
  const [acceleration, setAcceleration] = useState<AccelerationStatus | null>(null);
  const [glassMaterial, setGlassMaterial] = useState<GlassMaterialMode>(() => loadGlassMaterial());
  const [reducedTransparency, setReducedTransparency] = useState<boolean>(() => prefersReducedTransparency());
  const [brushFocusRequest, setBrushFocusRequest] = useState(0);
  const [draggingWindow, setDraggingWindow] = useState(false);
  const [localEditorState, setLocalEditorState] = useState<LocalEditorState>({
    layerId: null,
    toolActive: false,
    showMask: true,
    brush: { mode: "paint", size: 0.08, feather: 0.5, flow: 0.7 },
  });
  const [repairEditor, setRepairEditor] = useState<RepairEditorState>({
    tool: null, brush: { mode: "paint", size: 0.02, feather: 0.4, flow: 1 },
    cloneSource: null, showMask: true, healEngine: "auto",
  });
  const [cropMode, setCropMode] = useState(false);
  const [draftFraming, setDraftFraming] = useState<Framing | null>(null);
  const [liquifyState, setLiquifyState] = useState<LiquifyEditorState>({
    active: false,
    mode: "push",
    radius: 0.06,
    strength: 0.45,
    showFreezeMask: true,
  });
  const [dodgeBurnState, setDodgeBurnState] = useState<DodgeBurnEditorState>({
    active: false,
    mode: "dodge",
    range: "midtones",
    radius: 0.04,
    feather: 0.65,
    flow: 0.35,
    showOverlay: true,
  });
  const [freqSepState, setFreqSepState] = useState<FrequencySeparationEditorState>(DEFAULT_FREQ_SEP_STATE);
  const [wbEyedropperActive, setWbEyedropperActive] = useState(false);
  const [clippingWarning, setClippingWarning] = useState(false);
  const [referencePath, setReferencePath] = useState<string | null>(null);
  const [virtualCopiesStore, setVirtualCopiesStore] = useState<VirtualCopiesStore>(() => loadVirtualCopies());
  const [faceRegions, setFaceRegions] = useState<FaceRegion[]>([]);
  const [faceDiagnostics, setFaceDiagnostics] = useState<FaceDiagnostic[]>([]);
  const [bodyFaceIndices, setBodyFaceIndices] = useState<Array<number | null>>([]);
  const [selectedFace, setSelectedFace] = useState<number | null>(null);
  const [previewBusy, setPreviewBusy] = useState(false);
  const [previewError, setPreviewError] = useState<string | null>(null);
  const previewVersion = useRef(0);
  const renderedPreview = useRef<RenderedPreview | null>(null);
  const requestedPreview = useRef<string | null>(null);
  const previewAbortRef = useRef<AbortController | null>(null);
  const roiAbortRef = useRef<AbortController | null>(null);
  const inspectionVersion = useRef(0);
  const activeInspection = useRef<number | null>(null);
  const jobSocketsRef = useRef<Record<string, JobSocketHandle>>({});
  const copiedRecipeRef = useRef<WorkbenchRecipe | null>(null);
  const precomputedPathsRef = useRef<Set<string>>(new Set());
  const tetherSocketRef = useRef<WebSocket | null>(null);
  const seenTetherCapturesRef = useRef(new Set<string>());
  const persistenceErrorShown = useRef(false);
  const persistenceTrimShown = useRef(false);
  const cullingPersistenceErrorShown = useRef(false);
  const previewSource = previewPath;
  const images = inspection?.images;
  const rawAiByPath = useMemo(() => {
    const map: Record<string, PhotoCullAnalysis> = {};
    for (const item of cullReport?.photos ?? []) {
      map[item.path] = item;
    }
    return map;
  }, [cullReport]);
  const {
    groups: effectiveGroups,
    aiByPath,
    manualBestPaths,
    dismissedPaths: dismissedAiPaths,
  } = useMemo(
    () =>
      buildEffectiveCullView(
        images ?? [],
        cullReport?.groups ?? [],
        rawAiByPath,
        manualOverrides,
      ),
    [images, cullReport, rawAiByPath, manualOverrides],
  );
  const filmstrip = useMemo(
    () => filterLibrary(images ?? [], culling, cullFilter, aiByPath),
    [images, culling, cullFilter, aiByPath],
  );
  const visiblePaths = useMemo(() => filmstrip.map((image) => image.path), [filmstrip]);
  useEffect(() => {
    if (mode !== "library" || !visiblePaths.length) return;
    if (!visiblePaths.includes(previewSource)) {
      setPreviewPath(visiblePaths[0]);
    }
  }, [mode, previewSource, visiblePaths]);
  const selectedPaths = useMemo(() => {
    const picked = new Set(selection?.paths ?? [previewSource]);
    return new Set(visiblePaths.filter((path) => picked.has(path)));
  }, [previewSource, selection, visiblePaths]);
  const fallbackRecipeRef = useRef(initialRecipe);
  const {
    recipe,
    histories,
    historyEntries,
    historyIndex,
    canUndo,
    canRedo,
    commit,
    undo,
    redo,
    jump,
    replaceHistories,
    lastSync,
    syncNotice,
    syncSelected,
    undoLastSync,
  } = useEditHistory(previewSource, fallbackRecipeRef.current, initialWorkspace?.histories ?? {}, initialWorkspace?.last_sync);
  fallbackRecipeRef.current = recipe;

  const refreshHealth = useCallback(async (): Promise<boolean> => {
    try {
      const report = await fetchHealth();
      setHealth(report);
      setHealthError(null);
      return true;
    } catch (err) {
      setHealthError(err instanceof Error ? err.message : "Backend unavailable");
      return false;
    }
  }, []);

  const hydrateContextRef = useRef({ commit, initialWorkspace, preset: recipe.preset });
  hydrateContextRef.current = { commit, initialWorkspace, preset: recipe.preset };

  const hydrateBackendData = useCallback(() => {
    void fetchPresets()
      .then((loaded) => {
        if (loaded.length > 0) {
          setPresets(loaded);
          const ctx = hydrateContextRef.current;
          if (!ctx.initialWorkspace && !loaded.some((preset) => preset.name === ctx.preset)) {
            ctx.commit(fromPreset(loaded[0]), `预设：${localizePresetName(loaded[0].name, loaded[0].display_name)}`);
          }
        }
      })
      .catch(() => {
        // retain fallback preset metadata while offline
      });
    void listJobs()
      .then((loadedJobs) => {
        setJobs(loadedJobs);
        if (loadedJobs.length > 0) setActiveJobId((current) => current ?? loadedJobs[0].job_id);
      })
      .catch(() => {
        // ignore initial offline state
      });
    void fetchAccelerationStatus()
      .then((status) => setAcceleration(status))
      .catch(() => {
        // ignore offline acceleration probe
      });
  }, []);

  useEffect(() => () => {
    Object.values(jobSocketsRef.current).forEach((ws) => ws.close());
  }, []);

  useEffect(() => {
    let active = true;
    let timer: number | undefined;
    let attempts = 0;

    const probe = async () => {
      const ok = await refreshHealth();
      if (!active) return;
      if (ok) {
        hydrateBackendData();
        return;
      }
      attempts += 1;
      const delay = attempts <= 25 ? 1200 : 5000;
      timer = window.setTimeout(() => {
        if (active) void probe();
      }, delay);
    };

    void probe();

    return () => {
      active = false;
      if (timer !== undefined) window.clearTimeout(timer);
    };
  }, [hydrateBackendData, refreshHealth]);

  const upsertJob = useCallback((updated: BatchJobStatus) => {
    setJobs((prev) => {
      const idx = prev.findIndex((j) => j.job_id === updated.job_id);
      if (idx === -1) return [updated, ...prev];
      const next = [...prev];
      next[idx] = updated;
      return next;
    });
  }, []);

  const discardPreview = useCallback(() => {
    previewVersion.current += 1;
    previewAbortRef.current?.abort();
    previewAbortRef.current = null;
    roiAbortRef.current?.abort();
    roiAbortRef.current = null;
    renderedPreview.current = null;
    requestedPreview.current = null;
    setPreviewBusy(false);
    setPreviewError(null);
    setEditPreview(null);
    setFitPreview(null);
    setAgentPreview(null);
    setShowClothingMask(false);
    setZoomMode("fit");
    setCropMode(false);
    setDraftFraming(null);
    setWbEyedropperActive(false);
  }, []);

  const handleSharedChange = useCallback((path: string) => {
    if (path === previewSource) discardPreview();
  }, [discardPreview, previewSource]);
  const collaboration = useSharedWorkspace({
    imagePaths: inspection?.images.map((image) => image.path) ?? [],
    previewPath: previewSource,
    fallbackRecipe: recipe,
    histories,
    culling,
    replaceHistories,
    onCulling: setCulling,
    onRemoteChange: handleSharedChange,
  });

  const changeRecipe = useCallback((updated: WorkbenchRecipe, label = "调节") => {
    commit(updated, label);
  }, [commit]);

  const changeLocalSettings = useCallback((settings: EditSettings, label = "Local adjustment") => {
    commit({ ...recipe, adjustments: settings }, label);
  }, [commit, recipe]);

  const handleLocalStroke = useCallback((layerId: string, stroke: BrushStroke) => {
    commit({
      ...recipe,
      adjustments: {
        ...recipe.adjustments,
        local_adjustments: updateLocalLayer(
          recipe.adjustments.local_adjustments,
          layerId,
          (layer) => ({ ...layer, strokes: [...layer.strokes, stroke].slice(-64) }),
        ),
      },
    }, stroke.mode === "erase" ? "Erase local mask" : "Paint local mask", false);
  }, [commit, recipe]);

  const handleLocalUpdateLayer = useCallback((updatedLayer: LocalAdjustment, doCommit: boolean, label: string) => {
    commit({
      ...recipe,
      adjustments: {
        ...recipe.adjustments,
        local_adjustments: updateLocalLayer(
          recipe.adjustments.local_adjustments,
          updatedLayer.id,
          () => updatedLayer,
        ),
      },
    }, label, !doCommit);
  }, [commit, recipe]);

  const updateLiquifyState = useCallback((patch: Partial<LiquifyEditorState>) => {
    setLiquifyState((current) => ({ ...current, ...patch }));
  }, []);

  const handleLiquifyStroke = useCallback((stroke: ManualLiquifyStroke) => {
    const existing = recipe.adjustments.liquify_strokes ?? [];
    if (existing.length >= 128) return;
    commit({
      ...recipe,
      adjustments: {
        ...recipe.adjustments,
        liquify_strokes: [...existing, stroke],
      },
    }, stroke.mode === "reconstruct" ? "液化重建笔刷" : "手工液化推拉", false);
  }, [commit, recipe]);

  const handleFreezeStroke = useCallback((stroke: BrushStroke) => {
    const existing = recipe.adjustments.liquify_freeze_strokes ?? [];
    if (existing.length >= 64) return;
    commit({
      ...recipe,
      adjustments: {
        ...recipe.adjustments,
        liquify_freeze_strokes: [...existing, stroke],
      },
    }, stroke.mode === "erase" ? "擦除液化冻结区" : "绘制液化冻结保护", false);
  }, [commit, recipe]);

  const handleUndoLiquify = useCallback(() => {
    const existing = recipe.adjustments.liquify_strokes ?? [];
    if (!existing.length) return;
    commit({
      ...recipe,
      adjustments: {
        ...recipe.adjustments,
        liquify_strokes: existing.slice(0, -1),
      },
    }, "撤销上一笔液化", false);
  }, [commit, recipe]);

  const handleUndoFreeze = useCallback(() => {
    const existing = recipe.adjustments.liquify_freeze_strokes ?? [];
    if (!existing.length) return;
    commit({
      ...recipe,
      adjustments: {
        ...recipe.adjustments,
        liquify_freeze_strokes: existing.slice(0, -1),
      },
    }, "撤销上一笔冻结蒙版", false);
  }, [commit, recipe]);

  const handleClearLiquify = useCallback(() => {
    if (!recipe.adjustments.liquify_strokes?.length) return;
    commit({
      ...recipe,
      adjustments: { ...recipe.adjustments, liquify_strokes: [] },
    }, "清空手工液化", false);
  }, [commit, recipe]);

  const handleClearFreeze = useCallback(() => {
    if (!recipe.adjustments.liquify_freeze_strokes?.length) return;
    commit({
      ...recipe,
      adjustments: { ...recipe.adjustments, liquify_freeze_strokes: [] },
    }, "清空液化冻结蒙版", false);
  }, [commit, recipe]);

  const updateDodgeBurnState = useCallback((patch: Partial<DodgeBurnEditorState>) => {
    setDodgeBurnState((current) => ({ ...current, ...patch }));
  }, []);

  const handleDodgeBurnStroke = useCallback((stroke: DodgeBurnStroke) => {
    const existing = recipe.adjustments.dodge_burn_strokes ?? [];
    if (existing.length >= 128) return;
    commit({
      ...recipe,
      adjustments: {
        ...recipe.adjustments,
        dodge_burn_strokes: [...existing, stroke],
      },
    }, stroke.mode === "dodge" ? "中性灰减淡提亮" : "中性灰加深修容", false);
  }, [commit, recipe]);

  const handleUndoDodgeBurn = useCallback(() => {
    const existing = recipe.adjustments.dodge_burn_strokes ?? [];
    if (!existing.length) return;
    commit({
      ...recipe,
      adjustments: {
        ...recipe.adjustments,
        dodge_burn_strokes: existing.slice(0, -1),
      },
    }, "撤销上一笔中性灰", false);
  }, [commit, recipe]);

  const handleClearDodgeBurn = useCallback(() => {
    if (!recipe.adjustments.dodge_burn_strokes?.length) return;
    commit({
      ...recipe,
      adjustments: { ...recipe.adjustments, dodge_burn_strokes: [] },
    }, "清空全部中性灰笔刷", false);
  }, [commit, recipe]);

  const updateFreqSepState = useCallback((patch: Partial<FrequencySeparationEditorState>) => {
    setFreqSepState((current) => ({ ...current, ...patch }));
  }, []);

  const handleUpdateFreqSepConfig = useCallback((
    patch: Partial<Pick<FrequencySeparationSettings, "method" | "split_radius" | "radius_px">>,
    label: string,
  ) => {
    const current = recipe.adjustments.frequency_separation ?? defaultFrequencySeparation();
    commit({
      ...recipe,
      adjustments: {
        ...recipe.adjustments,
        frequency_separation: { ...current, ...patch },
      },
    }, label, true);
  }, [commit, recipe]);

  const handleFreqSepLowStroke = useCallback((stroke: FreqSepLowStroke) => {
    const current = recipe.adjustments.frequency_separation ?? defaultFrequencySeparation();
    if (current.low_strokes.length >= 128) return;
    commit({
      ...recipe,
      adjustments: {
        ...recipe.adjustments,
        frequency_separation: {
          ...current,
          low_strokes: [...current.low_strokes, stroke],
        },
      },
    }, stroke.mode === "mixer_smooth" ? "高低频·低频柔笔匀光影" : "高低频·低频吸色柔涂", false);
  }, [commit, recipe]);

  const handleFreqSepHighStroke = useCallback((stroke: FreqSepHighStroke) => {
    const current = recipe.adjustments.frequency_separation ?? defaultFrequencySeparation();
    if (current.high_strokes.length >= 128) return;
    commit({
      ...recipe,
      adjustments: {
        ...recipe.adjustments,
        frequency_separation: {
          ...current,
          high_strokes: [...current.high_strokes, stroke],
        },
      },
    }, stroke.mode === "high_clone" ? "高低频·高频克隆图章" : "高低频·高频祛瑕疵/碎发", false);
  }, [commit, recipe]);

  const handleUndoFreqSepLow = useCallback(() => {
    const current = recipe.adjustments.frequency_separation ?? defaultFrequencySeparation();
    if (!current.low_strokes.length) return;
    commit({
      ...recipe,
      adjustments: {
        ...recipe.adjustments,
        frequency_separation: {
          ...current,
          low_strokes: current.low_strokes.slice(0, -1),
        },
      },
    }, "撤销上一笔低频光影", false);
  }, [commit, recipe]);

  const handleUndoFreqSepHigh = useCallback(() => {
    const current = recipe.adjustments.frequency_separation ?? defaultFrequencySeparation();
    if (!current.high_strokes.length) return;
    commit({
      ...recipe,
      adjustments: {
        ...recipe.adjustments,
        frequency_separation: {
          ...current,
          high_strokes: current.high_strokes.slice(0, -1),
        },
      },
    }, "撤销上一笔高频纹理", false);
  }, [commit, recipe]);

  const handleClearFreqSep = useCallback(() => {
    const current = recipe.adjustments.frequency_separation ?? defaultFrequencySeparation();
    if (!current.low_strokes.length && !current.high_strokes.length) return;
    commit({
      ...recipe,
      adjustments: {
        ...recipe.adjustments,
        frequency_separation: {
          ...current,
          low_strokes: [],
          high_strokes: [],
        },
      },
    }, "清空全部高低频笔刷", false);
  }, [commit, recipe]);

  const enterCropMode = useCallback(() => {
    setRepairEditor((current) => ({ ...current, tool: null }));
    setLocalEditorState((current) => ({ ...current, toolActive: false }));
    setLiquifyState((current) => ({ ...current, active: false }));
    setDodgeBurnState((current) => ({ ...current, active: false }));
    setFreqSepState((current) => ({ ...current, active: false, soloView: "composite" }));
    setWbEyedropperActive(false);
    setDraftFraming(normalizeFraming(recipe.adjustments.framing));
    setZoomMode("fit");
    setCropMode(true);
  }, [recipe.adjustments.framing]);

  const confirmCropMode = useCallback(() => {
    if (draftFraming) {
      commit({
        ...recipe,
        adjustments: {
          ...recipe.adjustments,
          framing: normalizeFraming(draftFraming),
        },
      }, "构图裁切与透视校正");
    }
    setCropMode(false);
    setDraftFraming(null);
  }, [commit, draftFraming, recipe]);

  const cancelCropMode = useCallback(() => {
    setCropMode(false);
    setDraftFraming(null);
  }, []);

  const resetDraftCrop = useCallback(() => {
    setDraftFraming(normalizeFraming(null));
  }, []);

  const handleSampleWhiteBalance = useCallback(async (point: SourcePoint) => {
    if (!previewSource) return;
    setWbEyedropperActive(false);
    try {
      const sample = await sampleWhiteBalance(previewSource, recipe, point, "framed");
      commit({
        ...recipe,
        adjustments: {
          ...recipe.adjustments,
          color: {
            ...recipe.adjustments.color,
            temperature: sample.temperature,
            tint: sample.tint,
          },
        },
      }, "白平衡吸管校准");
      setEditorFeedback(
        `白平衡已校准 · 色温 ${Math.round(sample.temperature * 100)} / 色调 ${Math.round(sample.tint * 100)}`,
      );
    } catch (err) {
      setEditorFeedback(err instanceof Error ? err.message : "白平衡采样失败，请重试。");
    }
  }, [commit, previewSource, recipe]);

  const updateLocalEditorState = useCallback((patch: Partial<LocalEditorState>) => {
    setLocalEditorState((current) => ({ ...current, ...patch }));
  }, []);

  const effectiveGlassMaterial = resolveEffectiveGlassMaterial(glassMaterial, reducedTransparency);

  useEffect(() => {
    applyGlassMaterialToDocument(effectiveGlassMaterial, reducedTransparency);
  }, [effectiveGlassMaterial, reducedTransparency]);

  useEffect(() => {
    if (typeof window === "undefined" || typeof window.matchMedia !== "function") return;
    const mq = window.matchMedia("(prefers-reduced-transparency: reduce)");
    const update = () => setReducedTransparency(mq.matches);
    update();
    if (typeof mq.addEventListener === "function") {
      mq.addEventListener("change", update);
      return () => mq.removeEventListener("change", update);
    }
    return undefined;
  }, []);

  const handleChangeGlassMaterial = useCallback((nextMode: GlassMaterialMode) => {
    setGlassMaterial(nextMode);
    storeGlassMaterial(nextMode);
  }, []);

  const updateRepairEditor = (patch: Partial<RepairEditorState>) => {
    if (patch.tool) {
      setLiquifyState((current) => ({ ...current, active: false }));
      setDodgeBurnState((current) => ({ ...current, active: false }));
      setFreqSepState((current) => ({ ...current, active: false }));
      setWbEyedropperActive(false);
    }
    setRepairEditor((current) => ({ ...current, ...patch }));
  };

  const handleRepairStroke = (stroke: BrushStroke) => {
    const { tool, cloneSource } = repairEditor;
    const adjustments = recipe.adjustments;
    if (tool === "skin" || tool === "hairline" || tool === "protect") {
      const current = adjustments.mask_corrections[tool] ?? [];
      if (current.length >= 64) return;
      const mask_corrections = { ...adjustments.mask_corrections, [tool]: [...current, stroke] };
      const label = tool === "protect"
        ? (stroke.mode === "erase" ? "擦除护痣保护区" : "涂抹护痣保护区")
        : (stroke.mode === "erase" ? "擦除人像蒙版" : "增加人像蒙版");
      commit({ ...recipe, adjustments: { ...adjustments, mask_corrections } }, label, false);
    } else if (tool === "heal" || tool === "clone") {
      if (adjustments.repairs.length >= 64 || (tool === "clone" && !cloneSource)) return;
      const { size, feather, flow, points } = stroke;
      const repairs = [...adjustments.repairs, {
        kind: tool,
        size,
        feather,
        flow,
        points,
        source: tool === "clone" ? cloneSource : null,
        engine: tool === "heal" ? (repairEditor.healEngine ?? "auto") : undefined,
      }];
      commit({ ...recipe, adjustments: { ...adjustments, repairs } }, tool === "heal" ? "Heal stroke" : "Clone stroke", false);
    }
  };

  const undoRepairStroke = () => {
    const { tool } = repairEditor;
    if (!tool) return;
    const adjustments = recipe.adjustments;
    if (tool === "skin" || tool === "hairline" || tool === "protect") {
      const current = adjustments.mask_corrections[tool] ?? [];
      if (!current.length) return;
      const mask_corrections = { ...adjustments.mask_corrections, [tool]: current.slice(0, -1) };
      commit({ ...recipe, adjustments: { ...adjustments, mask_corrections } }, "撤销上一笔蒙版", false);
      return;
    }
    const lastIdx = [...adjustments.repairs].map((s) => s.kind).lastIndexOf(tool);
    if (lastIdx < 0) return;
    const repairs = [...adjustments.repairs.slice(0, lastIdx), ...adjustments.repairs.slice(lastIdx + 1)];
    commit({ ...recipe, adjustments: { ...adjustments, repairs } }, "撤销上一笔修复", false);
  };

  const clearRepairStrokes = () => {
    const { tool } = repairEditor;
    if (!tool) return;
    const adjustments = recipe.adjustments;
    const cleared = tool === "skin" || tool === "hairline" || tool === "protect"
      ? { ...adjustments, mask_corrections: { ...adjustments.mask_corrections, [tool]: [] } }
      : { ...adjustments, repairs: adjustments.repairs.filter((stroke) => stroke.kind !== tool) };
    commit({ ...recipe, adjustments: cleared }, "Clear repair strokes", false);
  };

  const selectPreset = (name: string) => {
    const selected = presets.find((preset) => preset.name === name);
    if (selected) changeRecipe(fromPreset(selected), `预设：${localizePresetName(selected.name, selected.display_name)}`);
  };

  const focusPhoto = (path: string) => {
    if (path === previewSource) return;
    setPreviewPath(path);
    discardPreview();
  };

  const selectPhoto = (path: string, modifiers: SelectionModifiers) => {
    if (!modifiers.ctrlKey && !modifiers.metaKey && !modifiers.shiftKey) {
      setSelection(null);
      focusPhoto(path);
    } else {
      setSelection((current) => changePhotoSelection(current, previewSource, path, visiblePaths, modifiers));
    }
  };

  const changeFilter = (filter: CullFilter) => {
    setCullFilter(filter);
    setSelection(null);
  };

  const editPhoto = (path: string) => {
    setSelection(null);
    focusPhoto(path);
    setMode("edit");
  };

  const handleInspect = useCallback(async (folder: string, includeSubfolders: boolean) => {
    const path = cleanFolderPath(folder);
    if (!path) return;
    const requestId = ++inspectionVersion.current;
    activeInspection.current = requestId;
    setInspecting(true);
    setEditorFeedback(null);
    try {
      const res = await inspectFolder(path, includeSubfolders);
      if (requestId !== inspectionVersion.current) return;
      if (!res.exists) {
        setEditorFeedback("找不到照片文件夹，请检查路径。");
        return;
      }
      setInputDir(res.folder);
      setRecursive(includeSubfolders);
      setImportScope("folder");
      setImportedPaths([]);
      restoredSnapshotScopeRef.current = false;
      setInspection(res);
      setCullFilter("all");
      cullAbortRef.current?.abort();
      setCullReport(null);
      setAiUndoSnapshot(null);
      setManualOverrides(EMPTY_MANUAL_OVERRIDES);
      setSelection(null);
      setSyncScope(null);
      const preserveRestored = restoredPreviewPending.current;
      restoredPreviewPending.current = false;
      setPreviewPath((current) => selectInspectedPreview(
        current, res.images.map((image) => image.path), preserveRestored,
      ));
      discardPreview();
    } catch (err) {
      if (requestId === inspectionVersion.current) {
        setEditorFeedback(err instanceof Error ? err.message : "无法载入照片文件夹。");
      }
    } finally {
      if (activeInspection.current === requestId) setInspecting(false);
    }
  }, [discardPreview]);

  const handleInspectPaths = useCallback(async (rawPaths: string[], options?: { restoring?: boolean }) => {
    const cleaned = Array.from(new Set(rawPaths.map((p) => cleanFolderPath(p)).filter(Boolean)));
    if (!cleaned.length) return;
    const requestId = ++inspectionVersion.current;
    activeInspection.current = requestId;
    setInspecting(true);
    setEditorFeedback(null);
    try {
      const res = await inspectPaths(cleaned, false);
      if (requestId !== inspectionVersion.current) return;
      if (!res.images.length) {
        setEditorFeedback("未在传入路径中找到受支持的人像照片。");
        return;
      }
      setInputDir(res.folder);
      setRecursive(false);
      setImportScope("paths");
      setImportedPaths(cleaned);
      restoredSnapshotScopeRef.current = false;
      setInspection(res);
      setCullFilter("all");
      cullAbortRef.current?.abort();
      setCullReport(null);
      setAiUndoSnapshot(null);
      setManualOverrides(EMPTY_MANUAL_OVERRIDES);
      setSelection(null);
      setSyncScope(null);
      const preserveRestored = Boolean(options?.restoring) && restoredPreviewPending.current;
      restoredPreviewPending.current = false;
      setPreviewPath((current) => selectInspectedPreview(
        current, res.images.map((image) => image.path), preserveRestored,
      ));
      discardPreview();
      if (!options?.restoring && res.images.length <= 2) {
        setMode("edit");
      }
    } catch (err) {
      if (requestId === inspectionVersion.current) {
        setEditorFeedback(err instanceof Error ? err.message : "无法载入所选照片或文件夹。");
      }
    } finally {
      if (activeInspection.current === requestId) setInspecting(false);
    }
  }, [discardPreview]);

  useEffect(() => {
    if (!isTauri()) return;
    let active = true;
    let unlisten: (() => void) | undefined;
    void import("@tauri-apps/api/webview")
      .then(async ({ getCurrentWebview }) => {
        if (!active) return;
        unlisten = await getCurrentWebview().onDragDropEvent((event) => {
          if (!active) return;
          if (event.payload.type === "enter" || event.payload.type === "over") {
            setDraggingWindow(true);
          } else if (event.payload.type === "leave") {
            setDraggingWindow(false);
          } else if (event.payload.type === "drop") {
            setDraggingWindow(false);
            if (event.payload.paths.length) {
              void handleInspectPaths(event.payload.paths);
            }
          }
        });
      })
      .catch(() => {
        // Ignore in non-Tauri web runtime
      });
    return () => {
      active = false;
      unlisten?.();
    };
  }, [handleInspectPaths]);

  const restoredInputDir = useRef(false);
  const restoredPreviewPending = useRef(Boolean(initialWorkspace?.preview_path));
  useEffect(() => {
    if (restoredInputDir.current) return;
    const action = resolveWorkspaceRestoreAction(initialWorkspace);
    if (action.kind === "none") return;
    restoredInputDir.current = true;
    if (action.kind === "paths") {
      void handleInspectPaths(action.paths, { restoring: true });
    } else {
      void handleInspect(action.folder, false);
    }
  }, [handleInspect, handleInspectPaths, initialWorkspace]);

  useEffect(() => {
    setFaceRegions([]);
    setFaceDiagnostics([]);
    setBodyFaceIndices([]);
    setSelectedFace(null);
  }, [previewSource]);

  const previousPreviewSource = useRef(previewSource);
  useEffect(() => {
    if (previousPreviewSource.current === previewSource) return;
    previousPreviewSource.current = previewSource;
    setLocalEditorState((current) => ({ ...current, layerId: null, toolActive: false }));
    setRepairEditor((current) => ({ ...current, cloneSource: null }));
    if (!histories[previewSource || "__workspace__"] &&
      (recipe.adjustments.local_adjustments.length > 0 || hasManualEdits(recipe.adjustments))) {
      commit({
        ...recipe,
        adjustments: withoutManualEdits({ ...recipe.adjustments, local_adjustments: [] }),
      }, "Start image with clean local edits");
    }
  }, [commit, histories, previewSource, recipe]);


  const handleCull = useCallback((path: string, patch: CullingPatch) => {
    setCulling((current) => updateCulling(current, path, patch));
  }, []);

  const handleRunAiCull = useCallback(async () => {
    if (!images?.length || aiAnalyzing) return;
    cullAbortRef.current?.abort();
    const controller = new AbortController();
    cullAbortRef.current = controller;
    const requestInspectionVersion = inspectionVersion.current;
    setAiAnalyzing(true);
    setAiProgress({ completed: 0, total: images.length, currentFile: images[0]?.filename ?? null });
    setEditorFeedback(null);
    try {
      const report = await analyzeCulling({
        ...resolveCullAnalyzeTarget({
          importScope,
          inspectionFolder: inspection?.folder,
          inputDir,
          recursive,
          paths: images.map((img) => img.path),
          constrainToPaths: restoredSnapshotScopeRef.current,
        }),
        signal: controller.signal,
        onProgress: (progress) => setAiProgress(progress),
      });
      if (controller.signal.aborted || requestInspectionVersion !== inspectionVersion.current) return;
      setCullReport(report);
      setManualOverrides(EMPTY_MANUAL_OVERRIDES);
      setLibraryViewMode((currentMode) => (currentMode === "grid" ? "burst" : currentMode));
      const bestChampion = report.photos.find((item) => item.burst_role === "recommended_best");
      if ((!previewSource || !report.photos.some((p) => p.path === previewSource)) && bestChampion) {
        setPreviewPath(bestChampion.path);
      }
      setEditorFeedback(
        `AI 智能选片完成：共 ${report.summary.total_photos} 张分 ${report.summary.burst_groups} 组`
        + `，建议留片 ${report.summary.recommended_keep} 张`
        + (report.summary.closed_eye_count ? `，检出 ${report.summary.closed_eye_count} 张闭眼` : "")
        + (report.summary.blurry_count ? `，检出 ${report.summary.blurry_count} 张跑焦` : ""),
      );
    } catch (error) {
      if (controller.signal.aborted || requestInspectionVersion !== inspectionVersion.current) return;
      setEditorFeedback(`AI 智能选片失败：${error instanceof Error ? error.message : "请确认后端在线"}`);
    } finally {
      if (cullAbortRef.current === controller) {
        setAiAnalyzing(false);
        setAiProgress(null);
      }
    }
  }, [aiAnalyzing, images, importScope, inputDir, inspection?.folder, previewSource, recursive]);

  const handleApplyAiStrategy = useCallback(async () => {
    const currentImagePaths = new Set((images ?? []).map((img) => img.path));
    const activeAnalyses = Object.values(aiByPath).filter(
      (p) => currentImagePaths.has(p.path) && (p.manual_best || !dismissedAiPaths.has(p.path)),
    );
    if (!activeAnalyses.length) {
      setEditorFeedback("当前没有可应用 AI 策略的照片（已取消 AI 推荐标签的照片将保持人工判断）。");
      return;
    }
    const requestInspectionVersion = inspectionVersion.current;
    const paths = activeAnalyses.map((p) => p.path);
    const currentSnapshots = toCullingDecisionSnapshots(cullingRef.current, paths);
    try {
      const applied = await applyCullingStrategy({
        analyses: activeAnalyses,
        strategy: aiStrategy,
        currentCulling: currentSnapshots,
        scoreThreshold: aiStrategy === "keep_above_score" ? 80 : 75,
        overwriteManual: false,
      });
      if (requestInspectionVersion !== inspectionVersion.current) {
        return;
      }
      const reconciled = reconcilePendingAiDecisions(
        cullingRef.current,
        currentSnapshots,
        applied.updated,
        applied.previous_snapshot,
      );
      setAiUndoSnapshot((current) => mergeUndoSnapshot(current, reconciled.safePrevious));
      const safeEntries = Object.values(reconciled.safeUpdates);
      if (safeEntries.length === 0) {
        setEditorFeedback(
          reconciled.skippedConcurrentCount > 0
            ? "检测到您在采纳期间已手工修改相关照片，已完整保留您的最新标记。"
            : "当前所有可应用照片均已有标记，未覆盖现有结果（保留原“撤销 AI 标记”记录）。",
        );
        return;
      }
      setCulling((current) => {
        const inner = reconcilePendingAiDecisions(
          current,
          currentSnapshots,
          reconciled.safeUpdates,
          reconciled.safePrevious,
        );
        return applyAiDecisions(current, inner.safeUpdates);
      });
      const safeKept = safeEntries.filter((item) => item.flag === "keep").length;
      const safeRejected = safeEntries.filter((item) => item.flag === "reject").length;
      setEditorFeedback(
        `已采纳 AI 策略：保留 ${safeKept} 张 · 淘汰 ${safeRejected} 张（已自动保留您的手工标记，可点击“撤销 AI 标记”还原）`,
      );
    } catch (error) {
      setEditorFeedback(`采纳 AI 选片建议失败：${error instanceof Error ? error.message : "请重试"}`);
    }
  }, [aiByPath, aiStrategy, dismissedAiPaths, images]);

  const handleSetManualBest = useCallback((groupId: string, path: string) => {
    setManualOverrides((cur) => {
      const nextDismissed = { ...cur.dismissedAiPaths };
      delete nextDismissed[path];
      return {
        ...cur,
        dismissedAiPaths: nextDismissed,
        forcedBestByGroup: { ...cur.forcedBestByGroup, [groupId]: path },
      };
    });
    const name = path.split(/[\\/]/).pop() ?? path;
    setEditorFeedback(`已手工将 ${name} 设为组内最佳。`);
  }, []);

  const handleDismissAi = useCallback((path: string) => {
    setManualOverrides((cur) => ({
      ...cur,
      dismissedAiPaths: { ...cur.dismissedAiPaths, [path]: true },
    }));
    const name = path.split(/[\\/]/).pop() ?? path;
    setEditorFeedback(`已取消 ${name} 的 AI 推荐及警告标签。`);
  }, []);

  const handleRestoreAi = useCallback((path: string) => {
    setManualOverrides((cur) => {
      const next = { ...cur.dismissedAiPaths };
      delete next[path];
      return { ...cur, dismissedAiPaths: next };
    });
  }, []);

  const handleMergeSelectedToBurst = useCallback(() => {
    if (!images?.length || selectedPaths.size < 2) return;
    const nextGroups = mergePathsIntoBurstGroup(images, effectiveGroups, aiByPath, selectedPaths);
    setManualOverrides((cur) => ({ ...cur, customGroups: nextGroups }));
    setLibraryViewMode("burst");
    setEditorFeedback(`已将所选 ${selectedPaths.size} 张照片手工合并为连拍组。`);
  }, [aiByPath, effectiveGroups, images, selectedPaths]);

  const handleSplitFromBurst = useCallback((path: string) => {
    if (!images?.length) return;
    const nextGroups = splitPathFromBurstGroup(images, effectiveGroups, aiByPath, path);
    setManualOverrides((cur) => ({ ...cur, customGroups: nextGroups }));
    const name = path.split(/[\\/]/).pop() ?? path;
    setEditorFeedback(`已将 ${name} 从连拍组拆分为独立照片。`);
  }, [aiByPath, effectiveGroups, images]);

  const handleResetManualGroups = useCallback(() => {
    setManualOverrides((cur) => ({ ...cur, customGroups: null, forcedBestByGroup: {} }));
    setEditorFeedback("已重置手工拆合，恢复 AI 自动连拍分组。");
  }, []);

  const handleUndoAiApply = useCallback(() => {
    if (!aiUndoSnapshot) return;
    setCulling((current) => restoreCullingSnapshot(current, aiUndoSnapshot));
    setAiUndoSnapshot(null);
    setEditorFeedback("已撤销 AI 批量选片标记，恢复至采纳前状态。");
  }, [aiUndoSnapshot]);

  const handleSendKeptToEdit = useCallback(() => {
    const keptImages = (images ?? []).filter((img) => getCulling(culling, img.path).flag === "keep");
    if (!keptImages.length) {
      setEditorFeedback("请先标记至少 1 张留片（按 P 键或一键采纳 AI 建议）。");
      return;
    }
    setCullFilter("keep");
    setSelection(null);
    const target = keptImages.find((img) => img.path === previewSource) ?? keptImages[0];
    focusPhoto(target.path);
    setMode("edit");
    setEditorFeedback(`已将 ${keptImages.length} 张留片送入精修台胶片带。`);
  }, [culling, focusPhoto, images, previewSource]);

  useEffect(() => {
    try {
      storeCulling(culling);
    } catch {
      if (!cullingPersistenceErrorShown.current) {
        cullingPersistenceErrorShown.current = true;
        setEditorFeedback("Culling decisions could not be saved. Keep this window open and free some browser storage.");
      }
    }
  }, [culling]);

  useEffect(() => {
    if (workspaceError) return;
    let active = true;
    void saveWorkbench({
      version: 1,
      input_dir: inputDir,
      output_dir: outputDir,
      compute_mode: computeMode,
      preview_path: previewSource,
      import_scope: importScope,
      ...(importScope === "paths" && importedPaths.length ? { imported_paths: importedPaths } : {}),
      active_recipe: recipe,
      histories,
      last_sync: lastSync ?? undefined,
    }).then((saved) => {
      if (active && saved.trimmed && !persistenceTrimShown.current) {
        persistenceTrimShown.current = true;
        setEditorFeedback("本地存储空间不足。部分较旧的修图记录已从保存范围中移除。");
      }
    }).catch((error) => {
      if (active && !persistenceErrorShown.current) {
        persistenceErrorShown.current = true;
        setEditorFeedback(`无法保存本机修图记录。 ${error instanceof Error ? error.message : String(error)}`);
      }
    });
    return () => { active = false; };
  }, [computeMode, histories, importScope, importedPaths, inputDir, lastSync, outputDir, previewSource, recipe, workspaceError]);

  useEffect(() => {
    if (syncNotice) setEditorFeedback(syncNotice.text);
  }, [syncNotice]);

  useEffect(() => {
    const handleKeyDown = (event: KeyboardEvent) => {
      const target = event.target;
      const inAssistant = target instanceof HTMLElement && !!target.closest("#workbench-assistant");
      const key = event.key.toLowerCase();

      if ((event.ctrlKey || event.metaKey) && !event.altKey && !syncScope && !shortcutsOpen) {
        if (target instanceof HTMLElement && (target.isContentEditable ||
          ["INPUT", "TEXTAREA", "SELECT"].includes(target.tagName))) return;
        if (inAssistant) return;
        if (key === "a" && !event.shiftKey && mode !== "delivery" && visiblePaths.length) {
          event.preventDefault();
          setSelection({ paths: visiblePaths, anchor: previewSource || visiblePaths[0] });
          return;
        } else if (key === "c" && event.shiftKey && previewSource && mode !== "delivery") {
          event.preventDefault();
          copiedRecipeRef.current = structuredClone({
            ...recipe,
            adjustments: withoutManualEdits(recipe.adjustments),
          });
          setEditorFeedback("已复制当前照片精修参数（不含单图笔刷，按 Ctrl+Shift+V 粘贴到其他照片）。");
          return;
        } else if (key === "v" && event.shiftKey && previewSource && mode !== "delivery") {
          event.preventDefault();
          if (!copiedRecipeRef.current) {
            setEditorFeedback("尚未复制精修参数，请先按 Ctrl+Shift+C 复制。");
            return;
          }
          const childSafePresets = new Set(presets.filter((preset) => preset.child_safe).map((preset) => preset.name));
          const pasted = syncRecipeFields(
            recipe,
            copiedRecipeRef.current,
            ["presetBase", "skinAndWhitening", "wrinklesAndDetails", "reshape", "colorAndRegions"],
            undefined,
            { childSafePresets },
          );
          if (pasted !== recipe) {
            commit(pasted, "粘贴精修参数", false);
          }
          setEditorFeedback("已将复制的精修参数粘贴到当前照片。");
          return;
        } else if (key === "z" && !event.shiftKey && canUndo) {
          event.preventDefault();
          undo();
          return;
        } else if ((key === "y" || (key === "z" && event.shiftKey)) && canRedo) {
          event.preventDefault();
          redo();
          return;
        }
      }

      if (inAssistant) return;
      const ctx = extractShortcutContext(target, Boolean(syncScope || shortcutsOpen), mode);
      if (mode === "library") {
        const libAction = resolveLibraryKeyDown(event, ctx);
        if (!libAction) return;
        switch (libAction.type) {
          case "toggle_shortcuts_help":
            event.preventDefault();
            setShortcutsOpen((open) => !open);
            break;
          case "flag": {
            const targetPath = resolveVisibleLibraryTarget(previewSource, visiblePaths);
            if (!targetPath) return;
            event.preventDefault();
            const cur = getCulling(culling, targetPath);
            const nextFlag = cur.flag === libAction.flag && libAction.flag !== "none" ? "none" : libAction.flag;
            handleCull(targetPath, { flag: nextFlag });
            break;
          }
          case "rating": {
            const targetPath = resolveVisibleLibraryTarget(previewSource, visiblePaths);
            if (!targetPath) return;
            event.preventDefault();
            const cur = getCulling(culling, targetPath);
            handleCull(targetPath, { rating: cur.rating === libAction.rating ? 0 : libAction.rating });
            break;
          }
          case "color_label": {
            const targetPath = resolveVisibleLibraryTarget(previewSource, visiblePaths);
            if (!targetPath) return;
            event.preventDefault();
            const cur = getCulling(culling, targetPath);
            handleCull(targetPath, {
              color_label: cur.color_label === libAction.colorLabel ? "none" : libAction.colorLabel,
            });
            break;
          }
          case "navigate": {
            if (!visiblePaths.length) return;
            event.preventDefault();
            const idx = visiblePaths.indexOf(previewSource);
            const nextIdx = idx < 0
              ? 0
              : (idx + libAction.delta + visiblePaths.length) % visiblePaths.length;
            const nextPath = visiblePaths[nextIdx];
            if (nextPath && nextPath !== previewSource) {
              setSelection(null);
              setPreviewPath(nextPath);
            }
            break;
          }
        }
        return;
      }

      const action = resolveEditorKeyDown(event, ctx);
      if (!action) return;
      switch (action.type) {
        case "toggle_shortcuts_help":
          event.preventDefault();
          setShortcutsOpen((open) => !open);
          break;
        case "hold_before_start":
          event.preventDefault();
          setHoldingBefore(true);
          break;
        case "hold_pan_start":
          event.preventDefault();
          setPanKeyActive(true);
          break;
        case "zoom":
          event.preventDefault();
          setZoomMode(action.mode);
          break;
        case "toggle_clipping_warning":
          event.preventDefault();
          setClippingWarning((enabled) => !enabled);
          break;
        case "tool":
          event.preventDefault();
          if (action.tool === "crop") {
            if (cropMode) confirmCropMode();
            else enterCropMode();
          } else if (action.tool === "liquify") {
            setCropMode(false);
            setDraftFraming(null);
            setWbEyedropperActive(false);
            setDodgeBurnState((current) => ({ ...current, active: false }));
            setFreqSepState((current) => ({ ...current, active: false }));
            setRepairEditor((current) => ({ ...current, tool: null }));
            setLocalEditorState((current) => ({ ...current, toolActive: false }));
            setLiquifyState((current) => ({ ...current, active: !current.active }));
          } else if (action.tool === "frequency_separation") {
            setCropMode(false);
            setDraftFraming(null);
            setWbEyedropperActive(false);
            setLiquifyState((current) => ({ ...current, active: false }));
            setDodgeBurnState((current) => ({ ...current, active: false }));
            setRepairEditor((current) => ({ ...current, tool: null }));
            setLocalEditorState((current) => ({ ...current, toolActive: false }));
            setFreqSepState((current) => ({
              ...current,
              active: !current.active,
              ...(current.active ? { soloView: "composite" as FreqSepSoloView } : {}),
            }));
            setBrushFocusRequest((n) => n + 1);
          } else if (action.tool === "eyedropper") {
            setCropMode(false);
            setDraftFraming(null);
            setLiquifyState((current) => ({ ...current, active: false }));
            setDodgeBurnState((current) => ({ ...current, active: false }));
            setFreqSepState((current) => ({ ...current, active: false }));
            setRepairEditor((current) => ({ ...current, tool: null }));
            setLocalEditorState((current) => ({ ...current, toolActive: false }));
            setWbEyedropperActive((active) => !active);
          }
          break;
        case "brush_size":
          event.preventDefault();
          if (liquifyState.active) {
            setLiquifyState((current) => ({
              ...current,
              radius: Math.round(Math.max(0.008, Math.min(0.28, current.radius + action.delta * 0.01)) * 1000) / 1000,
            }));
          } else if (dodgeBurnState.active) {
            setDodgeBurnState((current) => ({
              ...current,
              radius: Math.round(Math.max(0.004, Math.min(0.28, current.radius + action.delta * 0.008)) * 1000) / 1000,
            }));
          } else if (freqSepState.active) {
            setFreqSepState((current) => {
              const maxR = current.tool === "high_clone" || current.tool === "high_heal" ? 0.25 : 0.30;
              const stepR = current.tool === "high_clone" || current.tool === "high_heal" ? 0.004 : 0.008;
              return {
                ...current,
                radius: Math.round(Math.max(0.004, Math.min(maxR, current.radius + action.delta * stepR)) * 1000) / 1000,
              };
            });
          } else if (repairEditor.tool) {
            setRepairEditor((current) => ({
              ...current,
              brush: {
                ...current.brush,
                size: Math.round(Math.max(0.005, Math.min(0.35, current.brush.size + action.delta * 0.005)) * 1000) / 1000,
              },
            }));
          } else if (localEditorState.toolActive) {
            setLocalEditorState((current) => ({
              ...current,
              brush: {
                ...current.brush,
                size: Math.round(Math.max(0.005, Math.min(0.35, current.brush.size + action.delta * 0.01)) * 1000) / 1000,
              },
            }));
          }
          break;
        case "cancel_active_tool":
          if (cropMode) {
            event.preventDefault();
            cancelCropMode();
          } else if (liquifyState.active) {
            event.preventDefault();
            setLiquifyState((current) => ({ ...current, active: false }));
          } else if (dodgeBurnState.active) {
            event.preventDefault();
            setDodgeBurnState((current) => ({ ...current, active: false }));
          } else if (freqSepState.active || freqSepState.soloView !== "composite") {
            event.preventDefault();
            setFreqSepState((current) => ({ ...current, active: false, soloView: "composite" }));
          } else if (wbEyedropperActive) {
            event.preventDefault();
            setWbEyedropperActive(false);
          } else if (repairEditor.tool || localEditorState.toolActive) {
            event.preventDefault();
            setRepairEditor((current) => ({ ...current, tool: null }));
            setLocalEditorState((current) => ({ ...current, toolActive: false, brushRefine: false, colorRangePicker: false }));
          }
          break;
        case "confirm_active_tool":
          if (cropMode) {
            event.preventDefault();
            confirmCropMode();
          }
          break;
        case "navigate": {
          if (visiblePaths.length <= 1) return;
          event.preventDefault();
          const idx = visiblePaths.indexOf(previewSource);
          const nextIdx = idx < 0
            ? 0
            : (idx + action.delta + visiblePaths.length) % visiblePaths.length;
          const nextPath = visiblePaths[nextIdx];
          if (nextPath && nextPath !== previewSource) {
            setSelection(null);
            setPreviewPath(nextPath);
            discardPreview();
          }
          break;
        }
      }
    };

    const handleKeyUp = (event: KeyboardEvent) => {
      if (event.key === "\\" || event.code === "Backslash") setHoldingBefore(false);
      if (event.code === "Space") setPanKeyActive(false);
    };

    const handleWindowBlur = () => {
      setHoldingBefore(false);
      setPanKeyActive(false);
    };

    window.addEventListener("keydown", handleKeyDown);
    window.addEventListener("keyup", handleKeyUp);
    window.addEventListener("blur", handleWindowBlur);
    return () => {
      window.removeEventListener("keydown", handleKeyDown);
      window.removeEventListener("keyup", handleKeyUp);
      window.removeEventListener("blur", handleWindowBlur);
    };
  }, [cancelCropMode, canRedo, canUndo, commit, confirmCropMode, cropMode, culling, discardPreview, dodgeBurnState.active, enterCropMode, freqSepState.active, freqSepState.soloView, handleCull, liquifyState.active, localEditorState.toolActive, mode, presets, previewSource, recipe, redo, repairEditor.tool, shortcutsOpen, syncScope, undo, visiblePaths, wbEyedropperActive]);

  const effectivePreviewRecipe = useMemo(() => {
    if (!cropMode || !draftFraming) return recipe;
    return {
      ...recipe,
      adjustments: {
        ...recipe.adjustments,
        framing: {
          ...draftFraming,
          aspect_ratio: "free" as const,
          crop_box: null,
        },
      },
    };
  }, [cropMode, draftFraming, recipe]);

  const activeFreqSepView: FreqSepSoloView = cropMode ? "composite" : freqSepState.soloView;
  const renderKey = useMemo(
    () => (
      cropMode
        ? JSON.stringify([recipeRenderKey(effectivePreviewRecipe), "untrimmed"])
        : activeFreqSepView !== "composite"
          ? JSON.stringify([recipeRenderKey(recipe), `fs_${activeFreqSepView}`])
          : recipeRenderKey(recipe)
    ),
    [activeFreqSepView, cropMode, effectivePreviewRecipe, recipe],
  );
  const manualKey = useMemo(
    () => JSON.stringify([manualRenderKey(recipe), activeFreqSepView]),
    [activeFreqSepView, recipe],
  );
  const maskTarget = maskForTool(repairEditor.tool);
  const activeLocalLayer = useMemo(
    () => recipe.adjustments.local_adjustments.find((layer) => layer.id === localEditorState.layerId),
    [localEditorState.layerId, recipe.adjustments.local_adjustments],
  );
  const localMaskTargetId = useMemo(() => {
    if (!localEditorState.toolActive || !localEditorState.showMask || !activeLocalLayer) return undefined;
    const isCompositeOrSemantic =
      (activeLocalLayer.mask_type && activeLocalLayer.mask_type !== "brush") ||
      (activeLocalLayer.range_mask && activeLocalLayer.range_mask.mode !== "none");
    return isCompositeOrSemantic ? activeLocalLayer.id : undefined;
  }, [activeLocalLayer, localEditorState.showMask, localEditorState.toolActive]);
  const requestKey = useMemo(() => JSON.stringify([previewSource, renderKey, maskTarget, localMaskTargetId]),
    [localMaskTargetId, maskTarget, previewSource, renderKey]);
  const rendered = renderedPreview.current;
  const activePreview = rendered?.path === previewSource ? editPreview : null;
  const activeFitPreview = rendered?.path === previewSource ? fitPreview : null;
  const maskPending = isPreviewMaskPending(maskTarget, activePreview, activeFitPreview);
  const localMaskPending = Boolean(
    localMaskTargetId &&
    (activeFitPreview?.local_mask_layer_id !== localMaskTargetId || !activeFitPreview?.local_mask),
  );
  const previewCurrent = !!activePreview && rendered?.key === renderKey && !maskPending && !localMaskPending;
  const brushPending = !!activePreview && (rendered?.manualKey !== manualKey || maskPending || localMaskPending);
  const stagedPreview = agentPreview?.baseRecipe === recipe ? agentPreview : null;
  const previewReady = previewCurrent && !previewBusy && !stagedPreview;

  const handlePreview = useCallback(async () => {
    if (!previewSource) return;
    previewAbortRef.current?.abort();
    roiAbortRef.current?.abort();
    const controller = new AbortController();
    previewAbortRef.current = controller;
    const requestId = ++previewVersion.current;
    requestedPreview.current = requestKey;
    setPreviewBusy(true);
    setAgentPreview(null);
    setPreviewError(null);
    try {
      const preview = await previewEdits(previewSource, effectivePreviewRecipe, {
        portraitMask: maskTarget,
        localMaskLayerId: localMaskTargetId,
        untrimmedFraming: cropMode,
        freqSepView: activeFreqSepView,
        signal: controller.signal,
      });
      if (requestId === previewVersion.current) {
        renderedPreview.current = {
          path: previewSource, key: renderKey, manualKey, framing: effectivePreviewRecipe.adjustments.framing,
        };
        setFitPreview(preview);
        setEditPreview(preview);
        setFaceRegions(preview.face_regions);
        setFaceDiagnostics(preview.face_diagnostics ?? []);
        setBodyFaceIndices(preview.body_face_indices ?? []);
        setSelectedFace((current) => current !== null &&
          preview.face_regions.some((region) => region.face_index === current) ? current : null);
      }
    } catch (err) {
      if (err instanceof Error && err.name === "AbortError") return;
      if (requestId === previewVersion.current) {
        setPreviewError(err instanceof Error ? err.message : "无法生成预览。");
      }
    } finally {
      if (previewAbortRef.current === controller) previewAbortRef.current = null;
      if (requestId === previewVersion.current) setPreviewBusy(false);
    }
  }, [activeFreqSepView, cropMode, effectivePreviewRecipe, localMaskTargetId, manualKey, maskTarget, previewSource, renderKey, requestKey]);

  const handleRequestRoi = useCallback((cropRect: PreviewCropRect) => {
    if (cropMode || mode !== "edit" || !previewSource || !health || healthError || stagedPreview) return;
    roiAbortRef.current?.abort();
    const controller = new AbortController();
    roiAbortRef.current = controller;
    const expectedVersion = previewVersion.current;
    setPreviewBusy(true);
    setPreviewError(null);
    void previewEdits(previewSource, recipe, {
      portraitMask: maskTarget,
      cropRect,
      fullResolutionRoi: true,
      freqSepView: activeFreqSepView,
      signal: controller.signal,
    })
      .then((roiPreview) => {
        if (expectedVersion === previewVersion.current) {
          setEditPreview((current) => mergeRoiPreviewMetadata(current, roiPreview));
          setFaceRegions(roiPreview.face_regions);
          setFaceDiagnostics(roiPreview.face_diagnostics ?? []);
          setBodyFaceIndices(roiPreview.body_face_indices ?? []);
        }
      })
      .catch((err) => {
        if (err instanceof Error && err.name === "AbortError") return;
        if (expectedVersion === previewVersion.current) {
          setPreviewError(err instanceof Error ? err.message : "无法生成 1:1 高清局部预览。");
        }
      })
      .finally(() => {
        if (roiAbortRef.current === controller) roiAbortRef.current = null;
        if (expectedVersion === previewVersion.current) setPreviewBusy(false);
      });
  }, [activeFreqSepView, cropMode, health, healthError, maskTarget, mode, previewSource, recipe, stagedPreview]);

  useEffect(() => {
    const forceFramingRefresh = cropMode || !!rendered?.key?.includes('"untrimmed"');
    if (mode !== "edit" || !health || healthError || !previewSource || stagedPreview ||
      previewCurrent || (!livePreview && !brushPending && !forceFramingRefresh)) return;
    const timer = window.setTimeout(() => {
      if (requestedPreview.current !== requestKey) void handlePreview();
    }, cropMode ? 110 : brushPending ? 70 : 160);
    return () => window.clearTimeout(timer);
  }, [brushPending, cropMode, handlePreview, health, healthError, livePreview, mode,
    previewCurrent, previewSource, rendered, requestKey, stagedPreview]);

  useEffect(() => {
    if (mode !== "edit" || !health || healthError || !previewSource || !previewCurrent || previewBusy) return;
    if (precomputedPathsRef.current.has(previewSource)) return;
    const targetPath = previewSource;
    const timer = window.setTimeout(() => {
      if (precomputedPathsRef.current.size >= 64) {
        precomputedPathsRef.current.clear();
      }
      precomputedPathsRef.current.add(targetPath);
      void precomputeEditMaps(targetPath).catch(() => {
        precomputedPathsRef.current.delete(targetPath);
      });
    }, 300);
    return () => window.clearTimeout(timer);
  }, [health, healthError, mode, previewBusy, previewCurrent, previewSource]);

  useEffect(() => {
    if (mode !== "edit" || !health || healthError || !previewSource) {
      thumbAbortRef.current?.abort();
      setPresetThumbsLoading(false);
      return;
    }
    if (presetThumbsByPath[previewSource]) {
      setPresetThumbsLoading(false);
      return;
    }
    if (!previewCurrent || previewBusy) return;

    thumbAbortRef.current?.abort();
    const controller = new AbortController();
    thumbAbortRef.current = controller;
    setPresetThumbsLoading(true);
    const targetPath = previewSource;
    const timer = window.setTimeout(() => {
      void fetchPresetThumbnails(targetPath, { maxEdge: 180, signal: controller.signal })
        .then((res) => {
          if (controller.signal.aborted) return;
          setPresetThumbsByPath((prev) => {
            const entries = Object.entries(prev).slice(-15);
            return { ...Object.fromEntries(entries), [targetPath]: res.thumbnails };
          });
        })
        .catch(() => {
          // Fallback gradient swatches stay displayed if thumbnail generation fails or aborts.
        })
        .finally(() => {
          if (thumbAbortRef.current === controller) {
            thumbAbortRef.current = null;
            setPresetThumbsLoading(false);
          }
        });
    }, 60);
    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [health, healthError, mode, presetThumbsByPath, previewBusy, previewCurrent, previewSource]);

  const prepareAgentEdit = useCallback(async (proposal: AgentEditProposal) => {
    if (proposal.sourcePath !== previewSource) {
      throw new Error("The selected photo changed before the AI preview started. Request the edit again.");
    }
    const requestId = ++previewVersion.current;
    setMode("edit");
    setPreviewBusy(true);
    setAgentPreview(null);
    setShowClothingMask(false);
    setEditorFeedback(null);
    try {
      const preview = await previewEdits(proposal.sourcePath, proposal.recipe);
      if (requestId !== previewVersion.current) {
        throw new Error("This AI preview was superseded by a newer workspace change.");
      }
      renderedPreview.current = {
        path: proposal.sourcePath, key: recipeRenderKey(proposal.recipe),
        manualKey: manualRenderKey(proposal.recipe), framing: proposal.recipe.adjustments.framing,
      };
      setEditPreview(preview);
      setFitPreview(preview);
      setAgentPreview({ id: proposal.id, baseRecipe: recipe, preview });
      setFaceRegions(preview.face_regions);
      setFaceDiagnostics(preview.face_diagnostics ?? []);
      setBodyFaceIndices(preview.body_face_indices ?? []);
      setSelectedFace(null);
    } catch (err) {
      const message = err instanceof Error ? err.message : "AI preview render failed";
      if (requestId === previewVersion.current) setEditorFeedback(message);
      throw err;
    } finally {
      if (requestId === previewVersion.current) setPreviewBusy(false);
    }
  }, [previewSource, recipe]);

  const applyAgentEdit = useCallback((proposal: AgentEditProposal) => {
    if (proposal.sourcePath !== previewSource || stagedPreview?.id !== proposal.id) {
      setEditorFeedback("The AI preview is stale. Select its source photo and request the edit again.");
      return false;
    }
    commit(proposal.recipe, `AI: ${proposal.changes.join("; ").slice(0, 100)}`);
    setEditPreview(stagedPreview.preview);
    setAgentPreview(null);
    setEditorFeedback("AI proposal added to undo history. Camera originals were not changed.");
    return true;
  }, [commit, previewSource, stagedPreview]);

  const handleTetherCapture = useCallback(async (capture: TetherCapture, directory: string) => {
    const requestId = ++inspectionVersion.current;
    cullAbortRef.current?.abort();
    try {
      const result = await inspectFolder(directory);
      if (requestId !== inspectionVersion.current) return;
      const switchedFolder = activeInspectionFolderRef.current !== result.folder;
      setImportScope("folder");
      setImportedPaths([]);
      restoredSnapshotScopeRef.current = false;
      setInputDir(result.folder);
      setRecursive(false);
      if (switchedFolder) {
        setCullReport(null);
        setAiUndoSnapshot(null);
        setManualOverrides(EMPTY_MANUAL_OVERRIDES);
      }
      setInspection(result);
      setPreviewPath(capture.imported_path);
      discardPreview();
      setEditorFeedback(`Captured and verified: ${capture.filename}. Camera files were not changed.`);
    } catch (err) {
      setEditorFeedback(err instanceof Error ? err.message : "Unable to load the imported capture");
    }
  }, [discardPreview]);

  const attachTether = useCallback((session: TetherSession) => {
    setTetherSession(session);
    tetherSocketRef.current?.close();
    if (session.captured_count > 0) {
      const requestId = ++inspectionVersion.current;
      cullAbortRef.current?.abort();
      void inspectFolder(session.session_dir).then((result) => {
        if (requestId === inspectionVersion.current) {
          const switchedFolder = activeInspectionFolderRef.current !== result.folder;
          setImportScope("folder");
          setImportedPaths([]);
          restoredSnapshotScopeRef.current = false;
          setInputDir(result.folder);
          setRecursive(false);
          if (switchedFolder) {
            setCullReport(null);
            setAiUndoSnapshot(null);
            setManualOverrides(EMPTY_MANUAL_OVERRIDES);
          }
          setInspection(result);
        }
      }).catch(() => {
        // A capture directory may have been moved; the session state remains visible.
      });
    }
    tetherSocketRef.current = connectTetherWebSocket(session.session_id, (update) => {
      setTetherSession(update.session);
      if (update.capture && !seenTetherCapturesRef.current.has(update.capture.capture_id)) {
        seenTetherCapturesRef.current.add(update.capture.capture_id);
        void handleTetherCapture(update.capture, update.session.session_dir);
      } else if (update.event_type === "error") {
        setEditorFeedback(update.message);
      }
    }, () => {
      setTetherSession((current) => current?.status === "watching" ? {
        ...current,
        status: "error",
        last_error: "Connection closed. Reconnect to confirm the capture session state.",
      } : current);
    });
  }, [handleTetherCapture]);

  useEffect(() => {
    void listTetherSessions().then((sessions) => {
      const watching = sessions.find((session) => session.status === "watching");
      if (watching) attachTether(watching);
    }).catch(() => {
      // The ordinary offline backend state is already shown in the agent drawer.
    });
  }, [attachTether]);

  useEffect(() => () => tetherSocketRef.current?.close(), []);

  const handleStartTether = async (watchDir: string, sessionDir: string, recursiveWatch: boolean) => {
    setTetherStarting(true);
    setEditorFeedback(null);
    try {
      if (tetherSession?.status === "error") {
        const sessions = await listTetherSessions();
        const existing = sessions.find((session) => session.session_id === tetherSession.session_id);
        if (existing) {
          attachTether(existing);
          return;
        }
      }
      const session = await startTetherSession(watchDir, sessionDir, recursiveWatch);
      attachTether(session);
    } catch (err) {
      setEditorFeedback(err instanceof Error ? err.message : "Unable to start tethered capture");
    } finally {
      setTetherStarting(false);
    }
  };

  const handleStopTether = async () => {
    if (!tetherSession) return;
    setTetherStarting(true);
    try {
      setTetherSession(await stopTetherSession(tetherSession.session_id));
    } catch (err) {
      setEditorFeedback(err instanceof Error ? err.message : "Unable to stop tethered capture");
    } finally {
      setTetherStarting(false);
    }
  };

  const trackSubmittedJob = (job: BatchJobStatus, setActive = true) => {
    upsertJob(job);
    if (setActive) setActiveJobId(job.job_id);
    const ws = connectJobWebSocket(
      job.job_id,
      (snapshot) => upsertJob(snapshot),
      () => {
        delete jobSocketsRef.current[job.job_id];
      },
    );
    jobSocketsRef.current[job.job_id]?.close();
    jobSocketsRef.current[job.job_id] = ws;
  };

  const handleRunBatch = async () => {
    const outDir = cleanFolderPath(outputDir);
    if (!outDir) return;
    setIsSubmitting(true);
    setEditorFeedback(null);
    try {
      const scopedImages = images ?? [];
      if (importScope === "paths" && !scopedImages.length) {
        setEditorFeedback("当前没有可导出的已导入照片。");
        return;
      }
      const job = await submitBatchJob(buildBatchPayload({
        importScope,
        inputDir,
        images: scopedImages,
        outputDir: outDir,
        recipe,
        computeMode,
        recursive,
        sessionToneConsistency,
        sessionExposureWbSync,
      }));
      trackSubmittedJob(job, true);
      if (hasManualEdits(recipe.adjustments)) {
        setEditorFeedback("如需带上单张照片的修复笔刷，请使用「导出当前」或「按选片导出」。");
      }
    } catch (err) {
      setEditorFeedback(err instanceof Error ? err.message : "Batch submission failed");
    } finally {
      setIsSubmitting(false);
    }
  };

  const handleDelivery = async (items: DeliveryItem[], sessionToneOverride?: boolean) => {
    const directory = cleanFolderPath(outputDir);
    if (!directory || isSubmitting || !items.length) return;
    setIsSubmitting(true);
    setEditorFeedback(null);
    setDeliveryVerification(null);
    const {
      export_format, export_bit_depth, export_color_space, preserve_exif, tiff_compression,
      export_quality, export_max_edge, create_psd, create_proof, watermark, filename_template,
    } = recipe;
    try {
      const preparedItems = items.map((item) => ({
        ...item,
        recipe: {
          ...item.recipe, export_format, export_bit_depth, export_color_space, preserve_exif,
          tiff_compression, export_quality, export_max_edge, create_psd, create_proof, watermark,
          filename_template,
        },
      }));
      const duplicateStem = filename_template?.enabled ? null : findDuplicateOutputStem(preparedItems);
      if (duplicateStem) {
        setEditorFeedback(
          `检测到重复的输出文件名 "${duplicateStem}"（不同目录或格式重名会导致导出互相覆盖），请移除重名项后再导出。`,
        );
        return;
      }
      const batches = chunkDeliveryItems(preparedItems);
      const consistencyEnabled = sessionToneOverride ?? sessionToneConsistency;
      const sessionSourcePaths = consistencyEnabled && batches.length > 1
        ? Array.from(new Set(preparedItems.map((item) => item.input_path))).slice(0, 20000)
        : undefined;
      const sessionWhiteningStrength = sessionSourcePaths && sessionSourcePaths.length >= 2
        ? preparedItems.reduce((sum, item) => {
          const presetMeta = presets.find((p) => p.name === item.recipe.preset);
          const rawWhiten = item.recipe.strength_overrides.skin_whitening ?? presetMeta?.strengths.skin_whitening ?? 0;
          return sum + (presetMeta?.child_safe ? Math.min(0.25, rawWhiten) : rawWhiten);
        }, 0) / Math.max(1, preparedItems.length)
        : undefined;
      for (let i = 0; i < batches.length; i += 1) {
        const job = await submitDeliveryJob({
          output_dir: directory,
          items: batches[i],
          compute_mode: computeMode,
          session_tone_consistency: consistencyEnabled,
          session_exposure_wb_sync: sessionExposureWbSync,
          session_source_paths: sessionSourcePaths,
          session_whitening_strength: sessionWhiteningStrength,
        });
        trackSubmittedJob(job, i === 0);
      }
    } catch (err) {
      setEditorFeedback(err instanceof Error ? err.message : "Selection delivery submission failed");
    } finally {
      setIsSubmitting(false);
    }
  };

  const handleVerifyDelivery = async () => {
    const job = jobs.find((candidate) => candidate.job_id === activeJobId);
    if (!job?.delivery_manifest_path) return;
    try {
      const report = await verifyDelivery(job.job_id);
      setDeliveryVerification(report);
    } catch (err) {
      setDeliveryVerification(null);
      setEditorFeedback(err instanceof Error ? err.message : "Delivery verification failed");
    }
  };

  const handleCancelJob = async (jobId: string) => {
    try {
      const updated = await cancelJob(jobId);
      upsertJob(updated);
      setEditorFeedback("已发送任务取消请求。");
    } catch (err) {
      setEditorFeedback(err instanceof Error ? err.message : "取消导出任务失败");
    }
  };

  const handleRetryJob = async (jobId: string) => {
    try {
      const retried = await retryJob(jobId);
      trackSubmittedJob(retried, true);
      setEditorFeedback(`已将失败/未完成的 ${retried.total_images} 张照片重新加入导出队列。`);
    } catch (err) {
      setEditorFeedback(err instanceof Error ? err.message : "重试失败项请求失败");
    }
  };

  const handleOpenInPhotoCraft = async (targetPath: string) => {
    try {
      const res = await openInPhotoCraft(targetPath);
      setEditorFeedback(res.message);
    } catch (err) {
      setEditorFeedback(err instanceof Error ? err.message : "Failed to launch PhotoCraft");
    }
  };

  const handleRestoreProject = useCallback(async (result: ProjectRestoreResult) => {
    if (!result.can_restore) throw new Error("项目依赖检查未通过，当前工作台没有被替换。");
    const { snapshot } = result;
    const requestId = ++inspectionVersion.current;
    const scope = snapshotRestoreScope(snapshot);
    restoredPreviewPending.current = true;
    restoredSnapshotScopeRef.current = true;
    setImportScope(scope.importScope);
    setImportedPaths(scope.importedPaths);
    setInputDir(snapshot.input_dir);
    setOutputDir(snapshot.output_dir);
    setComputeMode(snapshot.compute_mode);
    setPreviewPath(snapshot.selected_path || snapshot.images[0].source_path);
    setDeliveryVerification(null);
    setCullFilter("all");
    cullAbortRef.current?.abort();
    setCullReport(null);
    setAiUndoSnapshot(null);
    setManualOverrides(EMPTY_MANUAL_OVERRIDES);
    setSelection(null);
    setSyncScope(null);
    replaceHistories((current) => mergeProjectHistories(current, snapshot));
    setCulling((current) => mergeProjectCulling(current, snapshot));
    setInspection(inspectionFromSnapshot(snapshot));
    setFaceRegions([]);
    setBodyFaceIndices([]);
    setSelectedFace(null);
    setLocalEditorState((current) => ({ ...current, layerId: null, toolActive: false }));
    setRepairEditor((current) => ({ ...current, cloneSource: null }));
    discardPreview();
    setEditorFeedback(`已恢复第 ${snapshot.version} 版，正在刷新图库…`);
    try {
      const inspected = scope.importScope === "paths"
        ? await inspectPaths(scope.importedPaths, false)
        : await inspectFolder(snapshot.input_dir, recursive);
      if (requestId !== inspectionVersion.current) return;
      const restoredInspection = inspectionFromSnapshot(snapshot, inspected);
      setInspection(restoredInspection);
      setPreviewPath((current) => selectInspectedPreview(
        current, restoredInspection.images.map((image) => image.path), true,
      ));
      restoredPreviewPending.current = false;
      setEditorFeedback(`已恢复第 ${snapshot.version} 版；原图未修改，其他项目的本地历史已保留。`);
    } catch (error) {
      if (requestId === inspectionVersion.current) {
        restoredPreviewPending.current = false;
        setEditorFeedback(`版本已恢复，但图库刷新失败：${error instanceof Error ? error.message : "请重新检查目录"}`);
      }
    }
  }, [discardPreview, recursive, replaceHistories]);

  const activeJob = jobs.find((job) => job.job_id === activeJobId) ?? null;
  const selectedPhoto = images?.find((image) => image.path === previewSource);
  const selectedCulling = getCulling(culling, previewSource);
  const canExport = !!cleanFolderPath(outputDir) && !!health && !healthError;
  const pendingJobs = jobs.filter((job) => job.status === "queued" || job.status === "running").length;
  const syncTargets = visiblePaths.filter((path) => path !== previewSource && selectedPaths.has(path));
  const canUndoSync = !!lastSync && !!images?.some((image) => image.path === lastSync.sourcePath);
  const defaultPhotoRecipe = useMemo(() => ({
    ...fromPreset(presets.find((preset) => preset.name === recipe.preset) ?? FALLBACK_PRESETS[0]),
    face_edits: [],
  }), [presets, recipe.preset]);

  async function applyPhotoSync(
    fields: SyncField[],
    enqueueDelivery = false,
    options?: SyncRunOptions,
  ) {
    if (!syncScope || syncBusy) return;
    const { sourcePath, targets } = syncScope;
    if (!selectedPhoto || sourcePath !== previewSource || targets.some((path) => !selectedPaths.has(path))) {
      setSyncScope(null);
      setEditorFeedback("当前照片或选区已变化，请重新选择要同步的照片。");
      return;
    }
    const wantIdentity = Boolean(options?.matchFaceByIdentity && recipe.face_edits.length > 0);
    let identityByPath: Record<string, SessionFaceIdentity[]> | undefined;
    if (wantIdentity) {
      setSyncBusy(true);
      try {
        identityByPath = await inspectSessionIdentitiesForSync(sourcePath, targets);
      } catch (err) {
        setSyncBusy(false);
        setSyncScope(null);
        setEditorFeedback(`按身份匹配人脸失败：${err instanceof Error ? err.message : "请重试"}`);
        return;
      }
      setSyncBusy(false);
    }

    setSyncScope(null);
    const nextSessionConsistency = options?.sessionToneConsistency ?? sessionToneConsistency;
    if (options?.sessionToneConsistency !== undefined) {
      setSessionToneConsistency(options.sessionToneConsistency);
    }
    const childSafePresets = new Set(presets.filter((preset) => preset.child_safe).map((preset) => preset.name));
    syncSelected({
      sourcePath,
      sourceRecipe: recipe,
      targets,
      fields,
      defaultRecipe: defaultPhotoRecipe,
      childSafePresets,
      matchFaceByIdentity: wantIdentity,
      identityByPath,
    });
    if (enqueueDelivery) {
      const allPaths = [sourcePath, ...targets];
      setDeliveryRule("selected");
      setMode("delivery");
      if (canExport) {
        const sourceFaces = identityByPath?.[sourcePath];
        const items: DeliveryItem[] = allPaths.map((path) => {
          const hist = histories[path];
          const existing = hist?.entries[hist.index]?.recipe ?? defaultPhotoRecipe;
          const nextRecipe = path === sourcePath
            ? recipe
            : syncRecipeFields(existing, recipe, fields, undefined, {
                childSafePresets,
                ...(wantIdentity ? {
                  matchFaceByIdentity: true,
                  sourceFaceIdentities: sourceFaces,
                  targetFaceIdentities: identityByPath?.[path],
                } : {}),
              });
          const meta = getCulling(culling, path);
          return { input_path: path, recipe: nextRecipe, rating: meta.rating, flag: meta.flag };
        });
        void handleDelivery(items, nextSessionConsistency);
      } else {
        setEditorFeedback(`已将参数同步至 ${targets.length} 张照片；请先指定导出文件夹后开始批量导出。`);
      }
    }
  }

  const activePhotoCopies = useMemo(() => {
    if (!previewSource) return null;
    return ensurePhotoVirtualCopies(virtualCopiesStore, previewSource, recipe);
  }, [previewSource, recipe, virtualCopiesStore]);

  useEffect(() => {
    saveVirtualCopies(virtualCopiesStore);
  }, [virtualCopiesStore]);

  useEffect(() => {
    if (!previewSource) return;
    setVirtualCopiesStore((current) => syncActiveVirtualCopyRecipe(current, previewSource, recipe));
  }, [previewSource, recipe]);

  const handleCreateVirtualCopy = useCallback(() => {
    if (!previewSource) return;
    const { store, created } = createVirtualCopy(virtualCopiesStore, previewSource, recipe);
    setVirtualCopiesStore(store);
    setEditorFeedback(`已创建虚拟副本「${created.name}」（轻量配方快照，不复制原片）。`);
  }, [previewSource, recipe, virtualCopiesStore]);

  const handleSelectVirtualCopy = useCallback((copyId: string) => {
    if (!previewSource) return;
    const { store, recipe: targetRecipe, target } = switchVirtualCopy(
      virtualCopiesStore,
      previewSource,
      recipe,
      copyId,
    );
    if (!targetRecipe || !target) return;
    setVirtualCopiesStore(store);
    commit(targetRecipe, `切换虚拟副本 · ${target.name}`);
  }, [commit, previewSource, recipe, virtualCopiesStore]);

  const handleRenameVirtualCopy = useCallback((copyId: string, name: string) => {
    if (!previewSource) return;
    setVirtualCopiesStore((current) => renameVirtualCopy(current, previewSource, copyId, name));
  }, [previewSource]);

  const handleDeleteVirtualCopy = useCallback((copyId: string) => {
    if (!previewSource) return;
    const { store, nextRecipe } = deleteVirtualCopy(virtualCopiesStore, previewSource, copyId);
    setVirtualCopiesStore(store);
    if (nextRecipe) {
      commit(nextRecipe, "删除虚拟副本并切回保留方案");
    }
  }, [commit, previewSource, virtualCopiesStore]);

  const handlePickRangeColor = useCallback((rgb: [number, number, number]) => {
    const layerId = localEditorState.layerId;
    if (!layerId) return;
    const nextLayers = updateLocalLayer(recipe.adjustments.local_adjustments, layerId, (layer) => ({
      ...layer,
      range_mask: {
        ...(layer.range_mask ?? defaultRangeMask()),
        mode: "color",
        target_rgb: rgb,
      },
    }));
    commit(
      { ...recipe, adjustments: { ...recipe.adjustments, local_adjustments: nextLayers } },
      "颜色范围吸管取色",
    );
    setLocalEditorState((current) => ({ ...current, colorRangePicker: false, showMask: true }));
  }, [commit, localEditorState.layerId, recipe]);

  const headerFileLabel = previewSource ? (previewSource.split(/[\\/]/).pop() || previewSource) : undefined;
  const headerResolutionLabel = activePreview?.source_size
    ? `${activePreview.source_size[0]}×${activePreview.source_size[1]}`
    : undefined;
  const headerColorLabel = recipe.color_match?.reference_path ? "仿色激活 · sRGB" : headerResolutionLabel ? "sRGB 16-bit" : undefined;
  const headerFacesCount = activePreview?.faces ?? faceRegions.length ?? 0;
  const isHighZoom = zoomMode === "100" || zoomMode === "200";
  const roiStatusTone: "idle" | "hd" | "loading" = activePreview?.full_resolution_roi
    ? "hd"
    : previewBusy && isHighZoom
      ? "loading"
      : "idle";
  const roiStatusLabel = activePreview?.full_resolution_roi
    ? "1:1 原生高清"
    : previewBusy && isHighZoom
      ? "高清渲染中"
      : activePreview
        ? "适应全局"
        : undefined;

  const handleQuickToolAction = useCallback((kind: "hand" | "heal" | "protect" | "dodge_burn" | "frequency_separation" | "local" | "crop" | "liquify" | "eyedropper") => {
    if (kind === "hand") {
      if (cropMode) confirmCropMode();
      setRepairEditor((current) => ({ ...current, tool: null }));
      setLocalEditorState((current) => ({ ...current, toolActive: false }));
      setLiquifyState((current) => ({ ...current, active: false }));
      setDodgeBurnState((current) => ({ ...current, active: false }));
      setFreqSepState((current) => ({ ...current, active: false, soloView: "composite" }));
      setWbEyedropperActive(false);
      return;
    }
    if (kind === "crop") {
      if (cropMode) confirmCropMode();
      else enterCropMode();
      return;
    }
    if (kind === "liquify") {
      if (cropMode) { setCropMode(false); setDraftFraming(null); }
      setWbEyedropperActive(false);
      setDodgeBurnState((current) => ({ ...current, active: false }));
      setFreqSepState((current) => ({ ...current, active: false }));
      setRepairEditor((current) => ({ ...current, tool: null }));
      setLocalEditorState((current) => ({ ...current, toolActive: false }));
      setLiquifyState((current) => ({ ...current, active: true }));
      setBrushFocusRequest((n) => n + 1);
      return;
    }
    if (kind === "dodge_burn") {
      if (cropMode) { setCropMode(false); setDraftFraming(null); }
      setWbEyedropperActive(false);
      setLiquifyState((current) => ({ ...current, active: false }));
      setFreqSepState((current) => ({ ...current, active: false }));
      setRepairEditor((current) => ({ ...current, tool: null }));
      setLocalEditorState((current) => ({ ...current, toolActive: false }));
      setDodgeBurnState((current) => ({ ...current, active: true }));
      setBrushFocusRequest((n) => n + 1);
      return;
    }
    if (kind === "frequency_separation") {
      if (cropMode) { setCropMode(false); setDraftFraming(null); }
      setWbEyedropperActive(false);
      setLiquifyState((current) => ({ ...current, active: false }));
      setDodgeBurnState((current) => ({ ...current, active: false }));
      setRepairEditor((current) => ({ ...current, tool: null }));
      setLocalEditorState((current) => ({ ...current, toolActive: false }));
      setFreqSepState((current) => ({ ...current, active: true }));
      setBrushFocusRequest((n) => n + 1);
      return;
    }
    if (kind === "eyedropper") {
      if (cropMode) { setCropMode(false); setDraftFraming(null); }
      setLiquifyState((current) => ({ ...current, active: false }));
      setDodgeBurnState((current) => ({ ...current, active: false }));
      setFreqSepState((current) => ({ ...current, active: false }));
      setRepairEditor((current) => ({ ...current, tool: null }));
      setLocalEditorState((current) => ({ ...current, toolActive: false }));
      setWbEyedropperActive((active) => !active);
      return;
    }
    if (kind === "protect") {
      if (cropMode) { setCropMode(false); setDraftFraming(null); }
      setLiquifyState((current) => ({ ...current, active: false }));
      setDodgeBurnState((current) => ({ ...current, active: false }));
      setFreqSepState((current) => ({ ...current, active: false }));
      setWbEyedropperActive(false);
      setLocalEditorState((current) => ({ ...current, toolActive: false }));
      setRepairEditor((current) => ({
        ...current,
        tool: "protect",
        showMask: true,
        brush: { ...current.brush, mode: "paint" },
      }));
      setBrushFocusRequest((n) => n + 1);
      return;
    }
    if (kind === "heal") {
      if (cropMode) { setCropMode(false); setDraftFraming(null); }
      setLiquifyState((current) => ({ ...current, active: false }));
      setDodgeBurnState((current) => ({ ...current, active: false }));
      setFreqSepState((current) => ({ ...current, active: false }));
      setWbEyedropperActive(false);
      setLocalEditorState((current) => ({ ...current, toolActive: false }));
      setRepairEditor((current) => ({
        ...current,
        tool: "heal",
        brush: { ...current.brush, mode: "paint" },
      }));
      setBrushFocusRequest((n) => n + 1);
      return;
    }
    if (cropMode) { setCropMode(false); setDraftFraming(null); }
    setLiquifyState((current) => ({ ...current, active: false }));
    setDodgeBurnState((current) => ({ ...current, active: false }));
    setFreqSepState((current) => ({ ...current, active: false }));
    setWbEyedropperActive(false);
    setRepairEditor((current) => ({ ...current, tool: null }));
    const existingLayers = recipe.adjustments.local_adjustments;
    const targetLayer = existingLayers.find((layer) => layer.id === localEditorState.layerId) ?? existingLayers[0];
    if (targetLayer) {
      setLocalEditorState((current) => ({ ...current, layerId: targetLayer.id, toolActive: true, showMask: true }));
    } else {
      const created = createLocalLayer(crypto.randomUUID(), existingLayers.length);
      commit({ ...recipe, adjustments: { ...recipe.adjustments, local_adjustments: [created] } }, "新建局部调整");
      setLocalEditorState((current) => ({ ...current, layerId: created.id, toolActive: true, showMask: true }));
    }
    setBrushFocusRequest((n) => n + 1);
  }, [commit, confirmCropMode, cropMode, enterCropMode, localEditorState.layerId, recipe]);

  const visibleNotice = previewError ?? editorFeedback;
  const groupActions = (selectedPaths.size > 1 || syncTargets.length > 0 || canUndoSync) && (
    <div className="photo-group-actions" aria-label="所选照片操作">
      <span className="tnum" aria-live="polite">已选 <strong>{selectedPaths.size}</strong> 张</span>
      <button type="button" className="btn btn-glass btn-xs" disabled={!selectedPhoto || !syncTargets.length}
        onClick={() => setSyncScope({ sourcePath: previewSource, targets: syncTargets })}>
        <Copy size={13} aria-hidden="true" /> 同步参数
      </button>
      {canUndoSync && <button type="button" className="btn btn-glass btn-xs" onClick={undoLastSync}>
        <Undo2 size={13} aria-hidden="true" /> 撤销上次同步
      </button>}
      <button type="button" className="btn btn-glass btn-xs" disabled={!selectedPaths.size}
        onClick={() => { setDeliveryRule("selected"); setMode("delivery"); }}>
        <Upload size={13} aria-hidden="true" /> 导出选中
      </button>
    </div>
  );

  return (
    <div
      className="studio-workbench"
      data-mode={mode}
      data-filmstrip-collapsed={filmstripCollapsed ? "true" : "false"}
      data-glass-material={effectiveGlassMaterial}
    >
      <WorkbenchHeader
        mode={mode}
        onMode={setMode}
        assistantOpen={assistantOpen}
        onToggleAssistant={() => setAssistantOpen((open) => !open)}
        pendingJobs={pendingJobs}
        offline={!!healthError}
        health={health}
        healthError={healthError}
        onRefreshHealth={() => void refreshHealth()}
        currentFileLabel={headerFileLabel}
        resolutionLabel={headerResolutionLabel}
        colorSpaceLabel={headerColorLabel}
        facesCount={headerFacesCount}
        roiStatusLabel={roiStatusLabel}
        roiStatusTone={roiStatusTone}
        canUndo={canUndo}
        canRedo={canRedo}
        onUndo={undo}
        onRedo={redo}
        syncCount={syncTargets.length}
        onOpenSync={syncTargets.length ? () => setSyncScope({ sourcePath: previewSource, targets: syncTargets }) : undefined}
        onOpenShortcuts={() => setShortcutsOpen(true)}
        onOpenFiles={(paths) => void handleInspectPaths(paths)}
        onOpenFolder={(folder) => void handleInspect(folder, recursive)}
        onNotice={setEditorFeedback}
        glassMaterial={glassMaterial}
        effectiveGlassMaterial={effectiveGlassMaterial}
        reducedTransparency={reducedTransparency}
        onChangeGlassMaterial={handleChangeGlassMaterial}
        acceleration={acceleration}
        onOpenModelCenter={() => setAiModelCenterOpen(true)}
        action={mode === "library" ? (
          <button type="button" className="btn btn-primary btn-xs" disabled={!selectedPhoto}
            onClick={() => setMode("edit")}>精修当前 <ArrowRight size={14} aria-hidden="true" /></button>
        ) : mode === "delivery" ? (
          <button type="button" className="btn btn-glass btn-xs" disabled={!previewSource || !canExport || isSubmitting}
            onClick={() => void handleDelivery([{
              input_path: previewSource, recipe, rating: selectedCulling.rating, flag: selectedCulling.flag,
            }])}><Upload size={13} aria-hidden="true" /> 导出当前</button>
        ) : undefined}
      />

      {visibleNotice && <div className="workbench-notice">
        <span role="status">{visibleNotice}</span>
        <button type="button" className="link-btn icon-link" title="关闭提示" aria-label="关闭提示"
          onClick={() => { setPreviewError(null); setEditorFeedback(null); }}><X size={15} /></button>
      </div>}

      <div className="workbench-body">
        <main className="workbench-main">
          <div className="workbench-gallery" hidden={mode !== "library"}>
            <PhotoLibrary
              images={images ?? []}
              currentPath={previewSource}
              selectedPaths={selectedPaths}
              groupActions={groupActions}
              culling={culling}
              filter={cullFilter}
              onFilter={changeFilter}
              onCull={handleCull}
              onSelect={selectPhoto}
              onEdit={editPhoto}
              viewMode={libraryViewMode}
              onViewMode={setLibraryViewMode}
              cullReport={cullReport}
              effectiveGroups={effectiveGroups}
              aiByPath={aiByPath}
              manualBestPaths={manualBestPaths}
              dismissedAiPaths={dismissedAiPaths}
              hasCustomGrouping={Boolean(manualOverrides.customGroups)}
              aiAnalyzing={aiAnalyzing}
              aiProgress={aiProgress}
              aiStrategy={aiStrategy}
              onAiStrategyChange={setAiStrategy}
              canUndoAi={Boolean(aiUndoSnapshot)}
              onRunAiCull={() => void handleRunAiCull()}
              onApplyAiStrategy={() => void handleApplyAiStrategy()}
              onUndoAiApply={handleUndoAiApply}
              onSendKeptToEdit={handleSendKeptToEdit}
              onSetManualBest={handleSetManualBest}
              onDismissAi={handleDismissAi}
              onRestoreAi={handleRestoreAi}
              onMergeSelectedToBurst={handleMergeSelectedToBurst}
              onSplitFromBurst={handleSplitFromBurst}
              onResetManualGroups={handleResetManualGroups}
            />
          </div>
          <div className="workbench-editor" hidden={mode !== "edit"}>
            <CenterViewport
              sourcePath={previewSource}
              editPreview={activePreview}
              fitPreview={activeFitPreview}
              renderedFraming={rendered?.framing ?? recipe.adjustments.framing}
              previewBusy={previewBusy}
              previewCurrent={previewCurrent || !!stagedPreview}
              previewReady={previewReady}
              livePreview={livePreview}
              onLivePreview={(enabled) => {
                if (enabled && !previewBusy) requestedPreview.current = null;
                setLivePreview(enabled);
              }}
              onPreview={() => void handlePreview()}
              zoomMode={zoomMode}
              onZoomMode={setZoomMode}
              holdingBefore={holdingBefore}
              onHoldingBefore={setHoldingBefore}
              panKeyActive={panKeyActive}
              onRequestRoi={handleRequestRoi}
              onDropFiles={(paths, rawFiles) => {
                if (paths.length) {
                  void handleInspectPaths(paths);
                } else if (rawFiles && rawFiles.length) {
                  setEditorFeedback(`浏览器沙箱未开放本地路径（${rawFiles[0].name}），请使用顶栏「打开文件 / 打开文件夹」或桌面端窗口拖放。`);
                }
              }}
              isDraggingOver={draggingWindow}
              recipe={recipe}
              localEditorState={localEditorState}
              showClothingMask={showClothingMask}
              onLocalStroke={handleLocalStroke}
              repairEditor={repairEditor}
              onRepairStroke={handleRepairStroke}
              onPickCloneSource={(source: SourcePoint) => updateRepairEditor({ cloneSource: source })}
              selectedFace={selectedFace}
              onSelectFace={setSelectedFace}
              onQuickToolAction={handleQuickToolAction}
              cropMode={cropMode}
              draftFraming={draftFraming ?? recipe.adjustments.framing}
              onDraftFramingChange={setDraftFraming}
              onConfirmCrop={confirmCropMode}
              onCancelCrop={cancelCropMode}
              onResetCrop={resetDraftCrop}
              liquifyState={liquifyState}
              onLiquifyStroke={handleLiquifyStroke}
              onFreezeStroke={handleFreezeStroke}
              dodgeBurnState={dodgeBurnState}
              onDodgeBurnStroke={handleDodgeBurnStroke}
              freqSepState={freqSepState}
              onFreqSepLowStroke={handleFreqSepLowStroke}
              onFreqSepHighStroke={handleFreqSepHighStroke}
              onFreqSepPickCloneSource={(source: SourcePoint) => updateFreqSepState({ cloneSource: source })}
              onFreqSepPickLowSample={(sample: SourcePoint) => updateFreqSepState({ lowSamplePoint: sample })}
              onFreqSepSoloView={(view: FreqSepSoloView) => updateFreqSepState({ soloView: view })}
              onLocalUpdateLayer={handleLocalUpdateLayer}
              wbEyedropperActive={wbEyedropperActive}
              onSampleWhiteBalance={(pt) => void handleSampleWhiteBalance(pt)}
              clippingWarning={clippingWarning}
              onToggleClippingWarning={() => setClippingWarning((enabled) => !enabled)}
              referencePath={referencePath}
              onChangeReferencePath={setReferencePath}
              onPickRangeColor={handlePickRangeColor}
              onNotice={setEditorFeedback}
            />
            {mode === "edit" && <>
              {groupActions}
              <Filmstrip
                images={filmstrip}
                currentPath={previewSource}
                selectedPaths={selectedPaths}
                culling={culling}
                histories={histories}
                collapsed={filmstripCollapsed}
                onToggleCollapse={() => setFilmstripCollapsed((collapsed) => !collapsed)}
                onSelect={selectPhoto}
                onNavigate={focusPhoto}
                onSelectAll={() => visiblePaths.length && setSelection({
                  paths: visiblePaths,
                  anchor: previewSource || visiblePaths[0],
                })}
              />
            </>}
          </div>
          <div className="delivery-board" hidden={mode !== "delivery"}>
            <header className="delivery-board-heading">
              <h1>导出与交付</h1>
              {previewSource && <span title={previewSource}>当前照片 · {previewSource.split(/[\\/]/).pop()}</span>}
            </header>
            <DeliveryPanel images={images ?? []} culling={culling} histories={histories}
              fallbackRecipe={deliveryRule === "selected" ? defaultPhotoRecipe : recipe}
              selectedPaths={selectedPaths} rule={deliveryRule} onRule={setDeliveryRule}
              sessionToneConsistency={sessionToneConsistency}
              onSessionToneConsistency={setSessionToneConsistency}
              sessionExposureWbSync={sessionExposureWbSync}
              onSessionExposureWbSync={setSessionExposureWbSync}
              canExport={canExport} isSubmitting={isSubmitting} job={activeJob} verification={deliveryVerification}
              onExport={(items) => void handleDelivery(items)} onVerify={() => void handleVerifyDelivery()}
              onApplyReview={(items) => setCulling((current) => items.reduce((updated, item) => updateCulling(
                updated, item.source_path, { rating: item.rating, flag: item.flag, comment: item.comment },
              ), current))} onNotice={setEditorFeedback} />
            <DeliveryJobs jobs={jobs} activeJob={activeJob} onSelectJob={setActiveJobId}
              onOpenInPhotoCraft={(path) => void handleOpenInPhotoCraft(path)} onEdit={editPhoto}
              onCancelJob={(id) => void handleCancelJob(id)}
              onRetryJob={(id) => void handleRetryJob(id)} />
          </div>
        </main>

        <aside className="workbench-inspector pc-glass-l1">
          <div className="inspector-page" hidden={mode !== "library"}>
            <GalleryInspector
              inputDir={inputDir}
              recursive={recursive}
              inspecting={inspecting}
              photo={selectedPhoto}
              analysis={previewSource ? aiByPath[previewSource] : undefined}
              burstGroup={
                previewSource
                  ? effectiveGroups.find((g) => g.photo_paths.includes(previewSource))
                  : undefined
              }
              aiAnalyzing={aiAnalyzing}
              isManualBest={Boolean(previewSource && manualBestPaths.has(previewSource))}
              isAiDismissed={Boolean(previewSource && dismissedAiPaths.has(previewSource))}
              onRunAiCull={() => void handleRunAiCull()}
              onSetManualBest={
                previewSource
                  ? () => {
                      const g = effectiveGroups.find((grp) => grp.photo_paths.includes(previewSource));
                      if (g) handleSetManualBest(g.group_id, previewSource);
                    }
                  : undefined
              }
              onDismissAi={previewSource ? () => handleDismissAi(previewSource) : undefined}
              onRestoreAi={previewSource ? () => handleRestoreAi(previewSource) : undefined}
              onSplitFromGroup={previewSource ? () => handleSplitFromBurst(previewSource) : undefined}
              onInspect={(path, subfolders) => void handleInspect(path, subfolders)}
              onNotice={setEditorFeedback}
            >
              <TetherPanel inputDir={inputDir} outputDir={outputDir} session={tetherSession} isStarting={tetherStarting}
                onStart={(watchDir, sessionDir, recursiveWatch) =>
                  void handleStartTether(watchDir, sessionDir, recursiveWatch)} onStop={() => void handleStopTether()} />
              <ProjectVersionPanel inputDir={inputDir} outputDir={outputDir} computeMode={computeMode}
                images={images ?? []} culling={culling} histories={histories} fallbackRecipe={recipe}
                previewPath={previewSource} onRestore={handleRestoreProject} onNotice={setEditorFeedback} />
              <CollaborationPanel workspace={collaboration} />
            </GalleryInspector>
          </div>
          <div className="inspector-page edit-inspector" hidden={mode !== "edit"}>
            <EditWorkbench
              recipe={recipe}
              presetDefaults={defaultPhotoRecipe}
              presets={presets}
              presetThumbnails={presetThumbsByPath[previewSource]}
              presetThumbnailsLoading={presetThumbsLoading}
              onSelectPreset={selectPreset}
              onChange={changeRecipe}
              onReset={() => selectPreset(recipe.preset)}
              historyEntries={historyEntries}
              historyIndex={historyIndex}
              onHistorySelect={jump}
              presetLibraryControls={
                <PresetLibrary
                  recipe={recipe}
                  onApply={changeRecipe}
                  previewImage={activeFitPreview?.after ?? activePreview?.after}
                />
              }
              colorMatchControls={<ColorMatchPanel recipe={recipe} onChange={changeRecipe} />}
              histogram={activeFitPreview?.histogram ?? activePreview?.histogram}
              previewImage={activeFitPreview?.after ?? activePreview?.after}
              faceRegions={faceRegions}
              faceDiagnostics={faceDiagnostics}
              bodyFaceIndices={bodyFaceIndices}
              bodyToneAvailable={health?.compute.local.body_pose_model !== false &&
                health?.compute.local.clothing_segmentation !== false}
              selectedFace={selectedFace}
              geometryAvailable={presets.find((preset) => preset.name === recipe.preset)?.child_safe === false}
              onSelectFace={setSelectedFace}
              localEditorState={localEditorState}
              onLocalEditorState={updateLocalEditorState}
              onLocalSettings={changeLocalSettings}
              manualRepair={{
                state: repairEditor,
                onState: updateRepairEditor,
                onUndo: undoRepairStroke,
                onClear: clearRepairStrokes,
              }}
              clothingCoverage={activeFitPreview?.clothing_coverage ?? activePreview?.clothing_coverage ?? null}
              clothingMaskAvailable={!!(activeFitPreview?.clothing_mask ?? activePreview?.clothing_mask)}
              showClothingMask={showClothingMask}
              onShowClothingMask={setShowClothingMask}
              previewReady={previewReady}
              syncAvailableCount={syncTargets.length}
              onOpenSync={() => syncTargets.length && setSyncScope({ sourcePath: previewSource, targets: syncTargets })}
              onGoDelivery={() => {
                if (selectedPaths.size > 1) setDeliveryRule("selected");
                setMode("delivery");
              }}
              brushFocusRequest={brushFocusRequest}
              wbEyedropperActive={wbEyedropperActive}
              onToggleWbEyedropper={() => handleQuickToolAction("eyedropper")}
              cropMode={cropMode}
              onToggleCropMode={() => handleQuickToolAction("crop")}
              liquifyState={liquifyState}
              onLiquifyState={(patch) => {
                if (patch.active) {
                  setCropMode(false);
                  setDraftFraming(null);
                  setWbEyedropperActive(false);
                  setDodgeBurnState((current) => ({ ...current, active: false }));
                  setFreqSepState((current) => ({ ...current, active: false }));
                  setRepairEditor((current) => ({ ...current, tool: null }));
                  setLocalEditorState((current) => ({ ...current, toolActive: false }));
                }
                updateLiquifyState(patch);
              }}
              onUndoLiquify={handleUndoLiquify}
              onUndoFreeze={handleUndoFreeze}
              onClearLiquify={handleClearLiquify}
              onClearFreeze={handleClearFreeze}
              dodgeBurnState={dodgeBurnState}
              onDodgeBurnState={(patch) => {
                if (patch.active) {
                  setCropMode(false);
                  setDraftFraming(null);
                  setWbEyedropperActive(false);
                  setLiquifyState((current) => ({ ...current, active: false }));
                  setFreqSepState((current) => ({ ...current, active: false }));
                  setRepairEditor((current) => ({ ...current, tool: null }));
                  setLocalEditorState((current) => ({ ...current, toolActive: false }));
                }
                updateDodgeBurnState(patch);
              }}
              onUndoDodgeBurn={handleUndoDodgeBurn}
              onClearDodgeBurn={handleClearDodgeBurn}
              freqSepState={freqSepState}
              onFreqSepState={(patch) => {
                if (patch.active) {
                  setCropMode(false);
                  setDraftFraming(null);
                  setWbEyedropperActive(false);
                  setLiquifyState((current) => ({ ...current, active: false }));
                  setDodgeBurnState((current) => ({ ...current, active: false }));
                  setRepairEditor((current) => ({ ...current, tool: null }));
                  setLocalEditorState((current) => ({ ...current, toolActive: false }));
                }
                updateFreqSepState(patch);
              }}
              onUpdateFreqSepConfig={handleUpdateFreqSepConfig}
              onUndoFreqSepLow={handleUndoFreqSepLow}
              onUndoFreqSepHigh={handleUndoFreqSepHigh}
              onClearFreqSep={handleClearFreqSep}
              acceleration={acceleration}
              onOpenModelCenter={() => setAiModelCenterOpen(true)}
              virtualCopies={activePhotoCopies?.copies}
              activeVirtualCopyId={activePhotoCopies?.activeId}
              onCreateVirtualCopy={handleCreateVirtualCopy}
              onSelectVirtualCopy={handleSelectVirtualCopy}
              onRenameVirtualCopy={handleRenameVirtualCopy}
              onDeleteVirtualCopy={handleDeleteVirtualCopy}
            />
          </div>
          <div className="inspector-page" hidden={mode !== "delivery"}>
            <DeliveryInspector
              outputDir={outputDir}
              onOutputDir={setOutputDir}
              computeMode={computeMode}
              onComputeMode={setComputeMode}
              recipe={recipe}
              onRecipe={changeRecipe}
              previewItems={(images ?? []).slice(0, 6).map((img) => {
                const entry = getCulling(culling, img.path);
                const hist = histories[img.path];
                const itemPreset = hist?.entries[hist.index]?.recipe.preset ?? recipe.preset;
                return { path: img.path, presetName: itemPreset, rating: entry.rating };
              })}
              sessionToneConsistency={sessionToneConsistency}
              onSessionToneConsistency={setSessionToneConsistency}
              sessionExposureWbSync={sessionExposureWbSync}
              onSessionExposureWbSync={setSessionExposureWbSync}
              isSubmitting={isSubmitting}
              canRunBatch={canExport && (importScope === "paths" ? Boolean(images?.length) : !!inputDir)}
              onRunBatch={() => void handleRunBatch()}
              onNotice={setEditorFeedback}
            />
          </div>
        </aside>
      </div>

      {syncScope && <RecipeSyncDialog
        sourceName={syncScope.sourcePath.split(/[\\/]/).pop() || syncScope.sourcePath}
        targetCount={syncScope.targets.length}
        hasFaceEdits={recipe.face_edits.length > 0}
        defaultSessionConsistency={sessionToneConsistency}
        busy={syncBusy}
        onClose={() => { if (!syncBusy) setSyncScope(null); }}
        onSync={(fields, enqueue, opts) => void applyPhotoSync(fields, enqueue, opts)}
      />}
      {shortcutsOpen && <ShortcutsDialog onClose={() => setShortcutsOpen(false)} />}
      <AIModelCenterDialog
        open={aiModelCenterOpen}
        onClose={() => setAiModelCenterOpen(false)}
        acceleration={acceleration}
        onAccelerationChange={setAcceleration}
        onNotice={setEditorFeedback}
      />
      <div id="workbench-assistant" className="workbench-assistant pc-glass-l1" hidden={!assistantOpen}>
        <RightAgentDrawer health={health} healthError={healthError} onRefreshHealth={() => void refreshHealth()}
          inputPath={previewSource} recipe={recipe} onPrepareEdit={prepareAgentEdit} onApplyEdit={applyAgentEdit} />
      </div>
    </div>
  );
}

export default App;

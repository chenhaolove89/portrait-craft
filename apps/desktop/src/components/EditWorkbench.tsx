import { useEffect, useMemo, useRef, useState } from "react";
import type { ReactNode } from "react";
import {
  Check,
  Copy,
  Cpu,
  Crop,
  Layers,
  Lock,
  Pencil,
  Pipette,
  Plus,
  RotateCcw,
  Sparkles,
  Trash2,
  Unlock,
  Upload,
  X,
} from "lucide-react";
import { resolveLocalBrushToolActive } from "../services/local";
import type { LocalBrushSyncState } from "../services/local";
import { normalizeFraming } from "../services/framing";
import {
  clearFaceStrengthField,
  clearFaceStrengths,
  defaultBackdropSettings,
  defaultCameraCalibration,
  defaultColorGrading,
  defaultDefringe,
  defaultRelightSettings,
  defaultRestoreSettings,
  localizePresetName,
  setFaceStrength,
} from "../services/recipes";
import type { VirtualCopy } from "../services/virtualCopies";
import type { EditHistoryEntry } from "../services/workspace";
import { ColorGradingWheels } from "./ColorGradingWheels";
import type { DodgeBurnEditorState } from "./DodgeBurnCanvas";
import { DEFAULT_FREQ_SEP_STATE } from "./FrequencySeparationCanvas";
import type { FrequencySeparationEditorState } from "./FrequencySeparationCanvas";
import { FrequencySeparationControls } from "./FrequencySeparationControls";
import type { LiquifyEditorState } from "./LiquifyCanvas";
import { LocalBrushControls } from "./LocalBrushControls";
import type { LocalEditorState } from "./LocalBrushControls";
import { ManualDodgeBurnControls } from "./ManualDodgeBurnControls";
import { ManualLiquifyControls } from "./ManualLiquifyControls";
import { ManualRepairControls } from "./ManualRepairControls";
import type { ManualRepairActions } from "./ManualRepairControls";
import { LutLibrary } from "./LutLibrary";
import { OpticalSlider } from "./OpticalSlider";
import { ToneCurveEditor } from "./ToneCurveEditor";
import type {
  AccelerationStatus,
  BackdropReplaceMode,
  BackdropSettings,
  BlushShade,
  CameraCalibrationSettings,
  ColorAdjustments,
  ColorGradingSettings,
  DefringeSettings,
  DetailAdjustments,
  EditSettings,
  ExportColorSpace,
  FaceDiagnostic,
  FaceRegion,
  FaceRetouchOverrides,
  FacialDetailModule,
  FacialDetailSettings,
  Framing,
  FrequencySeparationSettings,
  Hue,
  LipstickFinish,
  LipstickShade,
  PresetConfig,
  RelightPreset,
  RelightSettings,
  RestoreMode,
  RestoreSettings,
  SubjectRoleOverride,
  WorkbenchRecipe,
} from "../types/api";

type ColorScope = "color" | "subject" | "background" | "clothing";
type GradeTab = "tone" | "regions" | "lutMatch" | "brushFrame";
type PresetTierFilter = "all" | "natural" | "studio" | "flagship" | "child";
type NumberField<T> = { [K in keyof T]-?: T[K] extends number ? K : never }[keyof T];
type RangeSpec<K> = {
  field: K;
  label: string;
  min: number;
  max: number;
  step?: number;
  scale?: number;
  defaultValue?: number;
  hint?: string;
};

type NumericFaceField = {
  [K in keyof FaceRetouchOverrides]-?: Exclude<FaceRetouchOverrides[K], undefined> extends number ? K : never;
}[keyof FaceRetouchOverrides];
type PortraitField = NumericFaceField | "warmth_shift" | "highlight_recovery" | "shadow_lift";

function getPresetTitle(preset?: PresetConfig | null, fallbackName?: string): string {
  if (!preset) return localizePresetName(fallbackName, fallbackName);
  return localizePresetName(preset.name, preset.display_name);
}

const SKIN_WHITENING_SPECS: RangeSpec<PortraitField>[] = [
  { field: "skin_whitening", label: "自适应美白", min: 0, max: 1, hint: "基于 ITA° 与 L* 肤色诊断的自适应提亮" },
  { field: "skin_tone_unify", label: "局部肤色统一", min: 0, max: 1, hint: "温和匀净斑驳肤色与色块" },
  { field: "neutral_gray", label: "中性灰匀肤", min: 0, max: 1, hint: "商业级保留毛孔微结构光影匀肤" },
  { field: "body_skin_tone", label: "全身肤色统一", min: 0, max: 1, hint: "头颈与裸露肢体肤色联动对齐" },
  { field: "blemish_removal", label: "智能祛瑕疵", min: 0, max: 1 },
  { field: "skin_smoothing", label: "纹理磨皮", min: 0, max: 1 },
  { field: "preserve_texture", label: "保留皮肤纹理", min: 0.72, max: 1, defaultValue: 0.92 },
  { field: "body_skin_smoothing", label: "身体磨皮", min: 0, max: 1 },
  { field: "body_skin_evenness", label: "身体匀肤", min: 0, max: 1 },
];

const SKIN_GLOBAL_TONE_SPECS: RangeSpec<PortraitField>[] = [
  { field: "warmth_shift", label: "肤色冷暖", min: -1, max: 1 },
  { field: "highlight_recovery", label: "面部高光恢复", min: 0, max: 1, hint: "柔和压回额头与鼻梁过曝高光" },
  { field: "shadow_lift", label: "肤色暗部提亮", min: 0, max: 1 },
];

const WRINKLE_MAKEUP_SPECS: RangeSpec<PortraitField>[] = [
  { field: "eye_bag_removal", label: "眼袋与黑眼圈", min: 0, max: 1 },
  { field: "fine_wrinkle_removal", label: "祛细纹与笑纹", min: 0, max: 1 },
  { field: "nasolabial_fold", label: "淡化法令纹", min: 0, max: 1 },
  { field: "smile_line_sculpt", label: "括号纹与面中塑形", min: 0, max: 1 },
  { field: "double_chin_removal", label: "淡化双下巴", min: 0, max: 1, hint: "自然提拉下颌线并柔和颌下阴影" },
  { field: "neck_wrinkle_removal", label: "淡化颈纹", min: 0, max: 1, hint: "定向柔化水平颈纹，保留锁骨光影" },
  { field: "shine_removal", label: "祛油光", min: 0, max: 1 },
  { field: "eyeglass_glare_removal", label: "眼镜去反光", min: 0, max: 1, hint: "消除镜片反光并完整保护镜框与瞳孔" },
  { field: "under_eye_cleanup", label: "提亮眼下", min: 0, max: 1 },
  { field: "dodge_burn", label: "面部立体光影", min: 0, max: 1 },
  { field: "eye_white", label: "提亮眼白", min: 0, max: 1 },
  { field: "teeth_whitening", label: "牙齿提亮", min: 0, max: 1 },
  { field: "lip_color", label: "自然润唇", min: 0, max: 1 },
  { field: "eyebrow_detail", label: "眉毛清晰度", min: 0, max: 1 },
  { field: "hair_part_fill", label: "发缝填补", min: 0, max: 1, hint: "柔和收窄头顶过宽发缝，保持发丝自然" },
  { field: "hair_shine", label: "发丝光泽", min: 0, max: 1, hint: "顺发丝走向提亮天使光环层次" },
  { field: "underarm_cleanup", label: "腋下暗影柔化", min: 0, max: 1 },
  { field: "clothing_dewrinkle", label: "衣物高频去褶", min: 0, max: 1, hint: "保护印花与织物纹路" },
];

const FACIAL_DETAILS: { field: keyof FacialDetailSettings; label: string }[] = [
  { field: "flyaway_removal", label: "祛额前碎发" },
  { field: "outer_flyaway_removal", label: "祛外轮廓飞丝" },
  { field: "teeth_whitening", label: "自然牙齿美白" },
  { field: "catchlight", label: "眼神光提亮" },
];

const FACE_RESHAPE_SPECS: RangeSpec<PortraitField>[] = [
  { field: "eye_size", label: "眼睛大小", min: -1, max: 1 },
  { field: "eye_distance", label: "眼距微调", min: -1, max: 1, hint: "平顶平移保持瞳孔圆度不变形" },
  { field: "nose_width", label: "鼻翼宽窄", min: -1, max: 1 },
  { field: "mouth_width", label: "嘴部宽窄", min: -1, max: 1 },
  { field: "smile_lift", label: "微笑唇角", min: 0, max: 1, hint: "自然轻提嘴角不露假齿" },
  { field: "smooth_face_contour", label: "流畅轮廓", min: 0, max: 1, hint: "抚平颧弓外凸与下颌拐角，塑造流畅鹅蛋弧线" },
  { field: "jaw_slim", label: "下颌收窄", min: 0, max: 1 },
  { field: "cheekbone_slim", label: "瘦颧骨", min: 0, max: 1, hint: "柔和内收两侧颧弓" },
  { field: "chin_length", label: "下巴长短", min: -1, max: 1 },
  { field: "face_scale", label: "整体小脸", min: -1, max: 1, hint: "克制微调面部整体比例" },
  { field: "hairline_height", label: "发际线高低", min: -1, max: 1, hint: "负值自然收敛高额头" },
  { field: "hair_volume", label: "高颅顶蓬松", min: 0, max: 1, hint: "自然增高颅顶与头包脸轮廓" },
];

const LIPSTICK_SHADE_OPTIONS: Array<{ id: LipstickShade; label: string; color: string }> = [
  { id: "bean_paste", label: "温柔豆沙", color: "#bd575e" },
  { id: "peach", label: "清透蜜桃", color: "#de7366" },
  { id: "crimson", label: "复古正红", color: "#ba212e" },
  { id: "brick_red", label: "高级砖红", color: "#ab3629" },
];

const LIPSTICK_FINISH_OPTIONS: Array<{ id: LipstickFinish; label: string }> = [
  { id: "satin", label: "柔润缎面" },
  { id: "matte", label: "丝绒哑光" },
  { id: "gloss", label: "玻璃水光" },
];

const SUBJECT_ROLE_OPTIONS: Array<{ id: SubjectRoleOverride; label: string }> = [
  { id: "auto", label: "AI 自动识别" },
  { id: "child", label: "幼童（强护肤禁用液化）" },
  { id: "female", label: "女性（标准人像精修）" },
  { id: "male", label: "男性（护胡茬、防女妆）" },
  { id: "senior", label: "长辈（克制保留岁月纹）" },
];

const BACKDROP_SWATCHES: Array<{ label: string; color: string }> = [
  { label: "影棚高级灰", color: "#E6E9EE" },
  { label: "纯白证件", color: "#F6F7F9" },
  { label: "证件天蓝", color: "#4378B8" },
  { label: "复古暖咖", color: "#8C7462" },
  { label: "低奢炭黑", color: "#23262B" },
];

const BLUSH_SHADE_OPTIONS: Array<{ id: BlushShade; label: string; color: string }> = [
  { id: "peach", label: "蜜桃元气", color: "#ed8f7d" },
  { id: "rose", label: "玫瑰粉韵", color: "#e37591" },
  { id: "apricot", label: "暖调杏橘", color: "#f09e6e" },
  { id: "berry", label: "微醺莓果", color: "#c2597a" },
];

const BODY_RESHAPE_SPECS: RangeSpec<PortraitField>[] = [
  { field: "head_scale", label: "头部大小", min: -1, max: 1 },
  { field: "shoulder_width", label: "肩宽", min: -1, max: 1 },
  { field: "waist_slim", label: "收腰", min: 0, max: 1 },
  { field: "arm_slim", label: "瘦手臂", min: 0, max: 1 },
  { field: "hip_width", label: "胯宽", min: -1, max: 1 },
  { field: "leg_slim", label: "瘦腿", min: 0, max: 1 },
  { field: "leg_length", label: "拉长腿部", min: -1, max: 1 },
];

const TONE: RangeSpec<NumberField<ColorAdjustments>>[] = [
  { field: "exposure", label: "曝光 (EV)", min: -4, max: 4, step: 0.05, scale: 1 },
  { field: "contrast", label: "对比度", min: -1, max: 1 },
  { field: "highlights", label: "高光", min: -1, max: 1 },
  { field: "shadows", label: "阴影", min: -1, max: 1 },
  { field: "whites", label: "白色色阶", min: -1, max: 1 },
  { field: "blacks", label: "黑色色阶", min: -1, max: 1 },
];

const LEVELS: RangeSpec<NumberField<ColorAdjustments>>[] = [
  { field: "black_point", label: "黑点", min: 0, max: 0.45 },
  { field: "white_point", label: "白点", min: 0.55, max: 1, defaultValue: 1 },
  { field: "gamma", label: "伽马", min: 0.5, max: 2, scale: 1, defaultValue: 1 },
];

const COLOR: RangeSpec<NumberField<ColorAdjustments>>[] = [
  { field: "temperature", label: "色温", min: -1, max: 1 },
  { field: "tint", label: "色调", min: -1, max: 1 },
  { field: "vibrance", label: "自然饱和度", min: -1, max: 1 },
  { field: "saturation", label: "饱和度", min: -1, max: 1 },
];

const DETAIL: RangeSpec<keyof DetailAdjustments>[] = [
  { field: "clarity", label: "结构清晰度", min: -1, max: 1 },
  { field: "sharpening", label: "质感锐化", min: 0, max: 1 },
  { field: "noise_reduction", label: "明度降噪", min: 0, max: 1 },
  { field: "grain", label: "胶片颗粒", min: 0, max: 1 },
];

const RELIGHT_PRESETS: ReadonlyArray<{ id: RelightPreset; label: string; hint: string }> = [
  { id: "none", label: "关闭", hint: "保持原片自然光影" },
  { id: "studio_left", label: "左侧棚拍", hint: "左侧 45° 八角柔光箱主光" },
  { id: "studio_right", label: "右侧棚拍", hint: "右侧 45° 八角柔光箱主光" },
  { id: "top_rim", label: "顶逆轮廓", hint: "发丝与肩线顶部轮廓光" },
  { id: "warm_sunset", label: "暖金夕阳", hint: "侧逆暖金日落光效与微暖色温" },
  { id: "soft_fill", label: "柔和补面", hint: "逆光人像低频阴影柔和补光" },
];

const RESTORE_MODES: ReadonlyArray<{ id: RestoreMode; label: string }> = [
  { id: "off", label: "关闭" },
  { id: "denoise", label: "AI 高保真去噪" },
  { id: "deblur", label: "AI 轻微去模糊" },
];

const HUES: { key: Hue; label: string; color: string }[] = [
  { key: "red", label: "红", color: "#d66864" },
  { key: "orange", label: "橙", color: "#da9256" },
  { key: "yellow", label: "黄", color: "#d2ba55" },
  { key: "green", label: "绿", color: "#68b574" },
  { key: "aqua", label: "青", color: "#52b4b4" },
  { key: "blue", label: "蓝", color: "#688fd8" },
  { key: "purple", label: "紫", color: "#9c7bd2" },
  { key: "magenta", label: "洋红", color: "#c974a4" },
];

const ASPECT_RATIOS: Framing["aspect_ratio"][] = ["free", "original", "1:1", "3:2", "2:3", "4:3", "3:4", "4:5", "16:9"];
const DEFAULT_LIQUIFY_STATE: LiquifyEditorState = {
  active: false,
  mode: "push",
  radius: 0.06,
  strength: 0.45,
  showFreezeMask: true,
};
const DEFAULT_DODGE_BURN_STATE: DodgeBurnEditorState = {
  active: false,
  mode: "dodge",
  range: "midtones",
  radius: 0.04,
  feather: 0.65,
  flow: 0.35,
  showOverlay: true,
};

export function classifyPresetTier(preset: PresetConfig): { id: Exclude<PresetTierFilter, "all">; label: string } {
  if (preset.name === "commercial_portrait") return { id: "flagship", label: "商业旗舰" };
  if (preset.name === "child_safe") return { id: "child", label: "护童" };
  if (!preset.child_safe) return { id: "studio", label: "影棚质感" };
  return { id: "natural", label: "真实自然" };
}

function FaceAvatar({
  previewSrc,
  box,
  index,
}: {
  previewSrc?: string;
  box: FaceRegion;
  index: number;
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [drawn, setDrawn] = useState(false);

  useEffect(() => {
    setDrawn(false);
    if (!previewSrc || !canvasRef.current) return;
    let active = true;
    const img = new Image();
    img.onload = () => {
      if (!active || !canvasRef.current) return;
      const ctx = canvasRef.current.getContext("2d");
      if (!ctx) return;
      const iw = img.naturalWidth;
      const ih = img.naturalHeight;
      if (iw <= 0 || ih <= 0) return;
      const cx = (box.x + box.width * 0.5) * iw;
      const cy = (box.y + box.height * 0.48) * ih;
      const side = Math.max(16, Math.max(box.width * iw, box.height * ih) * 1.45);
      const sx = Math.max(0, Math.min(iw - side, cx - side * 0.5));
      const sy = Math.max(0, Math.min(ih - side, cy - side * 0.5));
      const sw = Math.min(iw - sx, side);
      const sh = Math.min(ih - sy, side);
      ctx.clearRect(0, 0, 72, 72);
      ctx.drawImage(img, sx, sy, sw, sh, 0, 0, 72, 72);
      setDrawn(true);
    };
    img.src = previewSrc;
    return () => { active = false; };
  }, [box.height, box.width, box.x, box.y, previewSrc]);

  return (
    <span className="face-avatar-box">
      <canvas ref={canvasRef} width={72} height={72} className={drawn ? "is-ready" : ""} aria-hidden="true" />
      {!drawn && <span className="face-avatar-fallback">{index + 1}</span>}
    </span>
  );
}

interface EditWorkbenchProps {
  recipe: WorkbenchRecipe;
  presetDefaults: WorkbenchRecipe;
  presets: PresetConfig[];
  presetThumbnails?: Record<string, string>;
  presetThumbnailsLoading?: boolean;
  onSelectPreset: (name: string) => void;
  onChange: (recipe: WorkbenchRecipe, label?: string) => void;
  onReset: () => void;
  historyEntries: EditHistoryEntry[];
  historyIndex: number;
  onHistorySelect: (index: number) => void;
  presetLibraryControls: ReactNode;
  colorMatchControls: ReactNode;
  histogram?: number[];
  previewImage?: string;
  faceRegions: FaceRegion[];
  faceDiagnostics?: FaceDiagnostic[];
  bodyFaceIndices: Array<number | null>;
  bodyToneAvailable: boolean;
  selectedFace: number | null;
  geometryAvailable: boolean;
  onSelectFace: (faceIndex: number | null) => void;
  localEditorState: LocalEditorState;
  onLocalEditorState: (patch: Partial<LocalEditorState>) => void;
  onLocalSettings: (settings: EditSettings, label?: string) => void;
  manualRepair: ManualRepairActions;
  previewReady: boolean;
  clothingCoverage: number | null;
  clothingMaskAvailable: boolean;
  showClothingMask: boolean;
  onShowClothingMask: (visible: boolean) => void;
  syncAvailableCount: number;
  onOpenSync: () => void;
  onGoDelivery: () => void;
  brushFocusRequest?: number;
  wbEyedropperActive?: boolean;
  onToggleWbEyedropper?: () => void;
  cropMode?: boolean;
  onToggleCropMode?: () => void;
  liquifyState?: LiquifyEditorState;
  onLiquifyState?: (patch: Partial<LiquifyEditorState>) => void;
  onUndoLiquify?: () => void;
  onUndoFreeze?: () => void;
  onClearLiquify?: () => void;
  onClearFreeze?: () => void;
  dodgeBurnState?: DodgeBurnEditorState;
  onDodgeBurnState?: (patch: Partial<DodgeBurnEditorState>) => void;
  onUndoDodgeBurn?: () => void;
  onClearDodgeBurn?: () => void;
  freqSepState?: FrequencySeparationEditorState;
  onFreqSepState?: (patch: Partial<FrequencySeparationEditorState>) => void;
  onUpdateFreqSepConfig?: (patch: Partial<Pick<FrequencySeparationSettings, "method" | "split_radius" | "radius_px">>, label: string) => void;
  onUndoFreqSepLow?: () => void;
  onUndoFreqSepHigh?: () => void;
  onClearFreqSep?: () => void;
  acceleration?: AccelerationStatus | null;
  onOpenModelCenter?: () => void;
  virtualCopies?: VirtualCopy[];
  activeVirtualCopyId?: string;
  onCreateVirtualCopy?: () => void;
  onSelectVirtualCopy?: (copyId: string) => void;
  onRenameVirtualCopy?: (copyId: string, name: string) => void;
  onDeleteVirtualCopy?: (copyId: string) => void;
}

export function EditWorkbench({
  recipe,
  presetDefaults,
  presets,
  presetThumbnails,
  presetThumbnailsLoading = false,
  onSelectPreset,
  onChange,
  onReset,
  historyEntries,
  historyIndex,
  onHistorySelect,
  presetLibraryControls,
  colorMatchControls,
  histogram,
  previewImage,
  faceRegions,
  faceDiagnostics = [],
  bodyFaceIndices,
  bodyToneAvailable,
  selectedFace,
  geometryAvailable,
  onSelectFace,
  localEditorState,
  onLocalEditorState,
  onLocalSettings,
  manualRepair,
  previewReady,
  clothingCoverage,
  clothingMaskAvailable,
  showClothingMask,
  onShowClothingMask,
  syncAvailableCount,
  onOpenSync,
  onGoDelivery,
  brushFocusRequest = 0,
  wbEyedropperActive = false,
  onToggleWbEyedropper,
  cropMode = false,
  onToggleCropMode,
  liquifyState = DEFAULT_LIQUIFY_STATE,
  onLiquifyState,
  onUndoLiquify,
  onUndoFreeze,
  onClearLiquify,
  onClearFreeze,
  dodgeBurnState = DEFAULT_DODGE_BURN_STATE,
  onDodgeBurnState,
  onUndoDodgeBurn,
  onClearDodgeBurn,
  freqSepState = DEFAULT_FREQ_SEP_STATE,
  onFreqSepState,
  onUpdateFreqSepConfig,
  onUndoFreqSepLow,
  onUndoFreqSepHigh,
  onClearFreqSep,
  acceleration = null,
  onOpenModelCenter,
  virtualCopies,
  activeVirtualCopyId,
  onCreateVirtualCopy,
  onSelectVirtualCopy,
  onRenameVirtualCopy,
  onDeleteVirtualCopy,
}: EditWorkbenchProps) {
  const [tierFilter, setTierFilter] = useState<PresetTierFilter>("all");
  const [gradeTab, setGradeTab] = useState<GradeTab>("tone");
  const [scope, setScope] = useState<ColorScope>("color");
  const [hue, setHue] = useState<Hue>("blue");
  const [editingCopyId, setEditingCopyId] = useState<string | null>(null);
  const [editingCopyName, setEditingCopyName] = useState("");
  const scrollRef = useRef<HTMLDivElement>(null);
  const gradeDetailsRef = useRef<HTMLDetailsElement>(null);

  useEffect(() => {
    if (brushFocusRequest <= 0) return;
    setGradeTab("brushFrame");
    if (gradeDetailsRef.current) {
      gradeDetailsRef.current.open = true;
      gradeDetailsRef.current.scrollIntoView({ block: "nearest", behavior: "smooth" });
    }
  }, [brushFocusRequest]);

  const prevLocalSyncRef = useRef<LocalBrushSyncState>({
    inBrushTab: gradeTab === "brushFrame",
    layerId: localEditorState.layerId,
    repairTool: manualRepair.state.tool,
  });

  useEffect(() => {
    const prev = prevLocalSyncRef.current;
    const next = {
      inBrushTab: gradeTab === "brushFrame",
      layerId: localEditorState.layerId,
      repairTool:
        manualRepair.state.tool
        ?? (liquifyState.active ? "liquify" : null)
        ?? (dodgeBurnState.active ? "dodge_burn" : null)
        ?? (freqSepState.active ? "frequency_separation" : null)
        ?? (cropMode ? "crop" : null),
    };
    prevLocalSyncRef.current = next;
    const desired = resolveLocalBrushToolActive(prev, next, localEditorState.toolActive);
    if (desired !== undefined && desired !== localEditorState.toolActive) {
      onLocalEditorState({ toolActive: desired });
    }
  }, [cropMode, dodgeBurnState.active, freqSepState.active, gradeTab, liquifyState.active, localEditorState.layerId, localEditorState.toolActive, manualRepair.state.tool, onLocalEditorState]);

  const settings = recipe.adjustments;
  const defaultSettings = presetDefaults.adjustments;
  const color = settings[scope];
  const defaultColor = defaultSettings[scope];
  const band = { hue: 0, saturation: 0, lightness: 0, saturation_limit: 1, ...color.hsl[hue] };
  const defaultBand = { hue: 0, saturation: 0, lightness: 0, saturation_limit: 1, ...defaultColor.hsl[hue] };
  const peak = histogram ? Math.max(...histogram, 1) : 1;

  const filteredPresets = useMemo(
    () => presets.filter((preset) => tierFilter === "all" || classifyPresetTier(preset).id === tierFilter),
    [presets, tierFilter],
  );
  const activePresetMeta = presets.find((preset) => preset.name === recipe.preset);

  const updateColor = (partial: Partial<ColorAdjustments>, label = "Color") =>
    onChange({ ...recipe, adjustments: { ...settings, [scope]: { ...color, ...partial } } }, label);
  const updateFraming = (partial: Partial<Framing>, label = "Framing") =>
    onChange({ ...recipe, adjustments: { ...settings, framing: { ...settings.framing, ...partial } } }, label);
  const updateFacial = (field: keyof FacialDetailSettings, partial: Partial<FacialDetailModule>) =>
    onChange({
      ...recipe,
      adjustments: {
        ...settings,
        facial_details: {
          ...settings.facial_details,
          [field]: { ...settings.facial_details[field], ...partial },
        },
      },
    }, "Portrait details");
  const updateBand = (key: keyof typeof band, value: number) =>
    updateColor({ hsl: { ...color.hsl, [hue]: { ...band, [key]: value } } }, `HSL ${hue} ${key}`);

  const colorSliders = (specs: RangeSpec<NumberField<ColorAdjustments>>[]) =>
    specs.map(({ field, ...range }) => (
      <OpticalSlider
        key={field}
        {...range}
        defaultValue={defaultColor[field]}
        value={color[field]}
        onChange={(value) => updateColor({ [field]: value }, range.label)}
      />
    ));

  const currentFaceEdit = selectedFace === null
    ? undefined
    : recipe.face_edits.find((edit) => edit.face_index === selectedFace);
  const geometryEnabled = geometryAvailable && recipe.strength_overrides.allow_face_reshape;
  const bodyGeometryEnabled = geometryAvailable && recipe.strength_overrides.allow_body_reshape;
  const bodyUnavailable = selectedFace !== null && bodyFaceIndices.length > 0 && !bodyFaceIndices.includes(selectedFace);
  const hasBodyToneSubject = selectedFace === null
    ? bodyFaceIndices.some((index) => index !== null)
    : bodyFaceIndices.includes(selectedFace);
  const bodyToneDisabled = !bodyToneAvailable || (previewReady && !hasBodyToneSubject);

  const isGlobalOnlyPortraitField = (field: PortraitField): field is "warmth_shift" | "highlight_recovery" | "shadow_lift" =>
    field === "warmth_shift" || field === "highlight_recovery" || field === "shadow_lift";

  const portraitValue = (field: PortraitField): number => {
    if (selectedFace !== null && !isGlobalOnlyPortraitField(field)) {
      return currentFaceEdit?.overrides[field] ?? recipe.strength_overrides[field] ?? 0;
    }
    return recipe.strength_overrides[field] ?? 0;
  };

  const portraitDefault = (field: PortraitField): number => {
    if (selectedFace !== null && !isGlobalOnlyPortraitField(field)) {
      return recipe.strength_overrides[field] ?? 0;
    }
    return presetDefaults.strength_overrides[field] ?? 0;
  };

  const currentLipstickShade: LipstickShade =
    (selectedFace !== null ? currentFaceEdit?.overrides.lipstick_shade : undefined)
    ?? recipe.strength_overrides.lipstick_shade
    ?? "bean_paste";

  const currentLipstickFinish: LipstickFinish =
    (selectedFace !== null ? currentFaceEdit?.overrides.lipstick_finish : undefined)
    ?? recipe.strength_overrides.lipstick_finish
    ?? "satin";

  const currentBlushShade: BlushShade =
    (selectedFace !== null ? currentFaceEdit?.overrides.blush_shade : undefined)
    ?? recipe.strength_overrides.blush_shade
    ?? "peach";

  const updateShade = <K extends "lipstick_shade" | "lipstick_finish" | "blush_shade">(
    field: K,
    value: NonNullable<FaceRetouchOverrides[K]>,
    label: string,
  ) => {
    if (selectedFace !== null) {
      onChange(setFaceStrength(recipe, selectedFace, field, value), `人物 ${selectedFace + 1} ${label}`);
    } else {
      onChange({ ...recipe, strength_overrides: { ...recipe.strength_overrides, [field]: value } }, label);
    }
  };

  const updatePortrait = (field: PortraitField, value: number, label: string) => {
    if (selectedFace !== null && !isGlobalOnlyPortraitField(field)) {
      onChange(setFaceStrength(recipe, selectedFace, field, value), `人物 ${selectedFace + 1} ${label}`);
    } else {
      onChange({ ...recipe, strength_overrides: { ...recipe.strength_overrides, [field]: value } }, label);
    }
  };

  const resetPortraitField = (field: PortraitField, label: string) => {
    if (selectedFace !== null && !isGlobalOnlyPortraitField(field)) {
      onChange(clearFaceStrengthField(recipe, selectedFace, field), `恢复人物 ${selectedFace + 1} ${label}`);
    } else {
      const def = presetDefaults.strength_overrides[field];
      onChange({ ...recipe, strength_overrides: { ...recipe.strength_overrides, [field]: def } }, `恢复默认 ${label}`);
    }
  };

  const renderPortraitSpecs = (specs: RangeSpec<PortraitField>[]) =>
    specs.map(({ field, max, ...range }) => {
      const boundedMax =
        !geometryAvailable && field === "skin_smoothing" ? 0.35
          : !geometryAvailable && (field === "fine_wrinkle_removal" || field === "smile_line_sculpt") ? 0.45
            : !geometryAvailable && field === "skin_whitening" ? 0.25
              : max;
      const disabled =
        field === "body_skin_tone" ? bodyToneDisabled
          : (field === "body_skin_smoothing" || field === "body_skin_evenness" || field === "underarm_cleanup" || BODY_RESHAPE_SPECS.some((b) => b.field === field)) ? bodyUnavailable
            : false;
      const defaultVal = Math.min(boundedMax, portraitDefault(field));
      const val = Math.min(boundedMax, portraitValue(field));
      return (
        <OpticalSlider
          key={field}
          {...range}
          max={boundedMax}
          defaultValue={defaultVal}
          value={val}
          disabled={disabled}
          onChange={(value) => updatePortrait(field, value, range.label)}
          onResetDefault={() => resetPortraitField(field, range.label)}
        />
      );
    });

  const diagMap = useMemo(() => {
    const map = new Map<number, FaceDiagnostic>();
    for (const item of faceDiagnostics) map.set(item.face_index, item);
    return map;
  }, [faceDiagnostics]);

  const activeDiagnostic = selectedFace !== null ? diagMap.get(selectedFace) : faceDiagnostics[0];
  const activePresetTitle = getPresetTitle(activePresetMeta, recipe.preset);

  return (
    <section className="edit-workbench accordion-workbench" aria-label="人像精修控制台">
      <div className="adjustments-head">
        <div className="section-header-row">
          <div className="inspector-heading-group">
            <h2 className="inspector-title">人像精修台</h2>
            <span className="preset-badge-pill">{activePresetTitle}</span>
          </div>
          <div className="edit-history-actions">
            <button
              type="button"
              className="icon-tool-btn"
              onClick={onReset}
              title="重置当前预设全部参数"
              aria-label="重置全部参数"
            >
              <RotateCcw size={14} aria-hidden="true" />
            </button>
          </div>
        </div>
        {historyEntries.length > 1 && (
          <select
            className="edit-history-select"
            aria-label="调节历史"
            value={historyIndex}
            onChange={(event) => onHistorySelect(Number(event.target.value))}
          >
            {historyEntries.map((entry, index) => (
              <option key={entry.id} value={index}>{index + 1}. {entry.label}</option>
            ))}
          </select>
        )}
        {virtualCopies && virtualCopies.length > 0 && onCreateVirtualCopy && onSelectVirtualCopy && (
          <div className="vc-bar" aria-label="同图虚拟副本（A/B 风格快照）">
            <div className="vc-bar-head">
              <span className="vc-bar-title">
                <Layers size={11} aria-hidden="true" /> 虚拟副本 (A/B)
              </span>
              <button
                type="button"
                className="btn btn-glass btn-xs vc-add-btn"
                disabled={virtualCopies.length >= 12}
                title="以当前手调参数派生轻量虚拟副本（绝不复制原片文件）"
                onClick={onCreateVirtualCopy}
              >
                <Plus size={11} aria-hidden="true" /> 新建副本
              </button>
            </div>
            <div className="vc-pills" role="tablist" aria-label="虚拟副本切换条">
              {virtualCopies.map((copy) => {
                const isActive = copy.id === activeVirtualCopyId;
                const isEditing = editingCopyId === copy.id;
                if (isEditing) {
                  return (
                    <form
                      key={copy.id}
                      className="vc-rename-form"
                      onSubmit={(event) => {
                        event.preventDefault();
                        if (editingCopyName.trim()) {
                          onRenameVirtualCopy?.(copy.id, editingCopyName.trim());
                        }
                        setEditingCopyId(null);
                      }}
                    >
                      <input
                        type="text"
                        aria-label="重命名虚拟副本"
                        value={editingCopyName}
                        maxLength={48}
                        autoFocus
                        onChange={(event) => setEditingCopyName(event.target.value)}
                        onKeyDown={(event) => {
                          if (event.key === "Escape") setEditingCopyId(null);
                        }}
                      />
                      <button type="submit" className="vc-mini-action" aria-label="确认重命名">
                        <Check size={11} aria-hidden="true" />
                      </button>
                      <button
                        type="button"
                        className="vc-mini-action"
                        aria-label="取消重命名"
                        onClick={() => setEditingCopyId(null)}
                      >
                        <X size={11} aria-hidden="true" />
                      </button>
                    </form>
                  );
                }
                return (
                  <div
                    key={copy.id}
                    className={`vc-pill ${isActive ? "is-active" : ""}`}
                    role="tab"
                    aria-selected={isActive}
                  >
                    <button
                      type="button"
                      className="vc-pill-label"
                      title={`切换到「${copy.name}」· 双击重命名`}
                      onClick={() => onSelectVirtualCopy(copy.id)}
                      onDoubleClick={() => {
                        setEditingCopyId(copy.id);
                        setEditingCopyName(copy.name);
                      }}
                    >
                      {copy.name}
                    </button>
                    {isActive && onRenameVirtualCopy && (
                      <button
                        type="button"
                        className="vc-mini-action"
                        aria-label={`重命名 ${copy.name}`}
                        title="重命名副本"
                        onClick={(event) => {
                          event.stopPropagation();
                          setEditingCopyId(copy.id);
                          setEditingCopyName(copy.name);
                        }}
                      >
                        <Pencil size={10} aria-hidden="true" />
                      </button>
                    )}
                    {virtualCopies.length > 1 && onDeleteVirtualCopy && (
                      <button
                        type="button"
                        className="vc-mini-action is-danger"
                        aria-label={`删除 ${copy.name}`}
                        title="删除虚拟副本"
                        onClick={(event) => {
                          event.stopPropagation();
                          onDeleteVirtualCopy(copy.id);
                        }}
                      >
                        <Trash2 size={10} aria-hidden="true" />
                      </button>
                    )}
                  </div>
                );
              })}
            </div>
          </div>
        )}
      </div>

      <div className="adjustments-content" ref={scrollRef}>
        {/* 风格预设 */}
        <details className="edit-details panel-section workbench-preset" open>
          <summary>
            <span className="summary-title-text">风格预设</span>
            <small>{activePresetTitle}</small>
          </summary>
          <div className="preset-tier-tabs" role="group" aria-label="预设分档筛选">
            {([
              ["all", "全部"],
              ["natural", "真实自然"],
              ["studio", "影棚质感"],
              ["flagship", "商业旗舰"],
              ["child", "护童"],
            ] as const).map(([key, label]) => (
              <button
                key={key}
                type="button"
                aria-pressed={tierFilter === key}
                onClick={() => setTierFilter(key)}
              >
                {label}
              </button>
            ))}
          </div>
          <div className="preset-grid" role="group" aria-label="内置人像预设">
            {filteredPresets.map((preset) => {
              const tier = classifyPresetTier(preset);
              const thumbUrl = presetThumbnails?.[preset.name];
              const isCurrent = recipe.preset === preset.name;
              const title = getPresetTitle(preset);
              return (
                <button
                  type="button"
                  key={preset.name}
                  className={`preset-tile ${thumbUrl ? "has-thumb" : ""} ${isCurrent ? "active" : ""}`}
                  aria-pressed={isCurrent}
                  title={`${title} (${preset.display_name}) · ${preset.description}`}
                  onClick={() => onSelectPreset(preset.name)}
                >
                  <span className={`preset-thumb-frame ${!thumbUrl && presetThumbnailsLoading ? "is-loading" : ""}`}>
                    {thumbUrl ? (
                      <img src={thumbUrl} alt={`${title} 实时预览`} className="preset-thumb-img" />
                    ) : (
                      <span className={`preset-swatch swatch-${preset.name}`} aria-hidden="true" />
                    )}
                    <span className="preset-active-dot" aria-hidden="true" />
                    <span className="preset-caption">
                      <strong className="preset-name">{title}</strong>
                      <span className="preset-tier-sub">{tier.label}</span>
                    </span>
                  </span>
                </button>
              );
            })}
          </div>
          {presetLibraryControls}
        </details>

        {/* 人脸识别与肤色锚定 */}
        <details className="edit-details panel-section face-switcher-card" open>
          <summary>
            <span className="summary-title-text">人脸识别与肤色锚定</span>
            <small className="tnum">{faceRegions.length ? `${faceRegions.length} 张人脸` : "待检测"}</small>
          </summary>

          <div className="face-card-strip" role="group" aria-label="人物精修对象选择">
            <button
              type="button"
              className={`face-card face-card-all ${selectedFace === null ? "active" : ""}`}
              aria-pressed={selectedFace === null}
              onClick={() => onSelectFace(null)}
            >
              <span className="face-avatar-box face-avatar-all"><Sparkles size={15} aria-hidden="true" /></span>
              <span className="face-card-meta">
                <strong>全部人物</strong>
                <small>多脸肤色联动保护</small>
              </span>
              <span className="face-scope-tag">全局</span>
            </button>

            {faceRegions.map((region) => {
              const diag = diagMap.get(region.face_index);
              const hasOverride = recipe.face_edits.some((edit) => edit.face_index === region.face_index);
              return (
                <button
                  type="button"
                  key={region.face_index}
                  className={`face-card ${selectedFace === region.face_index ? "active" : ""}`}
                  aria-pressed={selectedFace === region.face_index}
                  onClick={() => onSelectFace(region.face_index)}
                >
                  <FaceAvatar previewSrc={previewImage} box={region} index={region.face_index} />
                  <span className="face-card-meta">
                    <strong>人物 {region.face_index + 1}{hasOverride ? " · 独立" : ""}</strong>
                    <small className="tnum">{diag ? `ITA ${diag.ita_deg}° · L* ${diag.l_med}` : "肤色采样就绪"}</small>
                  </span>
                </button>
              );
            })}
          </div>

          {activeDiagnostic && (
            <div className="ita-diagnostic-banner" role="status">
              <div className="ita-banner-main">
                <span className={`ita-tier-dot tier-${activeDiagnostic.skin_tone_tier}`} aria-hidden="true" />
                <strong>{activeDiagnostic.whitening_hint}</strong>
              </div>
              <span className="ita-banner-metrics tnum">
                ITA {activeDiagnostic.ita_deg}° · L* {activeDiagnostic.l_med} · {Math.round(activeDiagnostic.effective_whitening_gain * 100)}%
              </span>
            </div>
          )}

          <label className="geometry-toggle" title="大合影与亲子照自动分级：保护幼童、保护男士胡茬并抑制男性误施女妆，单人手调永远优先。">
            <input
              type="checkbox"
              checked={recipe.strength_overrides.auto_subject_adaptation === true}
              onChange={(event) => onChange({
                ...recipe,
                strength_overrides: {
                  ...recipe.strength_overrides,
                  auto_subject_adaptation: event.target.checked,
                },
              }, event.target.checked ? "开启智能人群适配" : "关闭智能人群适配")}
            />
            智能人群适配（护童 / 男士护胡茬去女妆）
          </label>

          {selectedFace !== null && (
            <label className="field">
              <span>人物 {selectedFace + 1} 属性覆盖</span>
              <select
                aria-label={`人物 ${selectedFace + 1} 属性覆盖`}
                value={currentFaceEdit?.overrides.subject_role_override ?? "auto"}
                onChange={(event) => {
                  const role = event.target.value as SubjectRoleOverride;
                  if (role === "auto") {
                    onChange(
                      clearFaceStrengthField(recipe, selectedFace, "subject_role_override"),
                      `人物 ${selectedFace + 1} 属性恢复自动`,
                    );
                  } else {
                    onChange(
                      setFaceStrength(recipe, selectedFace, "subject_role_override", role),
                      `人物 ${selectedFace + 1} 设为${SUBJECT_ROLE_OPTIONS.find((o) => o.id === role)?.label ?? role}`,
                    );
                  }
                }}
              >
                {SUBJECT_ROLE_OPTIONS.map((opt) => (
                  <option key={opt.id} value={opt.id}>{opt.label}</option>
                ))}
              </select>
            </label>
          )}

          {selectedFace !== null && currentFaceEdit && (
            <div className="face-override-actions">
              <span className="person-hint">当前调节仅针对人物 {selectedFace + 1} 生效</span>
              <button
                type="button"
                className="link-btn"
                onClick={() => onChange(clearFaceStrengths(recipe, selectedFace), `重置人物 ${selectedFace + 1}`)}
              >
                恢复全局参数
              </button>
            </div>
          )}
        </details>

        {/* 皮肤与自适应美白 */}
        <details className="edit-details panel-section" open>
          <summary>
            <span className="summary-title-text">皮肤与自适应美白</span>
            <small>双击复位</small>
          </summary>
          <div className="slider-stack">
            {renderPortraitSpecs(SKIN_WHITENING_SPECS)}
            {selectedFace === null && renderPortraitSpecs(SKIN_GLOBAL_TONE_SPECS)}
            {!bodyToneAvailable && (
              <div role="status" className="person-hint text-warn">
                全身肤色统一需要姿态模型 (pose_landmarker_full.task) 与分割模型就绪。
              </div>
            )}
          </div>
        </details>

        {/* 祛纹、护妆与细节 */}
        <details className="edit-details panel-section" open>
          <summary>
            <span className="summary-title-text">祛纹、护妆与细节</span>
            <small>护眼 · 酒窝</small>
          </summary>
          <div className="slider-stack">
            {renderPortraitSpecs(WRINKLE_MAKEUP_SPECS)}
            <div className="facial-detail-pack">
              {FACIAL_DETAILS.map(({ field, label }) => (
                <div className="facial-detail-control" key={field}>
                  <label className="detail-toggle">
                    <input
                      type="checkbox"
                      checked={settings.facial_details[field].enabled}
                      onChange={(event) => updateFacial(field, { enabled: event.target.checked })}
                    />
                    <span>{label}</span>
                  </label>
                  <OpticalSlider
                    label={`${label}强度`}
                    min={0}
                    max={1}
                    defaultValue={defaultSettings.facial_details[field].strength}
                    value={settings.facial_details[field].strength}
                    disabled={!settings.facial_details[field].enabled}
                    onChange={(value) => updateFacial(field, { strength: value })}
                  />
                </div>
              ))}
            </div>
          </div>
        </details>

        {/* 手调彩妆与立体修容 */}
        <details className="edit-details panel-section makeup-section">
          <summary>
            <span className="summary-title-text">手调彩妆与立体修容</span>
            <small>{selectedFace !== null ? `人物 ${selectedFace + 1}` : "保唇纹 · 贴肤"}</small>
          </summary>
          <div className="slider-stack">
            <OpticalSlider
              label="唇色增强"
              hint="保留原唇纹与高光不糊成油漆"
              min={0}
              max={1}
              defaultValue={portraitDefault("lipstick")}
              value={portraitValue("lipstick")}
              onChange={(val) => updatePortrait("lipstick", val, "唇色增强")}
              onResetDefault={() => resetPortraitField("lipstick", "唇色增强")}
            />
            <div className="makeup-shade-row" role="group" aria-label="唇彩色系">
              <span className="makeup-shade-label">唇彩色系</span>
              <div className="makeup-shade-chips">
                {LIPSTICK_SHADE_OPTIONS.map((opt) => (
                  <button
                    key={opt.id}
                    type="button"
                    className={`makeup-shade-chip ${currentLipstickShade === opt.id ? "active" : ""}`}
                    aria-pressed={currentLipstickShade === opt.id}
                    onClick={() => updateShade("lipstick_shade", opt.id, `唇色 ${opt.label}`)}
                  >
                    <span className="shade-swatch-dot" style={{ backgroundColor: opt.color }} aria-hidden="true" />
                    <span>{opt.label}</span>
                  </button>
                ))}
              </div>
            </div>

            <div className="makeup-shade-row" role="group" aria-label="口红质地">
              <span className="makeup-shade-label">口红质地</span>
              <div className="makeup-shade-chips">
                {LIPSTICK_FINISH_OPTIONS.map((opt) => (
                  <button
                    key={opt.id}
                    type="button"
                    className={`makeup-shade-chip ${currentLipstickFinish === opt.id ? "active" : ""}`}
                    aria-pressed={currentLipstickFinish === opt.id}
                    onClick={() => updateShade("lipstick_finish", opt.id, `口红质地 ${opt.label}`)}
                  >
                    <span>{opt.label}</span>
                  </button>
                ))}
              </div>
            </div>

            <OpticalSlider
              label="腮红提气色"
              hint="苹果肌精准落位羽化过渡"
              min={0}
              max={1}
              defaultValue={portraitDefault("blush")}
              value={portraitValue("blush")}
              onChange={(val) => updatePortrait("blush", val, "腮红提气色")}
              onResetDefault={() => resetPortraitField("blush", "腮红提气色")}
            />
            <div className="makeup-shade-row" role="group" aria-label="腮红色系">
              <span className="makeup-shade-label">腮红色系</span>
              <div className="makeup-shade-chips">
                {BLUSH_SHADE_OPTIONS.map((opt) => (
                  <button
                    key={opt.id}
                    type="button"
                    className={`makeup-shade-chip ${currentBlushShade === opt.id ? "active" : ""}`}
                    aria-pressed={currentBlushShade === opt.id}
                    onClick={() => updateShade("blush_shade", opt.id, `腮红 ${opt.label}`)}
                  >
                    <span className="shade-swatch-dot" style={{ backgroundColor: opt.color }} aria-hidden="true" />
                    <span>{opt.label}</span>
                  </button>
                ))}
              </div>
            </div>

            <OpticalSlider
              label="眼影加深立体"
              hint="仅沿上眼睑褶皱晕染，不遮睫毛与眼球"
              min={0}
              max={1}
              defaultValue={portraitDefault("eyeshadow")}
              value={portraitValue("eyeshadow")}
              onChange={(val) => updatePortrait("eyeshadow", val, "眼影加深立体")}
              onResetDefault={() => resetPortraitField("eyeshadow", "眼影加深立体")}
            />
            <OpticalSlider
              label="自然卧蚕提亮"
              hint="精准提亮下睑卧蚕，自动避开眼球与幼童"
              min={0}
              max={1}
              defaultValue={portraitDefault("aegyo_sal")}
              value={portraitValue("aegyo_sal")}
              onChange={(val) => updatePortrait("aegyo_sal", val, "自然卧蚕提亮")}
              onResetDefault={() => resetPortraitField("aegyo_sal", "自然卧蚕提亮")}
            />
            <OpticalSlider
              label="立体修容 / 鼻影高光"
              hint="柔光提亮鼻梁T区、轻压鼻侧与颧下阴影"
              min={0}
              max={1}
              defaultValue={portraitDefault("contour")}
              value={portraitValue("contour")}
              onChange={(val) => updatePortrait("contour", val, "立体修容")}
              onResetDefault={() => resetPortraitField("contour", "立体修容")}
            />
          </div>
        </details>

        {/* 五官与体态塑形 */}
        <details className="edit-details panel-section">
          <summary>
            <span className="summary-title-text">五官与体态塑形</span>
            <small className={geometryAvailable ? "tag-unlocked" : "tag-locked"}>
              {geometryAvailable ? <><Unlock size={11} aria-hidden="true" /> 已解锁</> : <><Lock size={11} aria-hidden="true" /> 护童锁定</>}
            </small>
          </summary>
          <div className="slider-stack">
            {!geometryAvailable && (
              <div className="child-safe-guard-box">
                <p className="person-hint">当前预设启用了 child_safe 保护锁，禁止面部与体型液化。成人照片可切换预设解锁：</p>
                <div className="guard-switch-btns">
                  <button type="button" className="btn btn-glass btn-xs" onClick={() => onSelectPreset("studio_portrait")}>
                    切换「影棚高定」
                  </button>
                  <button type="button" className="btn btn-glass btn-xs" onClick={() => onSelectPreset("commercial_portrait")}>
                    切换「商业旗舰」
                  </button>
                </div>
              </div>
            )}
            <label className="geometry-toggle" title="成人影棚/商业预设可用，儿童安全预设禁用。">
              <input
                type="checkbox"
                disabled={!geometryAvailable}
                checked={geometryEnabled}
                onChange={(event) => onChange({
                  ...recipe,
                  strength_overrides: { ...recipe.strength_overrides, allow_face_reshape: event.target.checked },
                }, "启用脸部塑形")}
              />
              启用成人脸部塑形
            </label>
            {geometryEnabled && (
              <div className="slider-stack">
                {renderPortraitSpecs(FACE_RESHAPE_SPECS)}
              </div>
            )}

            <label className="geometry-toggle" title="成人影棚/商业预设可用，儿童安全预设禁用。">
              <input
                type="checkbox"
                disabled={!geometryAvailable || bodyUnavailable}
                checked={bodyGeometryEnabled}
                onChange={(event) => onChange({
                  ...recipe,
                  strength_overrides: { ...recipe.strength_overrides, allow_body_reshape: event.target.checked },
                }, "启用体态塑形")}
              />
              启用成人体态塑形
            </label>
            {bodyGeometryEnabled && (
              <div className="slider-stack">
                {renderPortraitSpecs(BODY_RESHAPE_SPECS)}
              </div>
            )}
          </div>
        </details>

        {/* 光影调色与局部笔刷 */}
        <details ref={gradeDetailsRef} className="edit-details panel-section">
          <summary>
            <span className="summary-title-text">光影调色与局部笔刷</span>
            <small>HSL · 仿色 · 画笔</small>
          </summary>
          <div className="slider-stack">
            {histogram && (
              <div className="exposure-histogram" role="img" aria-label="亮度直方图">
                {histogram.map((value, index) => (
                  <span key={index} style={{ height: `${100 * Math.sqrt(value / peak)}%` }} />
                ))}
              </div>
            )}

            <div className="edit-tabs" role="group" aria-label="调色与工具分组">
              {([
                ["tone", "光影画质"],
                ["regions", "分区 HSL"],
                ["lutMatch", "LUT 仿色"],
                ["brushFrame", "画笔构图"],
              ] as const).map(([key, label]) => (
                <button
                  key={key}
                  type="button"
                  aria-pressed={gradeTab === key}
                  onClick={() => {
                    setGradeTab(key);
                    if (key !== "brushFrame" && manualRepair.state.tool) {
                      manualRepair.onState({ tool: null });
                    }
                  }}
                >
                  {label}
                </button>
              ))}
            </div>

            {(gradeTab === "tone" || gradeTab === "regions") && (
              <div className="edit-tabs edit-scopes" role="group" aria-label="调节区域">
                {(["color", "subject", "background", "clothing"] as const).map((name) => (
                  <button type="button" key={name} aria-pressed={scope === name} onClick={() => setScope(name)}>
                    {{ color: "全图", subject: "主体", background: "背景", clothing: "衣物" }[name]}
                  </button>
                ))}
              </div>
            )}

            {scope === "clothing" && (gradeTab === "tone" || gradeTab === "regions") && (
              <div className="semantic-clothing-controls">
                <div className={`person-hint ${clothingCoverage !== null && clothingCoverage < 0.001 ? "text-warn" : ""}`} role="status">
                  {clothingCoverage === null
                    ? "刷新预览以检测衣物区域。"
                    : clothingCoverage < 0.001
                      ? "未检测到可靠的衣物区域。"
                      : `衣物覆盖画面的 ${(clothingCoverage * 100).toFixed(1)}%。`}
                </div>
                <label className="geometry-toggle">
                  <input
                    type="checkbox"
                    aria-label="显示衣物蒙版"
                    disabled={!clothingMaskAvailable}
                    checked={showClothingMask}
                    onChange={(event) => onShowClothingMask(event.target.checked)}
                  />
                  显示衣物蒙版叠加
                </label>
              </div>
            )}

            {gradeTab === "tone" && (
              <div className="slider-stack">
                {scope === "background" && (
                  <>
                    <OpticalSlider
                      label="景深背景虚化"
                      min={0}
                      max={1}
                      defaultValue={defaultSettings.background_blur}
                      value={settings.background_blur}
                      onChange={(value) => onChange({ ...recipe, adjustments: { ...settings, background_blur: value } }, "背景虚化")}
                    />
                    <div className="ai-depth-panel">
                      <div className="ai-depth-panel-head">
                        <span className="ai-depth-panel-title">
                          <Cpu size={12} aria-hidden="true" /> 3D 景深引擎
                        </span>
                        {acceleration?.slots?.depth?.installed ? (
                          <span className="ai-mini-badge ready">
                            {acceleration.slots.depth.active_model_name || "3D 深度图就绪"}
                          </span>
                        ) : (
                          <button
                            type="button"
                            className="link-btn ai-inline-link"
                            onClick={onOpenModelCenter}
                          >
                            安装 Depth V2 3D 散景
                          </button>
                        )}
                      </div>
                      <div className="edit-tabs ai-engine-mode-tabs" role="group" aria-label="背景虚化模式">
                        <button
                          type="button"
                          aria-pressed={(settings.background_blur_mode ?? "depth_3d") === "depth_3d"}
                          onClick={() =>
                            onChange(
                              { ...recipe, adjustments: { ...settings, background_blur_mode: "depth_3d" } },
                              "切换 3D 光学景深",
                            )
                          }
                        >
                          3D 光学景深
                        </button>
                        <button
                          type="button"
                          aria-pressed={settings.background_blur_mode === "gaussian_2d"}
                          onClick={() =>
                            onChange(
                              { ...recipe, adjustments: { ...settings, background_blur_mode: "gaussian_2d" } },
                              "切换 2D 保护虚化",
                            )
                          }
                        >
                          2D 保护虚化
                        </button>
                      </div>
                      {(settings.background_blur_mode ?? "depth_3d") === "depth_3d" && (
                        <>
                          <label className="field-check ai-depth-autofocus">
                            <input
                              type="checkbox"
                              checked={settings.depth_auto_focus ?? true}
                              onChange={(event) =>
                                onChange(
                                  {
                                    ...recipe,
                                    adjustments: { ...settings, depth_auto_focus: event.target.checked },
                                  },
                                  event.target.checked ? "开启自动追焦主体" : "改为手动焦平面",
                                )
                              }
                            />
                            <span>自动追焦人像主体（关可手调焦平面）</span>
                          </label>
                          <OpticalSlider
                            label="焦平面深度"
                            min={0}
                            max={1}
                            step={0.01}
                            defaultValue={0.78}
                            disabled={settings.depth_auto_focus ?? true}
                            value={settings.depth_focal_plane ?? 0.78}
                            onChange={(value) =>
                              onChange(
                                { ...recipe, adjustments: { ...settings, depth_focal_plane: value } },
                                "调整焦平面深度",
                              )
                            }
                          />
                          <OpticalSlider
                            label="光圈渐进散景"
                            min={0}
                            max={1}
                            step={0.01}
                            defaultValue={0.65}
                            value={settings.depth_aperture ?? 0.65}
                            onChange={(value) =>
                              onChange(
                                { ...recipe, adjustments: { ...settings, depth_aperture: value } },
                                "调整光圈渐进强度",
                              )
                            }
                          />
                        </>
                      )}
                    </div>
                    {(() => {
                      const backdrop: BackdropSettings = {
                        ...defaultBackdropSettings(),
                        ...(settings.backdrop ?? {}),
                      };
                      const defaultBackdrop = defaultBackdropSettings();
                      const updateBackdrop = (patch: Partial<BackdropSettings>, label: string) =>
                        onChange(
                          {
                            ...recipe,
                            adjustments: { ...settings, backdrop: { ...backdrop, ...patch } },
                          },
                          label,
                        );
                      const hasBackdrop = backdrop.cleanup_strength > 0 || backdrop.replace_mode !== "none";
                      return (
                        <details className="edit-subdetails" open={hasBackdrop}>
                          <summary>棚拍净背与精准换背（Backdrop）</summary>
                          <div className="slider-stack">
                            <OpticalSlider
                              label="棚拍背景去脏痕 / 匀背"
                              min={0}
                              max={1}
                              step={0.01}
                              defaultValue={defaultBackdrop.cleanup_strength}
                              value={backdrop.cleanup_strength}
                              hint="自动清理纯色背景布脚印、褶皱与局部暗斑"
                              onChange={(value) => updateBackdrop({ cleanup_strength: value }, "棚拍背景匀净")}
                            />
                            <div className="edit-tabs" role="group" aria-label="背景替换模式">
                              {([
                                ["none", "保持原背"],
                                ["solid", "纯色净背"],
                                ["studio_gradient", "影棚渐变"],
                              ] as const satisfies ReadonlyArray<[BackdropReplaceMode, string]>).map(([mode, label]) => (
                                <button
                                  key={mode}
                                  type="button"
                                  aria-pressed={backdrop.replace_mode === mode}
                                  onClick={() => updateBackdrop({ replace_mode: mode }, `背景替换：${label}`)}
                                >
                                  {label}
                                </button>
                              ))}
                            </div>
                            {backdrop.replace_mode !== "none" && (
                              <>
                                <div className="makeup-shade-row" role="group" aria-label="背景目标色板">
                                  <span className="makeup-shade-label">背景颜色</span>
                                  <div className="makeup-shade-chips">
                                    {BACKDROP_SWATCHES.map((swatch) => (
                                      <button
                                        key={swatch.color}
                                        type="button"
                                        className={`makeup-shade-chip ${backdrop.replace_color.toUpperCase() === swatch.color ? "active" : ""}`}
                                        aria-pressed={backdrop.replace_color.toUpperCase() === swatch.color}
                                        onClick={() => updateBackdrop({ replace_color: swatch.color }, `背景色：${swatch.label}`)}
                                      >
                                        <span className="shade-swatch-dot" style={{ backgroundColor: swatch.color }} aria-hidden="true" />
                                        <span>{swatch.label}</span>
                                      </button>
                                    ))}
                                    <label className="makeup-shade-chip" title="自定义背景十六进制颜色">
                                      <input
                                        type="color"
                                        aria-label="自定义背景颜色"
                                        value={backdrop.replace_color}
                                        onChange={(event) => updateBackdrop({ replace_color: event.target.value.toUpperCase() }, "自定义背景颜色")}
                                        style={{ width: 16, height: 16, border: "none", padding: 0, background: "transparent" }}
                                      />
                                      <span className="mono">{backdrop.replace_color}</span>
                                    </label>
                                  </div>
                                </div>
                                {backdrop.replace_mode === "studio_gradient" && (
                                  <OpticalSlider
                                    label="影棚四周渐变暗角"
                                    min={0}
                                    max={1}
                                    step={0.01}
                                    defaultValue={defaultBackdrop.gradient_edge_darken}
                                    value={backdrop.gradient_edge_darken}
                                    onChange={(value) => updateBackdrop({ gradient_edge_darken: value }, "影棚背景渐变暗角")}
                                  />
                                )}
                                <OpticalSlider
                                  label="发丝边缘去色溢"
                                  min={0}
                                  max={1}
                                  step={0.01}
                                  defaultValue={defaultBackdrop.decontaminate_edges}
                                  value={backdrop.decontaminate_edges}
                                  hint="消除换背后发丝和肩线残留的旧背景边缘偏色"
                                  onChange={(value) => updateBackdrop({ decontaminate_edges: value }, "换背发丝去色溢")}
                                />
                                <OpticalSlider
                                  label="边缘环境光融合"
                                  min={0}
                                  max={1}
                                  step={0.01}
                                  defaultValue={defaultBackdrop.edge_match_strength}
                                  value={backdrop.edge_match_strength}
                                  onChange={(value) => updateBackdrop({ edge_match_strength: value }, "换背边缘环境光融合")}
                                />
                              </>
                            )}
                          </div>
                        </details>
                      );
                    })()}
                  </>
                )}
                {colorSliders(TONE)}
                {scope === "color" && onToggleWbEyedropper && (
                  <div className="wb-eyedropper-row">
                    <span className="wb-eyedropper-label">白平衡基准</span>
                    <button
                      type="button"
                      className={`btn btn-xs ${wbEyedropperActive ? "btn-accent" : "btn-glass"}`}
                      aria-pressed={wbEyedropperActive}
                      disabled={!previewReady}
                      title="点击画面中的中性灰或白色区域校准色温与色调 (快捷键 I)"
                      onClick={onToggleWbEyedropper}
                    >
                      <Pipette size={12} aria-hidden="true" />
                      {wbEyedropperActive ? "请在画布点选灰/白点…" : "白平衡吸管"}
                    </button>
                  </div>
                )}
                {colorSliders(COLOR)}
                <details className="edit-subdetails">
                  <summary>色阶与 RGB 四通道曲线</summary>
                  <div className="slider-stack">
                    <ToneCurveEditor
                      color={color}
                      defaultColor={defaultColor}
                      histogram={scope === "color" ? histogram : undefined}
                      onChange={updateColor}
                    />
                    {colorSliders(LEVELS)}
                  </div>
                </details>
                {scope === "color" && (() => {
                  const colorGrading: ColorGradingSettings = settings.color_grading ?? defaultColorGrading();
                  const defaultGrading = defaultSettings.color_grading ?? defaultColorGrading();
                  const calibration: CameraCalibrationSettings = settings.camera_calibration ?? defaultCameraCalibration();
                  const defaultCal = defaultSettings.camera_calibration ?? defaultCameraCalibration();
                  const defringe: DefringeSettings = settings.defringe ?? defaultDefringe();
                  const defaultDef = defaultSettings.defringe ?? defaultDefringe();
                  const updateCalibration = (patch: Partial<CameraCalibrationSettings>, label: string) =>
                    onChange({
                      ...recipe,
                      adjustments: { ...settings, camera_calibration: { ...calibration, ...patch } },
                    }, label);
                  const updateDefringe = (patch: Partial<DefringeSettings>, label: string) => {
                    const merged: DefringeSettings = { ...defringe, ...patch };
                    if (merged.purple_hue_low > merged.purple_hue_high) {
                      if ("purple_hue_low" in patch) merged.purple_hue_high = merged.purple_hue_low;
                      else merged.purple_hue_low = merged.purple_hue_high;
                    }
                    if (merged.green_hue_low > merged.green_hue_high) {
                      if ("green_hue_low" in patch) merged.green_hue_high = merged.green_hue_low;
                      else merged.green_hue_low = merged.green_hue_high;
                    }
                    onChange({
                      ...recipe,
                      adjustments: { ...settings, defringe: merged },
                    }, label);
                  };
                  const hasCal = Object.values(calibration).some((v) => Math.abs(v) > 0);
                  const hasLens =
                    Math.abs(settings.framing.lens_distortion ?? 0) > 0 ||
                    defringe.purple_amount > 0 ||
                    defringe.green_amount > 0;
                  const hasGrading =
                    colorGrading.shadows.saturation > 0 ||
                    Math.abs(colorGrading.shadows.luminance) > 0 ||
                    colorGrading.midtones.saturation > 0 ||
                    Math.abs(colorGrading.midtones.luminance) > 0 ||
                    colorGrading.highlights.saturation > 0 ||
                    Math.abs(colorGrading.highlights.luminance) > 0;

                  return (
                    <>
                      <details className="edit-subdetails" open={hasGrading}>
                        <summary>颜色分级三色轮（Color Grading）</summary>
                        <ColorGradingWheels
                          value={colorGrading}
                          defaultValue={defaultGrading}
                          onChange={(next, label) =>
                            onChange({ ...recipe, adjustments: { ...settings, color_grading: next } }, label)
                          }
                        />
                      </details>

                      <details className="edit-subdetails" open={hasCal}>
                        <summary>相机三原色校准（Camera Calibration）</summary>
                        <div className="slider-stack">
                          <div className="pro-panel-subhead">
                            <span>线性三原色矩阵 · 保持白点中性</span>
                            <button
                              type="button"
                              className="link-btn"
                              disabled={!hasCal}
                              onClick={() =>
                                onChange({
                                  ...recipe,
                                  adjustments: { ...settings, camera_calibration: defaultCameraCalibration() },
                                }, "复位相机三原色校准")
                              }
                            >
                              复位
                            </button>
                          </div>
                          <OpticalSlider
                            label="阴影色调"
                            min={-100}
                            max={100}
                            step={1}
                            scale={1}
                            defaultValue={defaultCal.shadow_tint}
                            value={calibration.shadow_tint}
                            hint="负值偏绿，正值偏洋红"
                            onChange={(v) => updateCalibration({ shadow_tint: Math.round(v) }, "相机校准·阴影色调")}
                          />
                          <OpticalSlider
                            label="红原色 · 色相"
                            min={-100}
                            max={100}
                            step={1}
                            scale={1}
                            defaultValue={defaultCal.red_hue}
                            value={calibration.red_hue}
                            onChange={(v) => updateCalibration({ red_hue: Math.round(v) }, "相机校准·红原色色相")}
                          />
                          <OpticalSlider
                            label="红原色 · 饱和度"
                            min={-100}
                            max={100}
                            step={1}
                            scale={1}
                            defaultValue={defaultCal.red_saturation}
                            value={calibration.red_saturation}
                            onChange={(v) => updateCalibration({ red_saturation: Math.round(v) }, "相机校准·红原色饱和度")}
                          />
                          <OpticalSlider
                            label="绿原色 · 色相"
                            min={-100}
                            max={100}
                            step={1}
                            scale={1}
                            defaultValue={defaultCal.green_hue}
                            value={calibration.green_hue}
                            onChange={(v) => updateCalibration({ green_hue: Math.round(v) }, "相机校准·绿原色色相")}
                          />
                          <OpticalSlider
                            label="绿原色 · 饱和度"
                            min={-100}
                            max={100}
                            step={1}
                            scale={1}
                            defaultValue={defaultCal.green_saturation}
                            value={calibration.green_saturation}
                            onChange={(v) => updateCalibration({ green_saturation: Math.round(v) }, "相机校准·绿原色饱和度")}
                          />
                          <OpticalSlider
                            label="蓝原色 · 色相"
                            min={-100}
                            max={100}
                            step={1}
                            scale={1}
                            defaultValue={defaultCal.blue_hue}
                            value={calibration.blue_hue}
                            hint="负值往青调靠拢（经典青橙与通透肤色核心）"
                            onChange={(v) => updateCalibration({ blue_hue: Math.round(v) }, "相机校准·蓝原色色相")}
                          />
                          <OpticalSlider
                            label="蓝原色 · 饱和度"
                            min={-100}
                            max={100}
                            step={1}
                            scale={1}
                            defaultValue={defaultCal.blue_saturation}
                            value={calibration.blue_saturation}
                            onChange={(v) => updateCalibration({ blue_saturation: Math.round(v) }, "相机校准·蓝原色饱和度")}
                          />
                        </div>
                      </details>

                      <details className="edit-subdetails" open={hasLens}>
                        <summary>镜头光学与去紫边 / 绿边（Lens）</summary>
                        <div className="slider-stack">
                          <div className="pro-panel-subhead">
                            <span>单次逆映射零黑角 · 仅高反差边缘去色差</span>
                            <button
                              type="button"
                              className="link-btn"
                              disabled={!hasLens}
                              onClick={() =>
                                onChange({
                                  ...recipe,
                                  adjustments: {
                                    ...settings,
                                    framing: { ...settings.framing, lens_distortion: 0 },
                                    defringe: defaultDefringe(),
                                  },
                                }, "复位镜头光学与去色差")
                              }
                            >
                              复位
                            </button>
                          </div>
                          <OpticalSlider
                            label="镜头径向畸变"
                            min={-100}
                            max={100}
                            step={1}
                            scale={1}
                            defaultValue={defaultSettings.framing.lens_distortion ?? 0}
                            value={settings.framing.lens_distortion ?? 0}
                            hint="正值校正桶形畸变，负值校正枕形畸变（自动防黑角裁剪）"
                            onChange={(v) => updateFraming({ lens_distortion: Math.round(v) }, "镜头径向畸变")}
                          />
                          <OpticalSlider
                            label="逆光去紫边"
                            min={0}
                            max={100}
                            step={1}
                            scale={1}
                            defaultValue={defaultDef.purple_amount}
                            value={defringe.purple_amount}
                            hint="仅作用于逆光发丝/镜框等高对比强边缘，不误伤紫色衣物或口红"
                            onChange={(v) => updateDefringe({ purple_amount: Math.round(v) }, "镜头·去紫边")}
                          />
                          {defringe.purple_amount > 0 && (
                            <div className="defringe-hue-pair">
                              <OpticalSlider
                                label="紫边色相低 (°)"
                                min={220}
                                max={330}
                                step={1}
                                scale={1}
                                suffix="°"
                                defaultValue={defaultDef.purple_hue_low}
                                value={defringe.purple_hue_low}
                                onChange={(v) => updateDefringe({ purple_hue_low: Math.round(v) }, "紫边色相下界")}
                              />
                              <OpticalSlider
                                label="紫边色相高 (°)"
                                min={260}
                                max={360}
                                step={1}
                                scale={1}
                                suffix="°"
                                defaultValue={defaultDef.purple_hue_high}
                                value={defringe.purple_hue_high}
                                onChange={(v) => updateDefringe({ purple_hue_high: Math.round(v) }, "紫边色相上界")}
                              />
                            </div>
                          )}
                          <OpticalSlider
                            label="逆光去绿边"
                            min={0}
                            max={100}
                            step={1}
                            scale={1}
                            defaultValue={defaultDef.green_amount}
                            value={defringe.green_amount}
                            hint="仅作用于高对比边缘青绿溢出，不误伤绿色植被"
                            onChange={(v) => updateDefringe({ green_amount: Math.round(v) }, "镜头·去绿边")}
                          />
                          {defringe.green_amount > 0 && (
                            <div className="defringe-hue-pair">
                              <OpticalSlider
                                label="绿边色相低 (°)"
                                min={60}
                                max={150}
                                step={1}
                                scale={1}
                                suffix="°"
                                defaultValue={defaultDef.green_hue_low}
                                value={defringe.green_hue_low}
                                onChange={(v) => updateDefringe({ green_hue_low: Math.round(v) }, "绿边色相下界")}
                              />
                              <OpticalSlider
                                label="绿边色相高 (°)"
                                min={100}
                                max={200}
                                step={1}
                                scale={1}
                                suffix="°"
                                defaultValue={defaultDef.green_hue_high}
                                value={defringe.green_hue_high}
                                onChange={(v) => updateDefringe({ green_hue_high: Math.round(v) }, "绿边色相上界")}
                              />
                            </div>
                          )}
                        </div>
                      </details>
                    </>
                  );
                })()}
                {scope === "color" && (
                  <details className="edit-subdetails">
                    <summary>去雾与暗角（Vignette & Dehaze）</summary>
                    <div className="slider-stack">
                      <OpticalSlider
                        label="去雾 (Dehaze)"
                        min={-100}
                        max={100}
                        step={1}
                        scale={1}
                        defaultValue={defaultSettings.dehaze ?? 0}
                        value={settings.dehaze ?? 0}
                        onChange={(value) => onChange({
                          ...recipe,
                          adjustments: { ...settings, dehaze: Math.round(value) },
                        }, "全局去雾")}
                      />
                      <OpticalSlider
                        label="暗角强度"
                        min={-100}
                        max={100}
                        step={1}
                        scale={1}
                        defaultValue={defaultSettings.vignette_amount ?? 0}
                        value={settings.vignette_amount ?? 0}
                        onChange={(value) => onChange({
                          ...recipe,
                          adjustments: { ...settings, vignette_amount: Math.round(value) },
                        }, "暗角强度")}
                      />
                      <OpticalSlider
                        label="暗角中点"
                        min={0}
                        max={100}
                        step={1}
                        scale={1}
                        defaultValue={defaultSettings.vignette_midpoint ?? 50}
                        value={settings.vignette_midpoint ?? 50}
                        onChange={(value) => onChange({
                          ...recipe,
                          adjustments: { ...settings, vignette_midpoint: Math.round(value) },
                        }, "暗角中点")}
                      />
                      <OpticalSlider
                        label="暗角羽化"
                        min={0}
                        max={100}
                        step={1}
                        scale={1}
                        defaultValue={defaultSettings.vignette_feather ?? 50}
                        value={settings.vignette_feather ?? 50}
                        onChange={(value) => onChange({
                          ...recipe,
                          adjustments: { ...settings, vignette_feather: Math.round(value) },
                        }, "暗角羽化")}
                      />
                    </div>
                  </details>
                )}
                {scope === "color" && (
                  <details className="edit-subdetails">
                    <summary>画质细节（清晰/锐化/降噪/颗粒）</summary>
                    <div className="slider-stack">
                      {DETAIL.map(({ field, ...range }) => (
                        <OpticalSlider
                          key={field}
                          {...range}
                          defaultValue={defaultSettings.detail[field]}
                          value={settings.detail[field]}
                          onChange={(value) => onChange({
                            ...recipe, adjustments: { ...settings, detail: { ...settings.detail, [field]: value } },
                          }, range.label)}
                        />
                      ))}
                    </div>
                  </details>
                )}
                {scope === "color" && (() => {
                  const relight: RelightSettings = {
                    ...defaultRelightSettings(),
                    ...(settings.relight ?? {}),
                  };
                  const defaultRelight = defaultRelightSettings();
                  const relightSlot = acceleration?.slots?.relight;
                  const updateRelight = (patch: Partial<RelightSettings>, label: string) =>
                    onChange(
                      {
                        ...recipe,
                        adjustments: { ...settings, relight: { ...relight, ...patch } },
                      },
                      label,
                    );

                  const restore: RestoreSettings = {
                    ...defaultRestoreSettings(),
                    ...(settings.restore ?? {}),
                  };
                  const defaultRestore = defaultRestoreSettings();
                  const restoreSlot = acceleration?.slots?.restore;
                  const faceRestoreSlot = acceleration?.slots?.face_restore;
                  const updateRestore = (patch: Partial<RestoreSettings>, label: string) =>
                    onChange(
                      {
                        ...recipe,
                        adjustments: { ...settings, restore: { ...restore, ...patch } },
                      },
                      label,
                    );

                  return (
                    <>
                      <details
                        className="edit-subdetails ai-v42-panel"
                        open={relight.preset !== "none"}
                      >
                        <summary>AI 低频重打光（100% 保留毛孔）</summary>
                        <div className="ai-v42-box">
                          <div className="ai-v42-head">
                            <span>低频光照比值场</span>
                            <button
                              type="button"
                              className={`ai-mini-badge ${relightSlot?.installed ? "ready" : "fallback"}`}
                              onClick={onOpenModelCenter}
                              title="点击打开 AI 模型中心管理 3D 法线/重打光模型"
                            >
                              {relightSlot?.installed
                                ? `${relightSlot.active_model_name ?? "3D 法线 ONNX"} 就绪`
                                : "Depth 物理法线回退"}
                            </button>
                          </div>
                          <div className="ai-relight-pills" role="group" aria-label="AI 重打光光位预设">
                            {RELIGHT_PRESETS.map((item) => {
                              const active = relight.preset === item.id;
                              return (
                                <button
                                  key={item.id}
                                  type="button"
                                  className={`btn btn-xs ${active ? "btn-accent" : "btn-glass"}`}
                                  aria-pressed={active}
                                  title={item.hint}
                                  onClick={() => {
                                    if (item.id === "none") {
                                      updateRelight({ preset: "none", strength: 0 }, "关闭 AI 低频重打光");
                                    } else {
                                      updateRelight(
                                        {
                                          preset: item.id,
                                          strength: relight.strength > 0 ? relight.strength : 55,
                                        },
                                        `AI 低频重打光：${item.label}`,
                                      );
                                    }
                                  }}
                                >
                                  {item.label}
                                </button>
                              );
                            })}
                          </div>
                          <div className="slider-stack">
                            <OpticalSlider
                              label="光效强度"
                              min={0}
                              max={100}
                              step={1}
                              scale={1}
                              defaultValue={defaultRelight.strength}
                              disabled={relight.preset === "none"}
                              value={relight.strength}
                              onChange={(value) =>
                                updateRelight({ strength: Math.round(value) }, "AI 重打光强度")
                              }
                            />
                            <OpticalSlider
                              label="冷暖色温"
                              min={-100}
                              max={100}
                              step={1}
                              scale={1}
                              defaultValue={defaultRelight.warmth}
                              disabled={relight.preset === "none"}
                              value={relight.warmth}
                              onChange={(value) =>
                                updateRelight({ warmth: Math.round(value) }, "AI 重打光色温")
                              }
                            />
                            <OpticalSlider
                              label="暗部柔和补光"
                              min={0}
                              max={100}
                              step={1}
                              scale={1}
                              defaultValue={defaultRelight.shadow_lift}
                              disabled={relight.preset === "none"}
                              value={relight.shadow_lift}
                              onChange={(value) =>
                                updateRelight({ shadow_lift: Math.round(value) }, "AI 重打光暗部补光")
                              }
                            />
                            <OpticalSlider
                              label="背景隔离保护"
                              min={0}
                              max={100}
                              step={1}
                              scale={1}
                              defaultValue={defaultRelight.preserve_background}
                              disabled={relight.preset === "none"}
                              value={relight.preserve_background}
                              hint="复用 BiRefNet 发丝抠图与 3D Depth 保护背景不偏光"
                              onChange={(value) =>
                                updateRelight(
                                  { preserve_background: Math.round(value) },
                                  "AI 重打光背景隔离",
                                )
                              }
                            />
                          </div>
                        </div>
                      </details>

                      <details
                        className="edit-subdetails ai-v42-panel"
                        open={restore.mode !== "off" || restore.face_restore_enabled}
                      >
                        <summary>AI 高保真画质挽救（去噪 / 糊片）</summary>
                        <div className="ai-v42-box">
                          <div className="ai-v42-head">
                            <span>动态分块去噪 / 去模糊</span>
                            <button
                              type="button"
                              className={`ai-mini-badge ${restoreSlot?.installed ? "ready" : "fallback"}`}
                              onClick={onOpenModelCenter}
                              title="点击打开 AI 模型中心管理 SCUNet / NAFNet 分块模型"
                            >
                              {restoreSlot?.installed
                                ? `${restoreSlot.active_model_name ?? "Tiled ONNX"} 就绪`
                                : "引导保真降噪回退"}
                            </button>
                          </div>
                          <div className="ai-restore-mode-row" role="group" aria-label="AI 分块画质增强模式">
                            {RESTORE_MODES.map((opt) => {
                              const active = restore.mode === opt.id;
                              return (
                                <button
                                  key={opt.id}
                                  type="button"
                                  className={`btn btn-xs ${active ? "btn-accent" : "btn-glass"}`}
                                  aria-pressed={active}
                                  onClick={() => {
                                    if (opt.id === "off") {
                                      updateRestore({ mode: "off", strength: 0 }, "关闭 AI 分块画质挽救");
                                    } else {
                                      updateRestore(
                                        {
                                          mode: opt.id,
                                          strength: restore.strength > 0 ? restore.strength : 60,
                                        },
                                        `开启 ${opt.label}`,
                                      );
                                    }
                                  }}
                                >
                                  {opt.label}
                                </button>
                              );
                            })}
                          </div>
                          <div className="slider-stack">
                            <OpticalSlider
                              label="去噪 / 去模糊强度"
                              min={0}
                              max={100}
                              step={1}
                              scale={1}
                              defaultValue={defaultRestore.strength}
                              disabled={restore.mode === "off"}
                              value={restore.strength}
                              onChange={(value) =>
                                updateRestore({ strength: Math.round(value) }, "AI 画质挽救强度")
                              }
                            />
                            <OpticalSlider
                              label="皮肤微颗粒保护"
                              min={0}
                              max={100}
                              step={1}
                              scale={1}
                              defaultValue={defaultRestore.detail_preserve}
                              disabled={restore.mode === "off"}
                              value={restore.detail_preserve}
                              hint="按比例回注高频微结构，避免降噪涂抹发蜡"
                              onChange={(value) =>
                                updateRestore({ detail_preserve: Math.round(value) }, "AI 细节保护比例")
                              }
                            />
                          </div>

                          <div className="ai-v42-divider" />

                          <div className="ai-v42-head">
                            <span>糊片 / 微信低清人脸挽救</span>
                            <button
                              type="button"
                              className={`ai-mini-badge ${faceRestoreSlot?.installed ? "ready" : "fallback"}`}
                              onClick={onOpenModelCenter}
                              title="点击打开 AI 模型中心管理 CodeFormer ONNX"
                            >
                              {faceRestoreSlot?.installed ? "CodeFormer 就绪" : "清晰度温和回退"}
                            </button>
                          </div>
                          <label className="ai-depth-check">
                            <input
                              type="checkbox"
                              checked={restore.face_restore_enabled}
                              onChange={(event) =>
                                updateRestore(
                                  { face_restore_enabled: event.target.checked },
                                  event.target.checked
                                    ? "开启 CodeFormer 糊片人脸挽救"
                                    : "关闭 CodeFormer 糊片人脸挽救",
                                )
                              }
                            />
                            <span>启用糊片人脸按需挽救（默认关闭）</span>
                          </label>
                          <p className="ai-v42-hint">
                            仅推荐模糊、轻度跑焦或微信低清压缩图开启；清晰原片建议关闭以保持 100% 原生像素。
                          </p>
                          <div className="slider-stack">
                            <OpticalSlider
                              label="高保真防换脸权重 (w)"
                              min={0.65}
                              max={0.95}
                              step={0.01}
                              scale={1}
                              defaultValue={defaultRestore.face_restore_fidelity}
                              disabled={!restore.face_restore_enabled}
                              value={restore.face_restore_fidelity}
                              hint="越高越忠实原貌（默认 0.80 防换脸）"
                              onChange={(value) =>
                                updateRestore(
                                  { face_restore_fidelity: Math.round(value * 100) / 100 },
                                  "调整 CodeFormer 高保真权重 w",
                                )
                              }
                            />
                            <OpticalSlider
                              label="人脸挽救混合强度"
                              min={0}
                              max={100}
                              step={1}
                              scale={1}
                              defaultValue={defaultRestore.face_restore_strength}
                              disabled={!restore.face_restore_enabled}
                              value={restore.face_restore_strength}
                              onChange={(value) =>
                                updateRestore(
                                  { face_restore_strength: Math.round(value) },
                                  "调整糊片人脸挽救强度",
                                )
                              }
                            />
                          </div>
                        </div>
                      </details>
                    </>
                  );
                })()}
              </div>
            )}

            {gradeTab === "regions" && (
              <div className="slider-stack">
                <div className="hue-swatches" role="group" aria-label="HSL 色相通道">
                  {HUES.map(({ key, label, color: swatch }) => (
                    <button
                      key={key}
                      type="button"
                      aria-label={key}
                      title={label}
                      aria-pressed={key === hue}
                      style={{ backgroundColor: swatch }}
                      onClick={() => setHue(key)}
                    />
                  ))}
                </div>
                <OpticalSlider
                  label="色相 (°)"
                  min={-45}
                  max={45}
                  step={1}
                  scale={1}
                  defaultValue={defaultBand.hue}
                  value={band.hue}
                  onChange={(value) => updateBand("hue", value)}
                />
                <OpticalSlider
                  label="饱和度"
                  min={-1}
                  max={1}
                  defaultValue={defaultBand.saturation}
                  value={band.saturation}
                  onChange={(value) => updateBand("saturation", value)}
                />
                <OpticalSlider
                  label="明度"
                  min={-1}
                  max={1}
                  defaultValue={defaultBand.lightness}
                  value={band.lightness}
                  onChange={(value) => updateBand("lightness", value)}
                />
                <OpticalSlider
                  label="饱和度上限"
                  min={0}
                  max={1}
                  defaultValue={defaultBand.saturation_limit}
                  value={band.saturation_limit}
                  onChange={(value) => updateBand("saturation_limit", value)}
                />
              </div>
            )}

            {gradeTab === "lutMatch" && (
              <div className="slider-stack">
                <LutLibrary
                  settings={settings.lut}
                  onChange={(lut, label) => onLocalSettings({ ...settings, lut }, label)}
                />
                <div className="edit-subdivider">AI 参考图仿色</div>
                {colorMatchControls}
              </div>
            )}

            {gradeTab === "brushFrame" && (
              <div className="slider-stack">
                <LocalBrushControls
                  settings={settings}
                  state={localEditorState}
                  onState={onLocalEditorState}
                  onChange={onLocalSettings}
                  previewReady={previewReady}
                />
                {onLiquifyState && (
                  <>
                    <div className="edit-subdivider">手工液化推拉与冻结保护</div>
                    <ManualLiquifyControls
                      settings={settings}
                      state={liquifyState}
                      previewReady={previewReady}
                      onState={onLiquifyState}
                      onUndoLiquify={onUndoLiquify ?? (() => undefined)}
                      onUndoFreeze={onUndoFreeze ?? (() => undefined)}
                      onClearLiquify={onClearLiquify ?? (() => undefined)}
                      onClearFreeze={onClearFreeze ?? (() => undefined)}
                    />
                  </>
                )}
                {onFreqSepState && (
                  <>
                    <div className="edit-subdivider">高低频分离双层画笔 (Frequency Separation)</div>
                    <FrequencySeparationControls
                      settings={settings}
                      state={freqSepState}
                      previewReady={previewReady}
                      onState={onFreqSepState}
                      onUpdateConfig={onUpdateFreqSepConfig ?? (() => undefined)}
                      onUndoLow={onUndoFreqSepLow ?? (() => undefined)}
                      onUndoHigh={onUndoFreqSepHigh ?? (() => undefined)}
                      onClearAll={onClearFreqSep ?? (() => undefined)}
                    />
                  </>
                )}
                {onDodgeBurnState && (
                  <>
                    <div className="edit-subdivider">中性灰加深 / 减淡画笔 (Dodge & Burn)</div>
                    <ManualDodgeBurnControls
                      settings={settings}
                      state={dodgeBurnState}
                      previewReady={previewReady}
                      onState={onDodgeBurnState}
                      onUndo={onUndoDodgeBurn ?? (() => undefined)}
                      onClear={onClearDodgeBurn ?? (() => undefined)}
                    />
                  </>
                )}
                <div className="edit-subdivider">保护画笔 / 手动修复 / 克隆 / 蒙版修正</div>
                <ManualRepairControls
                  {...manualRepair}
                  settings={settings}
                  previewReady={previewReady}
                  faceCount={faceRegions.length}
                  aiInpaintAvailable={Boolean(acceleration?.slots?.inpaint?.installed)}
                  aiInpaintModelName={acceleration?.slots?.inpaint?.active_model_name ?? null}
                  onOpenModelCenter={onOpenModelCenter}
                />
                <div className="edit-subdivider framing-header-row">
                  <span>构图裁切、拉直与透视校正</span>
                  {onToggleCropMode && (
                    <button
                      type="button"
                      className={`btn btn-xs ${cropMode ? "btn-accent" : "btn-glass"}`}
                      aria-pressed={cropMode}
                      disabled={!previewReady}
                      onClick={onToggleCropMode}
                    >
                      <Crop size={12} aria-hidden="true" /> {cropMode ? "完成裁切" : "画布裁切"}
                    </button>
                  )}
                </div>
                <div className="edit-fields">
                  <label className="field">
                    <span>裁剪比例</span>
                    <select
                      aria-label="裁剪比例"
                      value={settings.framing.aspect_ratio}
                      onChange={(event) => updateFraming({ aspect_ratio: event.target.value as Framing["aspect_ratio"] }, "调整裁剪比例")}
                    >
                      {ASPECT_RATIOS.map((ratio) => (
                        <option key={ratio} value={ratio}>
                          {ratio === "original" ? "原始比例" : ratio === "free" ? "自由比例" : ratio}
                        </option>
                      ))}
                    </select>
                  </label>
                  <label className="field">
                    <span>旋转</span>
                    <select
                      aria-label="旋转"
                      value={settings.framing.rotation}
                      onChange={(event) => updateFraming({ rotation: Number(event.target.value) as Framing["rotation"] }, "旋转画面")}
                    >
                      {[0, 90, 180, 270].map((angle) => <option key={angle} value={angle}>{angle}°</option>)}
                    </select>
                  </label>
                </div>
                <div className="edit-checks framing-flips-row">
                  <label>
                    <input
                      type="checkbox"
                      checked={settings.framing.flip_horizontal}
                      onChange={(event) => updateFraming({ flip_horizontal: event.target.checked }, "水平镜像翻转")}
                    />
                    水平镜像
                  </label>
                  <label>
                    <input
                      type="checkbox"
                      checked={settings.framing.flip_vertical === true}
                      onChange={(event) => updateFraming({ flip_vertical: event.target.checked }, "垂直镜像翻转")}
                    />
                    垂直镜像
                  </label>
                  <button
                    type="button"
                    className="link-btn"
                    onClick={() => onChange({
                      ...recipe,
                      adjustments: { ...settings, framing: normalizeFraming(defaultSettings.framing) },
                    }, "重置构图裁切")}
                  >
                    重置构图
                  </button>
                </div>
                <OpticalSlider
                  label="精细拉直 (°)"
                  min={-45}
                  max={45}
                  step={0.1}
                  scale={1}
                  defaultValue={defaultSettings.framing.straighten_angle ?? 0}
                  value={settings.framing.straighten_angle ?? 0}
                  onChange={(value) => updateFraming({ straighten_angle: Math.round(value * 10) / 10 }, "精细拉直")}
                />
                <OpticalSlider
                  label="水平梯形透视"
                  min={-100}
                  max={100}
                  step={1}
                  scale={1}
                  defaultValue={defaultSettings.framing.perspective_horizontal ?? 0}
                  value={settings.framing.perspective_horizontal ?? 0}
                  onChange={(value) => updateFraming({ perspective_horizontal: Math.round(value) }, "水平透视校正")}
                />
                <OpticalSlider
                  label="垂直梯形透视"
                  min={-100}
                  max={100}
                  step={1}
                  scale={1}
                  defaultValue={defaultSettings.framing.perspective_vertical ?? 0}
                  value={settings.framing.perspective_vertical ?? 0}
                  onChange={(value) => updateFraming({ perspective_vertical: Math.round(value) }, "垂直透视校正")}
                />
              </div>
            )}
          </div>
        </details>
      </div>

      <footer className="workbench-dock-footer">
        <button
          type="button"
          className="btn btn-glass"
          disabled={syncAvailableCount < 1}
          title={syncAvailableCount > 0 ? `同步当前参数到其余 ${syncAvailableCount} 张照片` : "在底部胶片带多选或导入多张照片后可用"}
          onClick={onOpenSync}
        >
          <Copy size={14} aria-hidden="true" /> 同步参数{syncAvailableCount > 0 ? ` (${syncAvailableCount})` : ""}
        </button>
        <button type="button" className="btn btn-primary" onClick={onGoDelivery}>
          <Upload size={14} aria-hidden="true" /> 导出成片
        </button>
      </footer>
    </section>
  );
}

export function ExportSettings({
  recipe, onChange,
}: Pick<EditWorkbenchProps, "recipe" | "onChange">) {
  return (
    <div className="export-settings">
      <div className="edit-fields">
        <label className="field">
          <span>文件格式</span>
          <select
            value={recipe.export_format}
            onChange={(event) => onChange({
              ...recipe,
              export_format: event.target.value as WorkbenchRecipe["export_format"],
              export_bit_depth: event.target.value === "jpg" ? 8 : recipe.export_bit_depth,
            }, "文件格式")}
          >
            <option value="jpg">JPEG 8-bit</option>
            <option value="png">PNG</option>
            <option value="tiff">TIFF</option>
          </select>
        </label>
        <label className="field">
          <span>限制最长边</span>
          <select
            value={recipe.export_max_edge ?? ""}
            onChange={(event) => onChange(
              { ...recipe, export_max_edge: Number(event.target.value) || null },
              "最长边",
            )}
          >
            <option value="">原图尺寸</option>
            {[1080, 1920, 2560, 3840, 6000].map((size) => <option key={size} value={size}>{size} px</option>)}
          </select>
        </label>
        {recipe.export_format !== "jpg" && (
          <label className="field">
            <span>位深</span>
            <select
              value={recipe.export_bit_depth}
              onChange={(event) => onChange(
                { ...recipe, export_bit_depth: Number(event.target.value) as 8 | 16 },
                "导出位深",
              )}
            >
              <option value={8}>8 位 / 通道</option>
              <option value={16}>16 位 / 通道</option>
            </select>
          </label>
        )}
        {recipe.export_format === "tiff" && (
          <label className="field">
            <span>TIFF 压缩</span>
            <select
              value={recipe.tiff_compression}
              onChange={(event) => onChange(
                { ...recipe, tiff_compression: event.target.value as WorkbenchRecipe["tiff_compression"] },
                "TIFF 压缩",
              )}
            >
              <option value="none">无</option>
              <option value="lzw">LZW</option>
              <option value="deflate">Deflate</option>
            </select>
          </label>
        )}
        <label className="field">
          <span>色彩空间 (ICC)</span>
          <select
            aria-label="导出色彩空间"
            value={recipe.export_color_space ?? "srgb"}
            onChange={(event) => onChange(
              { ...recipe, export_color_space: event.target.value as ExportColorSpace },
              "导出色彩空间",
            )}
          >
            <option value="srgb">sRGB（网页 / 通用）</option>
            <option value="display_p3">Display P3（苹果 / 广色域屏）</option>
            <option value="adobe_rgb">Adobe RGB（专业印刷 / 影楼）</option>
          </select>
        </label>
      </div>
      {recipe.export_format === "jpg" && (
        <OpticalSlider
          label="JPEG 质量"
          value={recipe.export_quality}
          min={1}
          max={100}
          step={1}
          scale={1}
          defaultValue={95}
          onChange={(value) => onChange({ ...recipe, export_quality: value }, "JPEG 质量")}
        />
      )}
      <div className="edit-checks">
        <label>
          <input
            type="checkbox"
            checked={recipe.preserve_exif !== false}
            onChange={(event) => onChange({ ...recipe, preserve_exif: event.target.checked }, "保留原图 EXIF 元数据")}
          />
          保留 EXIF 元数据
        </label>
        <label>
          <input
            type="checkbox"
            checked={recipe.create_proof}
            onChange={(event) => onChange({ ...recipe, create_proof: event.target.checked }, "生成对照图")}
          />
          生成 100% 对照图
        </label>
        <label>
          <input
            type="checkbox"
            checked={recipe.create_psd}
            onChange={(event) => onChange({ ...recipe, create_psd: event.target.checked }, "生成 PSD")}
          />
          生成分层 PSD
        </label>
      </div>
    </div>
  );
}

import { tr } from "../i18n";
import type {
  BrushStroke,
  InteractiveMaskPrompt,
  LinearGradientMask,
  LocalAdjustment,
  LocalMaskBoolOp,
  LocalMaskModifier,
  LocalMaskType,
  LocalToneAdjustments,
  RadialGradientMask,
  RangeMaskMode,
  RangeMaskSettings,
  SemanticLocalMaskType,
  SourcePoint,
} from "../types/api";

export const LOCAL_TONE_DEFAULTS: Required<LocalToneAdjustments> = {
  exposure: 0,
  contrast: 0,
  highlights: 0,
  shadows: 0,
  whites: 0,
  blacks: 0,
  temperature: 0,
  tint: 0,
  saturation: 0,
  hue_shift: 0,
  clarity: 0,
  sharpness: 0,
  dehaze: 0,
};

export interface SemanticLocalMaskSpec {
  id: SemanticLocalMaskType;
  label: string;
  shortLabel: string;
  hint: string;
  defaultAdjustments: Partial<LocalToneAdjustments>;
}

export const SEMANTIC_LOCAL_MASK_SPECS: ReadonlyArray<SemanticLocalMaskSpec> = [
  {
    id: "face_skin",
    get label() { return tr("localBrushControls.facialSkin"); },
    get shortLabel() { return tr("local.face"); },
    get hint() { return tr("local.segformerSeparatesFacialSkinFromEyes"); },
    defaultAdjustments: { exposure: 0.15, shadows: 0.1 },
  },
  {
    id: "body_skin",
    get label() { return tr("localBrushControls.bodySkin"); },
    get shortLabel() { return tr("local.body"); },
    get hint() { return tr("local.isolateNeckShouldersCollarbonesAndLimbs"); },
    defaultAdjustments: { exposure: 0.15, temperature: 0.04 },
  },
  {
    id: "hair",
    get label() { return tr("localBrushControls.hair"); },
    get shortLabel() { return tr("localBrushControls.hair"); },
    get hint() { return tr("local.maskLongHairAndFlyawaysTo"); },
    defaultAdjustments: { contrast: 0.12, clarity: 0.18 },
  },
  {
    id: "lips",
    get label() { return tr("localBrushControls.lips"); },
    get shortLabel() { return tr("localBrushControls.lips"); },
    get hint() { return tr("local.refineUpperAndLowerLipHue"); },
    defaultAdjustments: { saturation: 0.18, contrast: 0.08 },
  },
  {
    id: "eyes",
    get label() { return tr("localBrushControls.irisAndSclera"); },
    get shortLabel() { return tr("local.eyes"); },
    get hint() { return tr("local.brightenEyesAndSharpenIrisesUsing"); },
    defaultAdjustments: { exposure: 0.18, clarity: 0.25, sharpness: 0.22 },
  },
  {
    id: "eyebrows",
    get label() { return tr("localBrushControls.brows"); },
    get shortLabel() { return tr("localBrushControls.brows"); },
    get hint() { return tr("local.isolateBrowsToDarkenOrDefine"); },
    defaultAdjustments: { contrast: 0.15, blacks: -0.15, clarity: 0.2 },
  },
  {
    id: "clothing",
    get label() { return tr("editWorkbench.clothing"); },
    get shortLabel() { return tr("editWorkbench.clothing"); },
    get hint() { return tr("local.recolorClothingControlHighlightsAndBring"); },
    defaultAdjustments: { clarity: 0.16, contrast: 0.1 },
  },
  {
    id: "sky",
    get label() { return tr("localBrushControls.sky"); },
    get shortLabel() { return tr("localBrushControls.sky"); },
    get hint() { return tr("local.detectSkyByDepthAndDistance"); },
    defaultAdjustments: { exposure: -0.35, dehaze: 0.35, saturation: 0.12 },
  },
];

const VALID_SEMANTIC_MASK_SET = new Set<string>(SEMANTIC_LOCAL_MASK_SPECS.map((s) => s.id));
const VALID_NON_BRUSH_MASK_SET = new Set<string>([
  "linear_gradient",
  "radial_gradient",
  "interactive_ai",
  "subject",
  "background",
  ...SEMANTIC_LOCAL_MASK_SPECS.map((s) => s.id),
]);

export function isSemanticLocalMaskType(kind: string | undefined): kind is SemanticLocalMaskType {
  return typeof kind === "string" && VALID_SEMANTIC_MASK_SET.has(kind);
}

export const DEFAULT_LINEAR_GRADIENT: LinearGradientMask = {
  start: [0.5, 0.15],
  end: [0.5, 0.65],
};

export const DEFAULT_RADIAL_GRADIENT: RadialGradientMask = {
  center: [0.5, 0.45],
  radii: [0.28, 0.35],
  angle: 0,
  feather: 0.5,
};

function isRecord(value: unknown): value is Record<string, unknown> {
  return !!value && typeof value === "object" && !Array.isArray(value);
}

function bounded(value: unknown, fallback: number, min: number, max: number): number {
  return typeof value === "number" && Number.isFinite(value) && value >= min && value <= max
    ? value : fallback;
}

function isPoint(value: unknown): value is SourcePoint {
  return Array.isArray(value) && value.length === 2 && value.every(
    (coordinate) => typeof coordinate === "number" && Number.isFinite(coordinate) && coordinate >= 0 && coordinate <= 1,
  );
}

function normalizeStroke(value: unknown): BrushStroke | null {
  if (!isRecord(value) || !Array.isArray(value.points) || value.points.length < 1 ||
    value.points.length > 1024 || !value.points.every(isPoint)) return null;
  const size = bounded(value.size, 0, 0.002, 0.5);
  const flow = bounded(value.flow, 0, 0.001, 1);
  if (!size || !flow) return null;
  const stroke: BrushStroke = {
    mode: value.mode === "erase" ? "erase" : "paint",
    size,
    feather: bounded(value.feather, 0.5, 0, 1),
    flow,
    points: value.points.map((point): SourcePoint => [point[0], point[1]]),
  };
  if (Array.isArray(value.pressures) && value.pressures.length === value.points.length) {
    const pressures = value.pressures.map((p) => bounded(p, 1, 0.05, 1));
    stroke.pressures = pressures;
  }
  return stroke;
}

function normalizeLinearGradient(value: unknown): LinearGradientMask {
  if (!isRecord(value)) return { start: [...DEFAULT_LINEAR_GRADIENT.start], end: [...DEFAULT_LINEAR_GRADIENT.end] };
  return {
    start: isPoint(value.start) ? [value.start[0], value.start[1]] : [...DEFAULT_LINEAR_GRADIENT.start],
    end: isPoint(value.end) ? [value.end[0], value.end[1]] : [...DEFAULT_LINEAR_GRADIENT.end],
  };
}

function normalizeRadialGradient(value: unknown): RadialGradientMask {
  if (!isRecord(value)) {
    return {
      center: [...DEFAULT_RADIAL_GRADIENT.center],
      radii: [...DEFAULT_RADIAL_GRADIENT.radii],
      angle: DEFAULT_RADIAL_GRADIENT.angle,
      feather: DEFAULT_RADIAL_GRADIENT.feather,
    };
  }
  const rawRadii = Array.isArray(value.radii) && value.radii.length === 2 ? value.radii : DEFAULT_RADIAL_GRADIENT.radii;
  return {
    center: isPoint(value.center) ? [value.center[0], value.center[1]] : [...DEFAULT_RADIAL_GRADIENT.center],
    radii: [
      bounded(rawRadii[0], DEFAULT_RADIAL_GRADIENT.radii[0], 0.01, 2),
      bounded(rawRadii[1], DEFAULT_RADIAL_GRADIENT.radii[1], 0.01, 2),
    ],
    angle: bounded(value.angle, 0, -180, 180),
    feather: bounded(value.feather, 0.5, 0, 1),
  };
}

export function normalizeInteractiveBox(value: unknown): [number, number, number, number] | null {
  if (!Array.isArray(value) || value.length !== 4) return null;
  const [x0, y0, x1, y1] = value;
  if (!isPoint([x0, y0]) || !isPoint([x1, y1])) return null;
  const left = Math.min(x0, x1);
  const top = Math.min(y0, y1);
  const right = Math.max(x0, x1);
  const bottom = Math.max(y0, y1);
  // Match InteractiveMaskPrompt, allowing for roundoff at exactly 0.5%.
  if (Math.min(right - left, bottom - top) < 0.005 - 1e-12) return null;
  return [left, top, right, bottom];
}

function normalizeInteractivePrompt(value: unknown): InteractiveMaskPrompt {
  if (!isRecord(value)) {
    return { points: [], labels: [], box: null };
  }
  const rawPts = Array.isArray(value.points) ? value.points : [];
  const rawLbls = Array.isArray(value.labels) ? value.labels : [];
  const count = Math.min(rawPts.length, rawLbls.length, 64);
  const points: SourcePoint[] = [];
  const labels: Array<0 | 1> = [];
  for (let i = 0; i < count; i++) {
    const pt = rawPts[i];
    if (isPoint(pt)) {
      points.push([pt[0], pt[1]]);
      labels.push(rawLbls[i] === 0 ? 0 : 1);
    }
  }
  const box = normalizeInteractiveBox(value.box);
  return { points, labels, box };
}

function normalizeModifier(value: unknown): LocalMaskModifier | null {
  if (!isRecord(value)) return null;
  const kind = typeof value.kind === "string" && VALID_NON_BRUSH_MASK_SET.has(value.kind)
    ? (value.kind as Exclude<LocalMaskType, "brush">)
    : null;
  if (!kind) return null;
  const op: LocalMaskBoolOp =
    value.op === "add" || value.op === "intersect" ? value.op : "subtract";
  return {
    op,
    kind,
    invert: value.invert === true,
    feather: bounded(value.feather, 0, 0, 1),
    linear_gradient: kind === "linear_gradient" ? normalizeLinearGradient(value.linear_gradient) : null,
    radial_gradient: kind === "radial_gradient" ? normalizeRadialGradient(value.radial_gradient) : null,
    interactive_prompt: kind === "interactive_ai" ? normalizeInteractivePrompt(value.interactive_prompt) : null,
  };
}

export const DEFAULT_RANGE_MASK: RangeMaskSettings = {
  mode: "none",
  min_luma: 0,
  max_luma: 100,
  target_rgb: [0.5, 0.5, 0.5],
  tolerance: 35,
  smoothness: 25,
};

export function defaultRangeMask(): RangeMaskSettings {
  return {
    ...DEFAULT_RANGE_MASK,
    target_rgb: [...DEFAULT_RANGE_MASK.target_rgb],
  };
}

function normalizeRangeMask(value: unknown): RangeMaskSettings {
  const base = defaultRangeMask();
  if (!isRecord(value)) return base;
  const mode: RangeMaskMode =
    value.mode === "luminance" || value.mode === "color" ? value.mode : "none";
  const minLuma = bounded(value.min_luma, base.min_luma, 0, 100);
  const maxLuma = Math.max(minLuma, bounded(value.max_luma, base.max_luma, 0, 100));
  const rawRgb = Array.isArray(value.target_rgb) && value.target_rgb.length === 3
    ? value.target_rgb
    : base.target_rgb;
  const targetRgb: [number, number, number] = [
    bounded(rawRgb[0], 0.5, 0, 1),
    bounded(rawRgb[1], 0.5, 0, 1),
    bounded(rawRgb[2], 0.5, 0, 1),
  ];
  return {
    mode,
    min_luma: minLuma,
    max_luma: maxLuma,
    target_rgb: targetRgb,
    tolerance: bounded(value.tolerance, base.tolerance, 0, 100),
    smoothness: bounded(value.smoothness, base.smoothness, 0, 100),
  };
}

export function normalizeLocalLayers(value: unknown): LocalAdjustment[] {
  if (!Array.isArray(value)) return [];
  const seen = new Set<string>();
  return value.flatMap((candidate): LocalAdjustment[] => {
    if (!isRecord(candidate) || typeof candidate.id !== "string" ||
      !/^[A-Za-z0-9_-]{1,64}$/.test(candidate.id) || seen.has(candidate.id)) return [];
    seen.add(candidate.id);
    const adjustments = isRecord(candidate.adjustments) ? candidate.adjustments : {};
    const maskType: LocalMaskType =
      typeof candidate.mask_type === "string" && VALID_NON_BRUSH_MASK_SET.has(candidate.mask_type)
        ? (candidate.mask_type as LocalMaskType)
        : "brush";
    const modifiers = Array.isArray(candidate.modifiers)
      ? candidate.modifiers.map(normalizeModifier).filter((m): m is LocalMaskModifier => !!m).slice(0, 8)
      : [];
    return [{
      id: candidate.id,
      name: typeof candidate.name === "string" && candidate.name.trim()
        ? candidate.name.slice(0, 80) : tr("app.localAdjustment"),
      visible: candidate.visible !== false,
      opacity: bounded(candidate.opacity, 1, 0, 1),
      mask_type: maskType,
      feather: bounded(candidate.feather, 0, 0, 1),
      invert: candidate.invert === true,
      adjustments: {
        exposure: bounded(adjustments.exposure, 0, -4, 4),
        contrast: bounded(adjustments.contrast, 0, -1, 1),
        highlights: bounded(adjustments.highlights, 0, -1, 1),
        shadows: bounded(adjustments.shadows, 0, -1, 1),
        whites: bounded(adjustments.whites, 0, -1, 1),
        blacks: bounded(adjustments.blacks, 0, -1, 1),
        temperature: bounded(adjustments.temperature, 0, -1, 1),
        tint: bounded(adjustments.tint, 0, -1, 1),
        saturation: bounded(adjustments.saturation, 0, -1, 1),
        hue_shift: bounded(adjustments.hue_shift, 0, -180, 180),
        clarity: bounded(adjustments.clarity, 0, -1, 1),
        sharpness: bounded(adjustments.sharpness, 0, 0, 1),
        dehaze: bounded(adjustments.dehaze, 0, -1, 1),
      },
      strokes: Array.isArray(candidate.strokes)
        ? candidate.strokes.map(normalizeStroke).filter((stroke): stroke is BrushStroke => !!stroke).slice(0, 64)
        : [],
      linear_gradient: maskType === "linear_gradient" || candidate.linear_gradient
        ? normalizeLinearGradient(candidate.linear_gradient)
        : null,
      radial_gradient: maskType === "radial_gradient" || candidate.radial_gradient
        ? normalizeRadialGradient(candidate.radial_gradient)
        : null,
      interactive_prompt: maskType === "interactive_ai" || candidate.interactive_prompt
        ? normalizeInteractivePrompt(candidate.interactive_prompt)
        : null,
      modifiers,
      range_mask: normalizeRangeMask(candidate.range_mask),
    }];
  }).slice(0, 8);
}

export function createLocalLayer(
  id: string,
  index: number,
  maskType: LocalMaskType = "brush",
): LocalAdjustment {
  const semanticSpec = SEMANTIC_LOCAL_MASK_SPECS.find((s) => s.id === maskType);
  if (semanticSpec) {
    return {
      id,
      name: `${semanticSpec.label} ${index + 1}`,
      visible: true,
      opacity: 1,
      mask_type: semanticSpec.id,
      feather: 0.08,
      invert: false,
      adjustments: { ...LOCAL_TONE_DEFAULTS, ...semanticSpec.defaultAdjustments },
      strokes: [],
      linear_gradient: null,
      radial_gradient: null,
      modifiers: [],
      range_mask: defaultRangeMask(),
    };
  }
  if (maskType === "linear_gradient") {
    return {
      id,
      name: tr("local.linearGradient", { value: index + 1 }),
      visible: true,
      opacity: 1,
      mask_type: "linear_gradient",
      feather: 0,
      invert: false,
      adjustments: { ...LOCAL_TONE_DEFAULTS, exposure: -0.45 },
      strokes: [],
      linear_gradient: { start: [...DEFAULT_LINEAR_GRADIENT.start], end: [...DEFAULT_LINEAR_GRADIENT.end] },
      radial_gradient: null,
      modifiers: [],
      range_mask: defaultRangeMask(),
    };
  }
  if (maskType === "radial_gradient") {
    return {
      id,
      name: tr("local.radialGradient", { value: index + 1 }),
      visible: true,
      opacity: 1,
      mask_type: "radial_gradient",
      feather: 0,
      invert: false,
      adjustments: { ...LOCAL_TONE_DEFAULTS, exposure: 0.4 },
      strokes: [],
      linear_gradient: null,
      radial_gradient: {
        center: [...DEFAULT_RADIAL_GRADIENT.center],
        radii: [...DEFAULT_RADIAL_GRADIENT.radii],
        angle: DEFAULT_RADIAL_GRADIENT.angle,
        feather: DEFAULT_RADIAL_GRADIENT.feather,
      },
      modifiers: [],
      range_mask: defaultRangeMask(),
    };
  }
  if (maskType === "interactive_ai") {
    return {
      id,
      name: tr("local.aiSelection", { value: index + 1 }),
      visible: true,
      opacity: 1,
      mask_type: "interactive_ai",
      feather: 0.04,
      invert: false,
      adjustments: { ...LOCAL_TONE_DEFAULTS, exposure: 0.3 },
      strokes: [],
      linear_gradient: null,
      radial_gradient: null,
      interactive_prompt: { points: [], labels: [], box: null },
      modifiers: [],
      range_mask: defaultRangeMask(),
    };
  }
  if (maskType === "subject") {
    return {
      id,
      name: tr("local.subjectMask", { value: index + 1 }),
      visible: true,
      opacity: 1,
      mask_type: "subject",
      feather: 0,
      invert: false,
      adjustments: { ...LOCAL_TONE_DEFAULTS, exposure: 0.25 },
      strokes: [],
      linear_gradient: null,
      radial_gradient: null,
      modifiers: [],
      range_mask: defaultRangeMask(),
    };
  }
  if (maskType === "background") {
    return {
      id,
      name: tr("local.backgroundMask", { value: index + 1 }),
      visible: true,
      opacity: 1,
      mask_type: "background",
      feather: 0,
      invert: false,
      adjustments: { ...LOCAL_TONE_DEFAULTS, exposure: -0.35 },
      strokes: [],
      linear_gradient: null,
      radial_gradient: null,
      modifiers: [],
      range_mask: defaultRangeMask(),
    };
  }
  return {
    id,
    name: tr("local.local", { value: index + 1 }),
    visible: true,
    opacity: 1,
    mask_type: "brush",
    feather: 0,
    invert: false,
    adjustments: { ...LOCAL_TONE_DEFAULTS, exposure: 0.5 },
    strokes: [],
    linear_gradient: null,
    radial_gradient: null,
    modifiers: [],
    range_mask: defaultRangeMask(),
  };
}

export function updateLocalLayer(
  layers: LocalAdjustment[],
  id: string,
  update: (layer: LocalAdjustment) => LocalAdjustment,
): LocalAdjustment[] {
  return layers.map((layer) => layer.id === id ? update(layer) : layer);
}

export function appendStrokePoint(points: SourcePoint[], point: SourcePoint, force = false): SourcePoint[] {
  const previous = points.at(-1);
  const quantized: SourcePoint = [Math.round(point[0] * 10000) / 10000, Math.round(point[1] * 10000) / 10000];
  if (previous && Math.hypot(previous[0] - point[0], previous[1] - point[1]) < 0.001) {
    if (points.length < 1024) return force ? [...points.slice(0, -1), quantized] : points;
    return [...points.filter((_, index) => index % 2 === 0), points[points.length - 1]];
  }
  if (points.length < 1024) return [...points, quantized];
  return [
    ...points.filter((_, index) => index === 0 || index % 2 === 0),
    points[points.length - 1],
    quantized,
  ];
}

export interface LocalBrushSyncState {
  inBrushTab: boolean;
  layerId: string | null;
  repairTool: string | null;
}

export function resolveLocalBrushToolActive(
  prev: LocalBrushSyncState,
  next: LocalBrushSyncState,
  currentToolActive: boolean,
): boolean | undefined {
  if (!next.inBrushTab) {
    return currentToolActive ? false : undefined;
  }
  if (!next.layerId || next.repairTool) {
    return undefined;
  }
  const enteredBrushTab = !prev.inBrushTab;
  const changedLayer = prev.layerId !== next.layerId;
  const exitedRepairTool = !!prev.repairTool;
  if (enteredBrushTab || changedLayer || exitedRepairTool) {
    return true;
  }
  return undefined;
}

/** Suspends brush and clone-source pointer capture while Space pan or active drag-pan is engaged. */
export function resolveBrushCanvasActive(params: {
  panKeyActive: boolean;
  isPanning: boolean;
  repairActive: boolean;
  canRepair: boolean;
  localActive: boolean;
  localLayerVisible: boolean;
  localStrokeCount: number;
  localMaskType?: LocalMaskType;
  brushRefineMode?: boolean;
}): boolean {
  if (params.panKeyActive || params.isPanning) return false;
  if (params.repairActive) return params.canRepair;
  if (params.localMaskType && params.localMaskType !== "brush" && !params.brushRefineMode) return false;
  return params.localActive && params.localLayerVisible && params.localStrokeCount < 64;
}

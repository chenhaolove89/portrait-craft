import type {
  BrushStroke,
  LinearGradientMask,
  LocalAdjustment,
  LocalMaskType,
  LocalToneAdjustments,
  RadialGradientMask,
  SourcePoint,
} from "../types/api";

const TONE_DEFAULTS: LocalToneAdjustments = {
  exposure: 0, contrast: 0, highlights: 0, shadows: 0, temperature: 0, tint: 0, saturation: 0,
};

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
  return {
    mode: value.mode === "erase" ? "erase" : "paint",
    size,
    feather: bounded(value.feather, 0.5, 0, 1),
    flow,
    points: value.points.map((point): SourcePoint => [point[0], point[1]]),
  };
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

export function normalizeLocalLayers(value: unknown): LocalAdjustment[] {
  if (!Array.isArray(value)) return [];
  const seen = new Set<string>();
  return value.flatMap((candidate): LocalAdjustment[] => {
    if (!isRecord(candidate) || typeof candidate.id !== "string" ||
      !/^[A-Za-z0-9_-]{1,64}$/.test(candidate.id) || seen.has(candidate.id)) return [];
    seen.add(candidate.id);
    const adjustments = isRecord(candidate.adjustments) ? candidate.adjustments : {};
    const maskType: LocalMaskType =
      candidate.mask_type === "linear_gradient" || candidate.mask_type === "radial_gradient"
        ? candidate.mask_type
        : "brush";
    return [{
      id: candidate.id,
      name: typeof candidate.name === "string" && candidate.name.trim()
        ? candidate.name.slice(0, 80) : "Local adjustment",
      visible: candidate.visible !== false,
      opacity: bounded(candidate.opacity, 1, 0, 1),
      mask_type: maskType,
      invert: candidate.invert === true,
      adjustments: {
        exposure: bounded(adjustments.exposure, 0, -4, 4),
        contrast: bounded(adjustments.contrast, 0, -1, 1),
        highlights: bounded(adjustments.highlights, 0, -1, 1),
        shadows: bounded(adjustments.shadows, 0, -1, 1),
        temperature: bounded(adjustments.temperature, 0, -1, 1),
        tint: bounded(adjustments.tint, 0, -1, 1),
        saturation: bounded(adjustments.saturation, 0, -1, 1),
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
    }];
  }).slice(0, 8);
}

export function createLocalLayer(
  id: string,
  index: number,
  maskType: LocalMaskType = "brush",
): LocalAdjustment {
  if (maskType === "linear_gradient") {
    return {
      id,
      name: `线性渐变 ${index + 1}`,
      visible: true,
      opacity: 1,
      mask_type: "linear_gradient",
      invert: false,
      adjustments: { ...TONE_DEFAULTS, exposure: -0.45 },
      strokes: [],
      linear_gradient: { start: [...DEFAULT_LINEAR_GRADIENT.start], end: [...DEFAULT_LINEAR_GRADIENT.end] },
      radial_gradient: null,
    };
  }
  if (maskType === "radial_gradient") {
    return {
      id,
      name: `径向渐变 ${index + 1}`,
      visible: true,
      opacity: 1,
      mask_type: "radial_gradient",
      invert: false,
      adjustments: { ...TONE_DEFAULTS, exposure: 0.4 },
      strokes: [],
      linear_gradient: null,
      radial_gradient: {
        center: [...DEFAULT_RADIAL_GRADIENT.center],
        radii: [...DEFAULT_RADIAL_GRADIENT.radii],
        angle: DEFAULT_RADIAL_GRADIENT.angle,
        feather: DEFAULT_RADIAL_GRADIENT.feather,
      },
    };
  }
  return {
    id,
    name: `Local ${index + 1}`,
    visible: true,
    opacity: 1,
    mask_type: "brush",
    invert: false,
    adjustments: { ...TONE_DEFAULTS, exposure: 0.5 },
    strokes: [],
    linear_gradient: null,
    radial_gradient: null,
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
  // Preserve both ends so the final, possibly sub-threshold pointer sample is retained.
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

/**
 * Determine whether local-mask painting should auto-toggle on tab/layer transitions
 * without overriding an explicit user click to stop painting.
 */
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
}): boolean {
  if (params.panKeyActive || params.isPanning) return false;
  if (params.repairActive) return params.canRepair;
  if (params.localMaskType && params.localMaskType !== "brush") return false;
  return params.localActive && params.localLayerVisible && params.localStrokeCount < 64;
}

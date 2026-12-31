import type {
  CameraCalibrationSettings,
  ColorAdjustments,
  ColorGradingSettings,
  ColorMatchSettings,
  DefringeSettings,
  EditSettings,
  FaceDiagnostic,
  Hue,
  LocalAdjustment,
  LocalToneAdjustments,
  ToneCurve,
  WorkbenchRecipe,
} from "../types/api";
import {
  GAUSS5_BILINEAR_OFFSETS,
  GAUSS5_BILINEAR_WEIGHTS,
  resolveLocalSpatialSigmas,
} from "./localSpatialMath";
import { BODY_GEOMETRY_FIELDS, FACE_GEOMETRY_FIELDS } from "./parameterRegistry";
import { createNeutralRecipe, defaultColorGrading, effectiveColorMatchStrength } from "./recipes";
import {
  GPU_RETOUCH_SMOOTH_WEIGHTS, GPU_RETOUCH_WHITEN_WEIGHTS, isGpuLiveRetouchKey,
  GRAY_TILE_EDGE, MAX_PREVIEW_FACES, resolveRetouchFaces, type LiveRetouchFaces,
} from "./retouchPreview";

const IDENTITY_CURVE: ToneCurve = [0, 0.25, 0.5, 0.75, 1];
const LUT_SIZE = 256;
const LUT_ROWS = 4; // Row 0=global, 1=subject, 2=background, 3=clothing
const FLOAT_EPS = 1e-4;
const VIGNETTE_EPS = 0.05;

const HUE_ORDER: readonly Hue[] = [
  "red",
  "orange",
  "yellow",
  "green",
  "aqua",
  "blue",
  "purple",
  "magenta",
];

interface ScopeGpuParams {
  dTemp: number;
  dTint: number;
  oldVibrance: number;
  oldSaturation: number;
  newVibrance: number;
  newSaturation: number;
  hasToneDelta: boolean;
  hasChannelCurveDelta: boolean;
  hasWbDelta: boolean;
  hasSatDelta: boolean;
  hasHslDelta: boolean;
  requiresBandReplay: boolean;
  /** 8 x vec4: [dHueDeg, dSat, dLight, satLimit] */
  hslDeltaVec4: Float32Array;
  oldTone: Float32Array | null;
  newTone: Float32Array | null;
  toneLut: Float32Array | null;
  redLut: Uint8Array | null;
  greenLut: Uint8Array | null;
  blueLut: Uint8Array | null;
}

export interface ColorGradingGpuPack {
  shadows: [number, number, number];
  midtones: [number, number, number];
  highlights: [number, number, number];
  blending: number;
  balance: number;
}

export interface LocalLayerGpuDelta {
  layerId: string;
  opacity: number;
  dClarity: number;
  dSharpness: number;
  dDehaze: number;
  dHueShift: number;
  dExposure: number;
  dContrast: number;
  dTemp: number;
  dTint: number;
  /** Multiplicative HLS saturation ratio `(1 + newSat) / (1 + oldSat)` matching backend local_masks.py. */
  satScale: number;
}

export interface RetouchGpuDelta {
  /** Direction and amount of skin texture change, relative to the rendered frame. */
  blendFactor: number;
  /** Additional GPU edge-preserving Lab bilateral skin smoothing strength (0..0.78). */
  smoothLift: number;
  /** Live Lab L* / -b* skin whitening delta (-1..1). */
  whitenLift: number;
  faces: LiveRetouchFaces | null;
  noFaces: boolean;
  /** Previously rendered warmth, shadows and highlights. */
  bakedTone: [number, number, number];
  /** Live skin warmth shift delta (-2..2). */
  warmthLift: number;
  /** Live skin shadow lift delta (-1..1). */
  shadowLift: number;
  /** Live skin highlight recovery delta (-1..1). */
  highlightRecovery: number;
  /** Whether a before-image texture is available for exact pullback/residual blending. */
  hasBeforeImage: boolean;
  /** Whether subject semantic mask texture is available to isolate portrait pixels. */
  useSemanticMask: boolean;
}

export interface DarkroomGpuDelta {
  /** 256x1 RGBA8 view of Row 0 (Global LUT) kept for backward compatibility. */
  lutRgba256: Uint8Array;
  /** 256x4 RGBA8 LUT texture: Row 0=Global, 1=Subject, 2=Background, 3=Clothing. */
  lutRgba256x4: Uint8Array;
  displayLut: Float32Array | null;
  highlightRolloff: [number, number, number, number];
  oldRolloff: [number, number, number, number];
  priorBalance: Float32Array;
  dExposure: number;
  dTemp: number;
  dTint: number;
  oldVibrance: number;
  oldSaturation: number;
  newVibrance: number;
  newSaturation: number;
  /** [amount(-1..1), midpoint(0..1), feather(0..1)] */
  oldVignette: [number, number, number];
  /** [amount(-1..1), midpoint(0..1), feather(0..1)] */
  newVignette: [number, number, number];
  /** Global 8-band HSL delta: 8 x [dHueDeg, dSat, dLight, satLimit] */
  globalHslDelta: Float32Array;
  replayHsl: { old: Float32Array; next: Float32Array } | null;
  /** Active semantic scope 8-band HSL delta (0=none, 1=subject, 2=background, 3=clothing) */
  scopeHslChannel: number;
  scopeHslDelta: Float32Array;
  oldGrading: ColorGradingGpuPack;
  newGrading: ColorGradingGpuPack;
  subjectParams: {
    dTemp: number;
    dTint: number;
    sat: [number, number, number, number];
    flags: [number, number, number, number]; // tone, wb, sat, chCurve
  };
  backgroundParams: {
    dTemp: number;
    dTint: number;
    sat: [number, number, number, number];
    flags: [number, number, number, number];
  };
  clothingParams: {
    dTemp: number;
    dTint: number;
    sat: [number, number, number, number];
    flags: [number, number, number, number];
  };
  hasToneDelta: boolean;
  hasChannelCurveDelta: boolean;
  hasWbDelta: boolean;
  hasSatDelta: boolean;
  hasVignetteDelta: boolean;
  hasGlobalHslDelta: boolean;
  hasHslDelta: boolean;
  hasColorGradingDelta: boolean;
  hasSubjectDelta: boolean;
  hasBackgroundDelta: boolean;
  hasClothingDelta: boolean;
  needsSemanticMask: boolean;
  localDelta: LocalLayerGpuDelta | null;
  needsLocalMask: boolean;
  usesColorMatchMask?: boolean;
  retouchDelta: RetouchGpuDelta | null;
  needsBeforeImage: boolean;
  /** Exact source grades are restricted to otherwise neutral recipes. */
  useOriginalForColor: boolean;
  useOriginalForMask: boolean;
  /** Preserve the rendered portrait and add only the predicted change in global color. */
  useColorDifference: boolean;
  preserveSpotRepairs: boolean;
  originalResidual: number;
  replayMotion: number;
  /** Live Camera Calibration delta: column-major 3x3 M_new * M_old^-1 + dShadowTint (-1..1). */
  hasCalibrationDelta: boolean;
  calibMatrix3x3: Float32Array;
  dShadowTint: number;
  /** Live Optical Defringe delta: [dPurple, dGreen, 0, 0] + [pLow, pHigh, gLow, gHigh]. */
  hasDefringeDelta: boolean;
  defringeAmounts: [number, number];
  defringeHueBounds: [number, number, number, number];
  /** Live Global Dehaze (-1..1), Global Detail [dClarity, dSharpness, dNoiseRed, dGrain], and Background Blur delta. */
  dGlobalDehaze: number;
  globalDetailDelta: [number, number, number, number];
  hasGlobalSpatialDelta: boolean;
  dBackgroundBlur: number;
  /** Hardware WebGL2 `sampler3D` live Creative 3D LUT & AI Neural/Semantic 3D LUT Color Match deltas. */
  creativeLutStrengths: [number, number] | null;
  colorMatchLutParams: [number, number, number] | null; // [oldStrength, newStrength, protectSkin(0|1)]
}

export interface WebglDarkroomRenderer {
  readonly supported: boolean;
  uploadBaseImage(source: TexImageSource, width: number, height: number): boolean | void;
  uploadBeforeImage(source: TexImageSource | null): void;
  uploadSemanticMask(source: TexImageSource | null): void;
  uploadLocalMask(source: TexImageSource | null): void;
  uploadCreativeLut3D?(rgba17: Uint8Array | null): void;
  uploadColorMatchLut3D?(rgba17: Uint8Array | null): void;
  render(
    delta: DarkroomGpuDelta,
    uvRect?: [number, number, number, number],
    refSize?: [number, number],
    localMaskInRoi?: boolean,
  ): boolean | void;
  dispose(): void;
}

function clamp01(value: number): number {
  if (value <= 0) return 0;
  if (value >= 1) return 1;
  return value;
}

function smoothstep(x: number, edge0: number, edge1: number): number {
  const denom = edge1 - edge0;
  if (Math.abs(denom) < 1e-8) return x >= edge1 ? 1 : 0;
  const t = clamp01((x - edge0) / denom);
  return t * t * (3 - 2 * t);
}

function resolveCurve(curve: ToneCurve | undefined): ToneCurve {
  if (!curve || curve.length !== 5) return IDENTITY_CURVE;
  return curve;
}

function curvesEqual(a: ToneCurve | undefined, b: ToneCurve | undefined): boolean {
  const ca = resolveCurve(a);
  const cb = resolveCurve(b);
  for (let i = 0; i < 5; i += 1) {
    if (Math.abs(ca[i] - cb[i]) > FLOAT_EPS) return false;
  }
  return true;
}

function isIdentityCurve(curve: ToneCurve): boolean {
  return curvesEqual(curve, IDENTITY_CURVE);
}

/**
 * C1 monotonic piecewise-cubic Hermite curve LUT matching backend `retouch/adjustments.py`.
 */
export function buildPchipCurveLut(curve: ToneCurve, size = LUT_SIZE): Float32Array {
  const lut = new Float32Array(size);
  if (isIdentityCurve(curve)) {
    for (let i = 0; i < size; i += 1) {
      lut[i] = i / (size - 1);
    }
    return lut;
  }

  const h = 0.25;
  const d = [
    (curve[1] - curve[0]) / h,
    (curve[2] - curve[1]) / h,
    (curve[3] - curve[2]) / h,
    (curve[4] - curve[3]) / h,
  ];
  const m = [0, 0, 0, 0, 0];
  for (let k = 1; k <= 3; k += 1) {
    if (d[k - 1] * d[k] > 0) {
      m[k] = (2 * d[k - 1] * d[k]) / (d[k - 1] + d[k]);
    }
  }
  const endpointSlope = (d0: number, d1: number): number => {
    const val = 1.5 * d0 - 0.5 * d1;
    if (val * d0 <= 0) return 0;
    if (d0 * d1 <= 0 && Math.abs(val) > 3 * Math.abs(d0)) return 3 * d0;
    return val;
  };
  m[0] = endpointSlope(d[0], d[1]);
  m[4] = endpointSlope(d[3], d[2]);

  for (let i = 0; i < size; i += 1) {
    const x = i / (size - 1);
    const seg = Math.min(3, Math.floor(x / h));
    const t = (x - seg * h) / h;
    const t2 = t * t;
    const t3 = t2 * t;
    const h00 = 2 * t3 - 3 * t2 + 1;
    const h10 = t3 - 2 * t2 + t;
    const h01 = -2 * t3 + 3 * t2;
    const h11 = t3 - t2;
    const y = h00 * curve[seg] + h10 * h * m[seg] + h01 * curve[seg + 1] + h11 * h * m[seg + 1];
    lut[i] = clamp01(y);
  }
  return lut;
}

function sampleLut(lut: Float32Array, x: number): number {
  const n = lut.length;
  const scaled = clamp01(x) * (n - 1);
  const lo = Math.min(n - 2, Math.floor(scaled));
  const frac = scaled - lo;
  return lut[lo] + (lut[lo + 1] - lut[lo]) * frac;
}

// These samples depend only on the live table resolution, never on a photo.
const LINEAR_LIGHT = Float64Array.from({ length: LUT_SIZE }, (_, i) => {
  const x = i / (LUT_SIZE - 1);
  return x > 0.08 ? Math.pow((x + 0.16) / 1.16, 3) : x * 100 / 903.3;
});
const LINEAR_CURVE = buildPchipCurveLut(IDENTITY_CURVE);
const IDENTITY_ROW = Uint8Array.from({ length: LUT_SIZE * 4 }, (_, i) => i >> 2);
const IDENTITY_FLOAT_ROW = Float32Array.from(IDENTITY_ROW, (v) => v / 255);

/**
 * Sample the backend Lab L* transfer (_tone_lut) at the live preview resolution.
 */
export function buildToneLut256(color: ColorAdjustments): Float32Array {
  const out = new Float32Array(LUT_SIZE);
  const curve = resolveCurve(color.curve);
  const curveLut = isIdentityCurve(curve) ? LINEAR_CURVE : buildPchipCurveLut(curve);
  const expGain = Math.pow(2, color.exposure);
  const contrastGain = Math.pow(2, color.contrast);
  const invSpan = 1 / Math.max(1e-4, color.white_point - color.black_point);
  const invGamma = 1 / Math.max(0.1, color.gamma);
  const recovery = -0.27 * Math.min(0, color.highlights) - 0.17 * Math.min(0, color.whites);
  const overflow = color.exposure > 0 && recovery > 0 ? new Float32Array(LUT_SIZE) : null;
  let shadowPeak = -Infinity;

  for (let i = 0; i < LUT_SIZE; i += 1) {
    const exposed = LINEAR_LIGHT[i] * expGain;
    let level = exposed > 0.008856 ? 1.16 * Math.cbrt(exposed) - 0.16 : exposed * 9.033;
    if (overflow) overflow[i] = Math.max(level - 1, 0) * contrastGain;
    level = (Math.min(level, 1) - 0.5) * contrastGain + 0.5;
    const shadowBell = smoothstep(level, 0.015, 0.14) * (1 - smoothstep(level, 0.12, 0.68));
    let shadowShift = 0.32 * color.shadows * shadowBell;
    if (color.shadows < 0) {
      // The backend reserves 15% of the incoming slope through the toe.
      const freeSlope = 0.85 * level + shadowShift;
      shadowPeak = Math.max(shadowPeak, freeSlope);
      shadowShift += shadowPeak - freeSlope;
    }
    level += shadowShift;
    level += 0.27 * color.highlights * smoothstep(level, 0.37, 0.98);
    level += 0.17 * color.blacks * (1 - smoothstep(level, 0.0, 0.28));
    level += 0.17 * color.whites * smoothstep(level, 0.71, 1.0);
    out[i] = level;
  }

  // Reuse the headroom left by the recovery sliders before points, gamma and curves.
  const room = Math.min(recovery, 1 - out[LUT_SIZE - 1]);
  for (let i = 0; i < LUT_SIZE; i += 1) {
    let level = out[i];
    if (overflow && room > 0) level += room * overflow[i] / (room + overflow[i]);
    const normalized = Math.pow(clamp01((level - color.black_point) * invSpan), invGamma);
    out[i] = sampleLut(curveLut, normalized);
  }
  return out;
}

/**
 * The preview already includes the old transfer. Estimate the change at each
 * displayed value, keeping both sides of a folded or clipped curve. A small
 * movement then stays bounded by the largest change in the original table.
 */
function composeLevels(oldLut: Float32Array, newLut: Float32Array): Float32Array {
  const n = LUT_SIZE;
  const changes = new Float32Array(n);
  const weights = new Float32Array(n);
  for (let i = 0; i < n; i += 1) {
    const x = clamp01(oldLut[i]) * (n - 1);
    const lo = Math.min(n - 2, Math.floor(x));
    const t = x - lo;
    const delta = newLut[i] - oldLut[i];
    changes[lo] += (1 - t) * delta;
    changes[lo + 1] += t * delta;
    weights[lo] += 1 - t;
    weights[lo + 1] += t;
  }

  // Interpolate across skipped levels. Outside the old range, extend the
  // endpoint change rather than clamping partially masked pixels to it.
  let prior = -1;
  for (let i = 0; i < n; i += 1) {
    if (weights[i] < 1e-5) continue;
    changes[i] /= weights[i];
    for (let k = prior + 1; k < i; k += 1) {
      changes[k] = prior < 0
        ? changes[i]
        : changes[prior] + (changes[i] - changes[prior]) * ((k - prior) / (i - prior));
    }
    prior = i;
  }
  if (prior >= 0) changes.fill(changes[prior], prior + 1);
  for (let i = 0; i < n; i += 1) {
    changes[i] = clamp01(i / (n - 1) + changes[i]);
  }
  return changes;
}

/** Exposure is already represented in the tables. Accept the old argument for existing callers. */
export function buildInverseCompositionLut256(
  oldLut: Float32Array, newLut: Float32Array, _fallbackExposureDelta = 0,
): Uint8Array {
  const mapped = composeLevels(oldLut, newLut);
  const table = new Uint8Array(LUT_SIZE);
  for (let i = 0; i < LUT_SIZE; ++i) table[i] = Math.round(mapped[i] * 255);
  return table;
}

function srgbToLinear(c: number): number {
  return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}

/**
 * Exact match for backend `pro_color._hue_to_lab_direction`:
 * HSV(hueDeg, 1.0, 0.82) -> sRGB -> CIE Lab unit (a*, b*) vector.
 */
function hueToLabDirection(hueDeg: number): [number, number] {
  const h = ((hueDeg % 360) + 360) % 360;
  const v = 0.82;
  const c = v;
  const x = c * (1 - Math.abs(((h / 60) % 2) - 1));
  let r = 0;
  let g = 0;
  let b = 0;
  if (h < 60) [r, g, b] = [c, x, 0];
  else if (h < 120) [r, g, b] = [x, c, 0];
  else if (h < 180) [r, g, b] = [0, c, x];
  else if (h < 240) [r, g, b] = [0, x, c];
  else if (h < 300) [r, g, b] = [x, 0, c];
  else [r, g, b] = [c, 0, x];

  const lr = srgbToLinear(r);
  const lg = srgbToLinear(g);
  const lb = srgbToLinear(b);
  const X = (0.4124564 * lr + 0.3575761 * lg + 0.1804375 * lb) / 0.95047;
  const Y = 0.2126729 * lr + 0.7151522 * lg + 0.072175 * lb;
  const Z = (0.0193339 * lr + 0.119192 * lg + 0.9503041 * lb) / 1.08883;

  const f = (t: number) => (t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116);
  const fx = f(X);
  const fy = f(Y);
  const fz = f(Z);
  const a = 500 * (fx - fy);
  const bb = 200 * (fy - fz);
  const norm = Math.hypot(a, bb);
  if (norm < 1e-6) {
    const rad = (hueDeg * Math.PI) / 180;
    return [Math.cos(rad), Math.sin(rad)];
  }
  return [a / norm, bb / norm];
}

function packColorGrading(settings: ColorGradingSettings | undefined): ColorGradingGpuPack {
  const cg = settings ?? defaultColorGrading();
  const packWheel = (w: { hue: number; saturation: number; luminance: number }): [number, number, number] => {
    const [da, db] = hueToLabDirection(w.hue);
    const satScale = (w.saturation / 100) * 26.0;
    const dl = (w.luminance / 100) * 18.0;
    return [dl, da * satScale, db * satScale];
  };
  return {
    shadows: packWheel(cg.shadows),
    midtones: packWheel(cg.midtones),
    highlights: packWheel(cg.highlights),
    blending: cg.blending,
    balance: cg.balance,
  };
}

function colorGradingEqual(a: ColorGradingSettings | undefined, b: ColorGradingSettings | undefined): boolean {
  const ca = a ?? defaultColorGrading();
  const cb = b ?? defaultColorGrading();
  const wheelEq = (
    w1: { hue: number; saturation: number; luminance: number },
    w2: { hue: number; saturation: number; luminance: number },
  ) =>
    Math.abs(w1.hue - w2.hue) <= 0.05 &&
    Math.abs(w1.saturation - w2.saturation) <= 0.05 &&
    Math.abs(w1.luminance - w2.luminance) <= 0.05;
  return (
    wheelEq(ca.shadows, cb.shadows) &&
    wheelEq(ca.midtones, cb.midtones) &&
    wheelEq(ca.highlights, cb.highlights) &&
    Math.abs(ca.blending - cb.blending) <= 0.05 &&
    Math.abs(ca.balance - cb.balance) <= 0.05
  );
}

function computeScopeParams(cur: ColorAdjustments, old: ColorAdjustments): ScopeGpuParams {
  const hasToneDelta =
    Math.abs(cur.exposure - old.exposure) > FLOAT_EPS ||
    Math.abs(cur.contrast - old.contrast) > FLOAT_EPS ||
    Math.abs(cur.shadows - old.shadows) > FLOAT_EPS ||
    Math.abs(cur.highlights - old.highlights) > FLOAT_EPS ||
    Math.abs(cur.blacks - old.blacks) > FLOAT_EPS ||
    Math.abs(cur.whites - old.whites) > FLOAT_EPS ||
    Math.abs(cur.black_point - old.black_point) > FLOAT_EPS ||
    Math.abs(cur.white_point - old.white_point) > FLOAT_EPS ||
    Math.abs(cur.gamma - old.gamma) > FLOAT_EPS ||
    !curvesEqual(cur.curve, old.curve);

  const hasChannelCurveDelta =
    !curvesEqual(cur.curve_red, old.curve_red) ||
    !curvesEqual(cur.curve_green, old.curve_green) ||
    !curvesEqual(cur.curve_blue, old.curve_blue);

  const dTemp = cur.temperature - old.temperature;
  const dTint = cur.tint - old.tint;
  const hasWbDelta = Math.abs(dTemp) > FLOAT_EPS || Math.abs(dTint) > FLOAT_EPS;

  const hasSatDelta =
    Math.abs(cur.vibrance - old.vibrance) > FLOAT_EPS ||
    Math.abs(cur.saturation - old.saturation) > FLOAT_EPS;

  const hslDeltaVec4 = new Float32Array(HUE_ORDER.length * 4);
  let hasHslDelta = false;
  let requiresBandReplay = false;
  for (let i = 0; i < HUE_ORDER.length; i += 1) {
    const key = HUE_ORDER[i];
    const nb = cur.hsl?.[key];
    const ob = old.hsl?.[key];
    const dHue = (nb?.hue ?? 0) - (ob?.hue ?? 0);
    const dSat = (nb?.saturation ?? 0) - (ob?.saturation ?? 0);
    const dLight = (nb?.lightness ?? 0) - (ob?.lightness ?? 0);
    const curSatLimit = nb?.saturation_limit ?? 1;
    const oldSatLimit = ob?.saturation_limit ?? 1;
    const satLimitChanged = Math.abs(curSatLimit - oldSatLimit) > FLOAT_EPS;
    const oldBandActive =
      Math.abs(ob?.hue ?? 0) > FLOAT_EPS ||
      Math.abs(ob?.saturation ?? 0) > FLOAT_EPS ||
      Math.abs(ob?.lightness ?? 0) > FLOAT_EPS;
    const hasShiftDelta =
      Math.abs(dHue) > FLOAT_EPS ||
      Math.abs(dSat) > FLOAT_EPS ||
      Math.abs(dLight) > FLOAT_EPS;
    if (satLimitChanged && oldBandActive) {
      requiresBandReplay = true;
    }
    if (hasShiftDelta || (satLimitChanged && oldBandActive)) {
      hasHslDelta = true;
    }
    hslDeltaVec4[i * 4] = dHue;
    hslDeltaVec4[i * 4 + 1] = dSat;
    hslDeltaVec4[i * 4 + 2] = dLight;
    hslDeltaVec4[i * 4 + 3] = curSatLimit;
  }

  const oldTone = hasToneDelta ? buildToneLut256(old) : null;
  const newTone = hasToneDelta ? buildToneLut256(cur) : null;
  const toneLut = oldTone && newTone ? composeLevels(oldTone, newTone) : null;
  const redLut = !curvesEqual(cur.curve_red, old.curve_red)
    ? buildInverseCompositionLut256(
        buildPchipCurveLut(resolveCurve(old.curve_red)),
        buildPchipCurveLut(resolveCurve(cur.curve_red)),
      )
    : null;
  const greenLut = !curvesEqual(cur.curve_green, old.curve_green)
    ? buildInverseCompositionLut256(
        buildPchipCurveLut(resolveCurve(old.curve_green)),
        buildPchipCurveLut(resolveCurve(cur.curve_green)),
      )
    : null;
  const blueLut = !curvesEqual(cur.curve_blue, old.curve_blue)
    ? buildInverseCompositionLut256(
        buildPchipCurveLut(resolveCurve(old.curve_blue)),
        buildPchipCurveLut(resolveCurve(cur.curve_blue)),
      )
    : null;

  return {
    dTemp,
    dTint,
    oldVibrance: old.vibrance,
    oldSaturation: old.saturation,
    newVibrance: cur.vibrance,
    newSaturation: cur.saturation,
    hasToneDelta,
    hasChannelCurveDelta,
    hasWbDelta,
    hasSatDelta,
    hasHslDelta,
    requiresBandReplay,
    hslDeltaVec4,
    oldTone,
    newTone,
    toneLut,
    redLut,
    greenLut,
    blueLut,
  };
}

function highlightRolloff(color: ColorAdjustments): number {
  return clamp01(Math.min(color.exposure * 6, -Math.min(color.highlights, color.whites) * 8));
}

function scopeHasAnyDelta(s: ScopeGpuParams): boolean {
  return s.hasToneDelta || s.hasChannelCurveDelta || s.hasWbDelta || s.hasSatDelta || s.hasHslDelta;
}

function writeLutRow(
  dst: Uint8Array, row: number, s: ScopeGpuParams, display: Float32Array | null,
): void {
  const rowOffset = row * LUT_SIZE * 4;
  if (!s.toneLut && !s.redLut && !s.greenLut && !s.blueLut) {
    dst.set(IDENTITY_ROW, rowOffset);
    display?.set(IDENTITY_FLOAT_ROW, rowOffset);
    return;
  }
  for (let i = 0; i < LUT_SIZE; i += 1) {
    const idx = rowOffset + i * 4;
    dst[idx] = s.toneLut ? Math.round(s.toneLut[i] * 255) : i;
    dst[idx + 1] = s.redLut ? s.redLut[i] : i;
    dst[idx + 2] = s.greenLut ? s.greenLut[i] : i;
    dst[idx + 3] = s.blueLut ? s.blueLut[i] : i;
    if (display) {
      display[idx] = s.toneLut ? s.toneLut[i] : i / 255;
      display[idx + 1] = dst[idx + 1] / 255;
      display[idx + 2] = dst[idx + 2] / 255;
      display[idx + 3] = dst[idx + 3] / 255;
    }
  }
}

function writeAbsoluteRow(
  dst: Float32Array, row: number, color: ColorAdjustments, levels: Float32Array | null,
): void {
  const channel = (curve: ToneCurve | undefined) =>
    curve && !isIdentityCurve(curve) ? buildPchipCurveLut(curve) : null;
  const tone = levels ?? buildToneLut256(color);
  const red = channel(color.curve_red) ?? LINEAR_CURVE;
  const green = channel(color.curve_green) ?? LINEAR_CURVE;
  const blue = channel(color.curve_blue) ?? LINEAR_CURVE;
  for (let i = 0; i < LUT_SIZE; i += 1) {
    const offset = 4 * (row * LUT_SIZE + i);
    dst[offset] = tone[i];
    dst[offset + 1] = red[i];
    dst[offset + 2] = green[i];
    dst[offset + 3] = blue[i];
  }
}

// Recipes contain normalized JSON data. Comparing a pair of long brush
// paths must not allocate a multi-megabyte string on every slider tick.
function sameEditValue(a: unknown, b: unknown): boolean {
  if (a === b) return true;
  if (!a || !b || typeof a !== "object" || typeof b !== "object") return false;
  if (Array.isArray(a)) {
    if (!Array.isArray(b) || a.length !== b.length) return false;
    for (let i = 0; i < a.length; i += 1) {
      if (a[i] !== b[i] && !sameEditValue(a[i], b[i])) return false;
    }
    return true;
  }
  if (Array.isArray(b)) return false;

  // As in the saved recipe, an omitted optional field matches undefined.
  const left = a as Record<string, unknown>;
  const right = b as Record<string, unknown>;
  for (const key in left) {
    if (!Object.hasOwn(left, key) || left[key] === undefined) continue;
    if (!Object.hasOwn(right, key) || !sameEditValue(left[key], right[key])) return false;
  }
  for (const key in right) {
    if (!Object.hasOwn(right, key) || right[key] === undefined) continue;
    if (!Object.hasOwn(left, key) || left[key] === undefined) return false;
  }
  return true;
}

function localLayerGeometryEqual(a: LocalAdjustment, b: LocalAdjustment): boolean {
  return (
    a.id === b.id &&
    a.visible === b.visible &&
    (a.mask_type ?? "brush") === (b.mask_type ?? "brush") &&
    Math.abs((a.feather ?? 0) - (b.feather ?? 0)) <= FLOAT_EPS &&
    Boolean(a.invert) === Boolean(b.invert) &&
    sameEditValue(a.strokes, b.strokes) &&
    sameEditValue(a.linear_gradient ?? null, b.linear_gradient ?? null) &&
    sameEditValue(a.radial_gradient ?? null, b.radial_gradient ?? null) &&
    sameEditValue(a.modifiers ?? [], b.modifiers ?? []) &&
    sameEditValue(a.range_mask ?? null, b.range_mask ?? null) &&
    sameEditValue(a.interactive_prompt ?? null, b.interactive_prompt ?? null)
  );
}

function resolveSingleLocalLayerGpuDelta(
  curLayers: LocalAdjustment[],
  renLayers: LocalAdjustment[],
  activeMaskLayerId?: string | null,
): { ok: boolean; delta: LocalLayerGpuDelta | null } {
  if (sameEditValue(curLayers, renLayers)) {
    return { ok: true, delta: null };
  }
  if (!activeMaskLayerId || curLayers.length !== renLayers.length) {
    return { ok: false, delta: null };
  }
  let targetDelta: LocalLayerGpuDelta | null = null;
  for (let i = 0; i < curLayers.length; i += 1) {
    const c = curLayers[i];
    const r = renLayers[i];
    if (sameEditValue(c, r)) continue;
    if (c.id !== activeMaskLayerId || !c.visible || !localLayerGeometryEqual(c, r)) {
      return { ok: false, delta: null };
    }
    const ca: LocalToneAdjustments = c.adjustments;
    const ra: LocalToneAdjustments = r.adjustments;
    // Highlights/shadows/whites/blacks or opacity changes fall back cleanly to authoritative 16-bit backend
    if (
      Math.abs(c.opacity - r.opacity) > FLOAT_EPS ||
      Math.abs(ca.highlights - ra.highlights) > FLOAT_EPS ||
      Math.abs(ca.shadows - ra.shadows) > FLOAT_EPS ||
      Math.abs((ca.whites ?? 0) - (ra.whites ?? 0)) > FLOAT_EPS ||
      Math.abs((ca.blacks ?? 0) - (ra.blacks ?? 0)) > FLOAT_EPS
    ) {
      return { ok: false, delta: null };
    }
    const dClarity = (ca.clarity ?? 0) - (ra.clarity ?? 0);
    const dSharpness = (ca.sharpness ?? 0) - (ra.sharpness ?? 0);
    const dDehaze = (ca.dehaze ?? 0) - (ra.dehaze ?? 0);
    const dHueShift = (ca.hue_shift ?? 0) - (ra.hue_shift ?? 0);
    const dExposure = ca.exposure - ra.exposure;
    const dContrast = ca.contrast - ra.contrast;
    const dTemp = ca.temperature - ra.temperature;
    const dTint = ca.tint - ra.tint;
    const dSaturation = ca.saturation - ra.saturation;
    // Deeply desaturated 8-bit base pixels (<= -0.85) have lost chroma; let the 16-bit backend re-render.
    if (Math.abs(dSaturation) > FLOAT_EPS && ra.saturation <= -0.85) {
      return { ok: false, delta: null };
    }
    const satScale =
      Math.abs(dSaturation) > FLOAT_EPS
        ? Math.max(0, 1 + ca.saturation) / Math.max(0.15, 1 + ra.saturation)
        : 1;
    const hasAnyGpuDelta =
      Math.abs(dClarity) > FLOAT_EPS ||
      Math.abs(dSharpness) > FLOAT_EPS ||
      Math.abs(dDehaze) > FLOAT_EPS ||
      Math.abs(dHueShift) > FLOAT_EPS ||
      Math.abs(dExposure) > FLOAT_EPS ||
      Math.abs(dContrast) > FLOAT_EPS ||
      Math.abs(dTemp) > FLOAT_EPS ||
      Math.abs(dTint) > FLOAT_EPS ||
      Math.abs(dSaturation) > FLOAT_EPS;
    if (!hasAnyGpuDelta) continue;
    targetDelta = {
      layerId: c.id,
      opacity: c.opacity,
      dClarity,
      dSharpness,
      dDehaze,
      dHueShift,
      dExposure,
      dContrast,
      dTemp,
      dTint,
      satScale,
    };
  }
  return { ok: true, delta: targetDelta };
}

function clampRange(value: number, min: number, max: number): number {
  if (value <= min) return min;
  if (value >= max) return max;
  return value;
}

function resolveRetouchGpuDelta(
  current: WorkbenchRecipe,
  rendered: WorkbenchRecipe,
  options?: {
    hasBeforeImage?: boolean;
    hasSemanticMask?: boolean;
    faceDiagnostics?: FaceDiagnostic[];
  },
): { ok: boolean; delta: RetouchGpuDelta | null; needsBeforeImage: boolean } {
  const currentOverrides = current.strength_overrides;
  const renderedOverrides = rendered.strength_overrides;
  const curObj = (currentOverrides ?? {}) as unknown as Record<string, unknown>;
  const renObj = (renderedOverrides ?? {}) as unknown as Record<string, unknown>;
  const keys = new Set([...Object.keys(curObj), ...Object.keys(renObj)]);

  let dSmooth = 0;
  let dWhiten = 0;
  let dWarmth = 0;
  let dHighlightRec = 0;
  let dShadowLift = 0;
  let dUnify = 0;
  const changedFaces = !sameEditValue(current.face_edits, rendered.face_edits);
  let anyRetouchChanged = changedFaces;

  for (const key of keys) {
    const cv = curObj[key];
    const rv = renObj[key];
    if (cv === rv) continue;
    if (Object.hasOwn(Object.prototype, key) || !isGpuLiveRetouchKey(key)) {
      return { ok: false, delta: null, needsBeforeImage: false };
    }
    const cNum = typeof cv === "number" && Number.isFinite(cv) ? cv : 0;
    const rNum = typeof rv === "number" && Number.isFinite(rv) ? rv : 0;
    const diff = cNum - rNum;
    if (Math.abs(diff) <= FLOAT_EPS) continue;
    anyRetouchChanged = true;

    if (key in GPU_RETOUCH_SMOOTH_WEIGHTS) {
      dSmooth += diff * GPU_RETOUCH_SMOOTH_WEIGHTS[key];
    } else if (key in GPU_RETOUCH_WHITEN_WEIGHTS) {
      dWhiten += diff * GPU_RETOUCH_WHITEN_WEIGHTS[key];
    } else if (key === "skin_tone_unify") {
      dUnify += diff;
    } else if (key === "warmth_shift") {
      dWarmth += diff;
    } else if (key === "highlight_recovery") {
      dHighlightRec += diff;
    } else if (key === "shadow_lift") {
      dShadowLift += diff;
    }
  }

  if (!anyRetouchChanged) {
    return { ok: true, delta: null, needsBeforeImage: false };
  }

  const faces = resolveRetouchFaces(current, rendered, options?.faceDiagnostics, Boolean(options?.hasSemanticMask));
  const corrections = current.adjustments.mask_corrections;
  const skinChanged = changedFaces || Boolean(dUnify || dSmooth || dWhiten);
  if (faces === false || (dUnify && !faces) ||
      (skinChanged && (corrections?.skin?.length || corrections?.protect?.length))) {
    return { ok: false, delta: null, needsBeforeImage: false };
  }
  const hasBefore = Boolean(options?.hasBeforeImage);
  const clampedSmooth = clampRange(dSmooth, -1.0, 1.0);
  // Pulling smoothing down requires the original before frame for faithful texture restoration.
  const restoresTexture = faces ? faces.restoresTexture : clampedSmooth < -FLOAT_EPS;
  if (restoresTexture && !hasBefore) {
    return { ok: false, delta: null, needsBeforeImage: false };
  }

  const blendFactor =
    clampedSmooth < 0
      ? clampRange(1.0 + clampedSmooth * 0.95, 0.0, 1.0)
      : hasBefore
        ? clampRange(1.0 + clampedSmooth * 0.45, 1.0, 1.45)
        : 1.0;
  const smoothLift = clampedSmooth > 0 ? clampRange(clampedSmooth * 0.72, 0.0, 0.78) : 0;
  const needsBeforeImage = hasBefore && restoresTexture;

  return {
    ok: true,
    needsBeforeImage,
    delta: {
      blendFactor,
      smoothLift,
      whitenLift: clampRange(dWhiten, -1.0, 1.0),
      faces,
      noFaces: options?.faceDiagnostics?.length === 0,
      bakedTone: [
        renderedOverrides?.warmth_shift ?? 0,
        renderedOverrides?.shadow_lift ?? 0,
        renderedOverrides?.highlight_recovery ?? 0,
      ],
      warmthLift: clampRange(dWarmth, -2.0, 2.0),
      shadowLift: clampRange(dShadowLift, -1.0, 1.0),
      highlightRecovery: clampRange(dHighlightRec, -1.0, 1.0),
      hasBeforeImage: hasBefore,
      useSemanticMask: Boolean(options?.hasSemanticMask),
    },
  };
}

const IDENTITY_MAT3 = new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1]);

export function decodeLut3dRgba17B64(b64: string | null | undefined): Uint8Array | null {
  if (!b64) return null;
  try {
    const raw = atob(b64);
    if (raw.length !== 17 * 17 * 17 * 4) return null;
    const out = new Uint8Array(raw.length);
    for (let i = 0; i < raw.length; i += 1) {
      out[i] = raw.charCodeAt(i);
    }
    return out;
  } catch {
    return null;
  }
}

export function buildColorMatchGpuKey(cm: ColorMatchSettings | null | undefined): string | null {
  if (!cm || !cm.reference_path.trim()) return null;
  // A single RGB lookup and a scalar delta cannot represent regions or two axes.
  if (cm.region_match || (cm.match_area && cm.match_area !== "all") ||
      cm.tone_strength != null || cm.color_strength != null) return null;
  return `${cm.reference_path}|${cm.method}|${cm.histogram_match ? 1 : 0}|${cm.protect_skin ? 1 : 0}|0`;
}

/**
 * Exact 3x3 row-normalized linear sRGB Camera Calibration matrix matching Python `pro_color.py`.
 * Returned in column-major order for WebGL2 `gl.uniformMatrix3fv(loc, false, mat)`.
 */
function buildCameraCalibrationColMajor(cal: CameraCalibrationSettings | null | undefined): Float32Array {
  if (!cal) return new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1]);
  const rh = ((cal.red_hue ?? 0) / 100) * 0.42;
  const gh = ((cal.green_hue ?? 0) / 100) * 0.42;
  const bh = ((cal.blue_hue ?? 0) / 100) * 0.42;

  let colR = [1 - Math.abs(rh), Math.max(0, rh), Math.max(0, -rh)];
  let colG = [Math.max(0, -gh), 1 - Math.abs(gh), Math.max(0, gh)];
  let colB = [Math.max(0, bh), Math.max(0, -bh), 1 - Math.abs(bh)];

  const scaleCol = (c: number[], satPct: number): number[] => {
    const s = (satPct / 100) * 0.55;
    const m = (c[0] + c[1] + c[2]) / 3;
    return [c[0] + s * (c[0] - m), c[1] + s * (c[1] - m), c[2] + s * (c[2] - m)];
  };
  colR = scaleCol(colR, cal.red_saturation ?? 0);
  colG = scaleCol(colG, cal.green_saturation ?? 0);
  colB = scaleCol(colB, cal.blue_saturation ?? 0);

  // Normalize each row so neutral grays remain invariant
  for (let r = 0; r < 3; r += 1) {
    const sum = colR[r] + colG[r] + colB[r];
    const safe = Math.abs(sum) < 1e-6 ? 1 : sum;
    colR[r] /= safe;
    colG[r] /= safe;
    colB[r] /= safe;
  }
  return new Float32Array([
    colR[0], colR[1], colR[2],
    colG[0], colG[1], colG[2],
    colB[0], colB[1], colB[2],
  ]);
}

function invertColMajor3x3(m: Float32Array): Float32Array | null {
  const m00 = m[0], m10 = m[1], m20 = m[2];
  const m01 = m[3], m11 = m[4], m21 = m[5];
  const m02 = m[6], m12 = m[7], m22 = m[8];
  const c00 = m11 * m22 - m12 * m21;
  const c01 = -(m10 * m22 - m12 * m20);
  const c02 = m10 * m21 - m11 * m20;
  const det = m00 * c00 + m01 * c01 + m02 * c02;
  if (Math.abs(det) < 1e-6) return null;
  const invDet = 1 / det;
  return new Float32Array([
    c00 * invDet,
    c01 * invDet,
    c02 * invDet,
    -(m01 * m22 - m02 * m21) * invDet,
    (m00 * m22 - m02 * m20) * invDet,
    -(m00 * m21 - m01 * m20) * invDet,
    (m01 * m12 - m02 * m11) * invDet,
    -(m00 * m12 - m02 * m10) * invDet,
    (m00 * m11 - m01 * m10) * invDet,
  ]);
}

function multiplyColMajor3x3(a: Float32Array, b: Float32Array): Float32Array {
  // Returns A * B in column-major order
  const out = new Float32Array(9);
  for (let col = 0; col < 3; col += 1) {
    const b0 = b[col * 3], b1 = b[col * 3 + 1], b2 = b[col * 3 + 2];
    for (let row = 0; row < 3; row += 1) {
      out[col * 3 + row] = a[row] * b0 + a[3 + row] * b1 + a[6 + row] * b2;
    }
  }
  return out;
}

function nonGpuFieldsMatch(current: WorkbenchRecipe, rendered: WorkbenchRecipe): boolean {
  if (current.preset !== rendered.preset) return false;

  const ca = current.adjustments;
  const ra = rendered.adjustments;
  if ((ca.ai_skin ?? 0) !== (ra.ai_skin ?? 0)) return false;
  if (!sameEditValue(ca.ai_color ?? null, ra.ai_color ?? null)) return false;
  if ((ca.cleanup_id ?? null) !== (ra.cleanup_id ?? null)) return false;
  if (!sameEditValue(ca.framing, ra.framing)) return false;
  if (!sameEditValue(ca.backdrop ?? null, ra.backdrop ?? null)) return false;
  if ((ca.background_blur_mode ?? "depth_3d") !== (ra.background_blur_mode ?? "depth_3d")) return false;
  if (Math.abs((ca.depth_focal_plane ?? 0.78) - (ra.depth_focal_plane ?? 0.78)) > FLOAT_EPS) return false;
  if ((ca.depth_auto_focus ?? true) !== (ra.depth_auto_focus ?? true)) return false;
  if (Math.abs((ca.depth_aperture ?? 0.65) - (ra.depth_aperture ?? 0.65)) > FLOAT_EPS) return false;
  if (!sameEditValue(ca.relight ?? null, ra.relight ?? null)) return false;
  if (!sameEditValue(ca.restore ?? null, ra.restore ?? null)) return false;
  if (!sameEditValue(ca.facial_details, ra.facial_details)) return false;
  if (!sameEditValue(ca.repairs, ra.repairs)) return false;
  if (!sameEditValue(ca.mask_corrections, ra.mask_corrections)) return false;
  if (!sameEditValue(ca.dodge_burn_strokes ?? [], ra.dodge_burn_strokes ?? [])) return false;
  if (!sameEditValue(ca.frequency_separation ?? null, ra.frequency_separation ?? null)) return false;
  if (!sameEditValue(ca.liquify_strokes ?? [], ra.liquify_strokes ?? [])) return false;
  if (!sameEditValue(ca.liquify_freeze_strokes ?? [], ra.liquify_freeze_strokes ?? [])) return false;
  return true;
}

function isNonNeutralColorAdjustments(c?: ColorAdjustments | null): boolean {
  if (!c) return false;
  if (
    Math.abs(c.exposure) > FLOAT_EPS ||
    Math.abs(c.contrast) > FLOAT_EPS ||
    Math.abs(c.highlights) > FLOAT_EPS ||
    Math.abs(c.shadows) > FLOAT_EPS ||
    Math.abs(c.whites) > FLOAT_EPS ||
    Math.abs(c.blacks) > FLOAT_EPS ||
    Math.abs(c.temperature) > FLOAT_EPS ||
    Math.abs(c.tint) > FLOAT_EPS ||
    Math.abs(c.vibrance) > FLOAT_EPS ||
    Math.abs(c.saturation) > FLOAT_EPS ||
    Math.abs(c.black_point) > FLOAT_EPS ||
    Math.abs(c.white_point - 1) > FLOAT_EPS ||
    Math.abs(c.gamma - 1) > FLOAT_EPS ||
    !curvesEqual(c.curve, IDENTITY_CURVE) ||
    !curvesEqual(c.curve_red, IDENTITY_CURVE) ||
    !curvesEqual(c.curve_green, IDENTITY_CURVE) ||
    !curvesEqual(c.curve_blue, IDENTITY_CURVE)
  ) {
    return true;
  }
  const hsl = c.hsl ?? {};
  for (const h of HUE_ORDER) {
    const band = hsl[h];
    if (
      band &&
      (Math.abs(band.hue ?? 0) > FLOAT_EPS ||
        Math.abs(band.saturation ?? 0) > FLOAT_EPS ||
        Math.abs(band.lightness ?? 0) > FLOAT_EPS)
    ) {
      return true;
    }
  }
  return false;
}

function hasNonNeutralBakedBackgroundColor(rendered: WorkbenchRecipe): boolean {
  const ra = rendered.adjustments;
  const bd = ra.backdrop;
  if (
    bd &&
    (bd.replace_mode !== "none" ||
      (bd.cleanup_strength ?? 0) > FLOAT_EPS ||
      (bd.edge_extend ?? 0) > FLOAT_EPS)
  ) {
    return true;
  }
  if (isNonNeutralColorAdjustments(ra.color) || isNonNeutralColorAdjustments(ra.background)) {
    return true;
  }
  if (!colorGradingEqual(ra.color_grading, undefined)) return true;
  const cal = ra.camera_calibration;
  if (
    cal &&
    (Math.abs(cal.shadow_tint ?? 0) > FLOAT_EPS ||
      Math.abs(cal.red_hue ?? 0) > FLOAT_EPS ||
      Math.abs(cal.red_saturation ?? 0) > FLOAT_EPS ||
      Math.abs(cal.green_hue ?? 0) > FLOAT_EPS ||
      Math.abs(cal.green_saturation ?? 0) > FLOAT_EPS ||
      Math.abs(cal.blue_hue ?? 0) > FLOAT_EPS ||
      Math.abs(cal.blue_saturation ?? 0) > FLOAT_EPS)
  ) {
    return true;
  }
  if (ra.lut?.asset_id && (ra.lut.strength ?? 0) > FLOAT_EPS) return true;
  if (effectiveColorMatchStrength(rendered.color_match) > FLOAT_EPS) {
    return true;
  }
  if (Math.abs(ra.dehaze ?? 0) > FLOAT_EPS) return true;
  if (ra.relight && ra.relight.preset !== "none" && (ra.relight.strength ?? 0) > FLOAT_EPS) {
    return true;
  }
  if ((ra.ai_color?.strength ?? 0) > FLOAT_EPS) return true;
  if (Math.abs(ra.vignette_amount ?? 0) > VIGNETTE_EPS) return true;
  if (ra.local_adjustments?.some((l) => l.visible && l.opacity > FLOAT_EPS)) return true;
  return false;
}

function absoluteHsl(color: ColorAdjustments): Float32Array {
  const out = new Float32Array(HUE_ORDER.length * 4);
  HUE_ORDER.forEach((hue, i) => {
    const band = color.hsl?.[hue];
    out[i * 4] = band?.hue ?? 0;
    out[i * 4 + 1] = band?.saturation ?? 0;
    out[i * 4 + 2] = band?.lightness ?? 0;
    out[i * 4 + 3] = band?.saturation_limit ?? 1;
  });
  return out;
}

function otherEdits(edits: EditSettings, maskedSaturation: boolean): EditSettings {
  if (maskedSaturation) {
    const omit = (scope: ColorAdjustments) => ({ ...scope, saturation: 0, vibrance: 0 });
    return {
      ...edits, subject: omit(edits.subject), background: omit(edits.background), clothing: omit(edits.clothing),
    };
  }
  const color = {
    ...edits.color,
    exposure: 0, contrast: 0, highlights: 0, shadows: 0, blacks: 0, whites: 0,
    saturation: 0, vibrance: 0, hsl: {},
    temperature: 0, tint: 0, black_point: 0, white_point: 1, gamma: 1,
    curve: IDENTITY_CURVE, curve_red: IDENTITY_CURVE, curve_green: IDENTITY_CURVE, curve_blue: IDENTITY_CURVE,
  };
  return { ...edits, color };
}

type ColorSource = "rendered" | "original" | "masked" | "difference";

// The original is safe to replay only when every other stage is neutral.
// Cache just the neutral fields, never a reference to the user's recipe.
let neutralColorBase: {
  preset: string;
  strengths: WorkbenchRecipe["strength_overrides"];
  edits: EditSettings;
} | undefined;

const ALIGNED_SKIN_FIELDS = new Set([
  "blemish_removal", "freckle_reduction", "mole_removal", "under_eye_cleanup", "dodge_burn", "skin_tone_unify", "shine_removal",
  "eye_bag_removal", "nasolabial_fold", "fine_wrinkle_removal", "smile_line_sculpt",
]);

function hasSpotRepair(edits: { freckle_reduction?: number; mole_removal?: number }): boolean {
  return (edits.freckle_reduction ?? 0) > FLOAT_EPS || (edits.mole_removal ?? 0) > FLOAT_EPS;
}

function selectColorSource(
  current: WorkbenchRecipe,
  rendered: WorkbenchRecipe,
  global: ScopeGpuParams,
  masked: boolean,
): ColorSource {
  if (rendered.color_match || current.color_match) return "rendered";
  if (!sameEditValue(current.face_edits, rendered.face_edits)) return "rendered";
  // Only unchanged skin edits can use a colour difference on the
  // retouched frame. Geometry, make-up and unknown fields stay baked.
  for (const face of rendered.face_edits) {
    if (!face.overrides || Object.keys(face.overrides).some((key) =>
      !Object.hasOwn(rendered.strength_overrides, key) ||
      (!ALIGNED_SKIN_FIELDS.has(key) && !isGpuLiveRetouchKey(key)))) return "rendered";
  }
  if (!masked && !isNonNeutralColorAdjustments(rendered.adjustments.color)) return "rendered";
  if (!neutralColorBase) {
    const neutral = createNeutralRecipe(rendered);
    neutralColorBase = {
      preset: neutral.preset,
      strengths: neutral.strength_overrides,
      edits: neutral.adjustments,
    };
  }
  const base = neutralColorBase;
  if (rendered.preset !== base.preset) return "rendered";

  // resolveRetouchGpuDelta has already excluded simultaneous changes.
  // Be conservative about any new or missing strength field.
  const strengths = rendered.strength_overrides;
  const keys = Object.keys(strengths) as (keyof typeof strengths)[];
  if (keys.length !== Object.keys(base.strengths).length) return "rendered";
  let retouched = rendered.face_edits.length > 0;
  for (const field of keys) {
    if (!Object.hasOwn(base.strengths, field)) return "rendered";
    if (strengths[field] === base.strengths[field]) continue;
    if (!isGpuLiveRetouchKey(field) && !ALIGNED_SKIN_FIELDS.has(field)) return "rendered";
    retouched = true;
  }

  let expected = base.edits;
  const flyaway = rendered.adjustments.facial_details.flyaway_removal;
  if (!sameEditValue(flyaway, base.edits.facial_details.flyaway_removal)) {
    expected = {
      ...base.edits,
      facial_details: { ...base.edits.facial_details, flyaway_removal: flyaway },
    };
    retouched = true;
  }

  // A channel curve alone is already composed on the edited pixels, even
  // when reversed. A mixed HSL change also needs the *prior* hue.
  if (retouched && (masked || (global.hasChannelCurveDelta && !global.hasHslDelta))) return "rendered";
  if (!sameEditValue(otherEdits(rendered.adjustments, masked), expected) ||
      !sameEditValue(otherEdits(current.adjustments, masked), expected)) return "rendered";
  if (retouched) return "difference";
  return masked ? "masked" : "original";
}

function replayDistance(
  scope: ScopeGpuParams,
  lut: Float32Array,
  bands: DarkroomGpuDelta["replayHsl"],
): number {
  let distance = Math.max(
    Math.abs(scope.dTemp) * 0.2,
    Math.abs(scope.dTint) * 0.1,
    Math.abs(scope.newSaturation - scope.oldSaturation),
    Math.abs(scope.newVibrance - scope.oldVibrance) * 0.7,
  );
  if (scope.hasHslDelta) {
    const band = scope.hslDeltaVec4;
    for (let i = 0; i < band.length; i += 4) {
      distance = Math.max(
        distance, Math.abs(band[i]) / 60,
        0.65 * Math.abs(band[i + 1]), 0.32 * Math.abs(band[i + 2]),
      );
    }
  }
  for (let i = 0; i < 4 * LUT_SIZE; i += 1) {
    distance = Math.max(distance, Math.abs(lut[i + 4 * LUT_SIZE] - lut[i]));
  }
  if (bands && scope.requiresBandReplay) {
    for (let i = 3; i < bands.old.length; i += 4) {
      distance = Math.max(distance, Math.abs(bands.old[i] - bands.next[i]));
    }
  }
  return distance;
}

function residualWeight(
  scope: ScopeGpuParams,
  color: ColorAdjustments,
  motion: number,
): number {
  // An isolated HSL edit should leave the JPEG outside its bands alone.
  const onlyBands = scope.hasHslDelta && !scope.hasToneDelta && !scope.hasChannelCurveDelta &&
    !scope.hasWbDelta && !scope.hasSatDelta;
  let bandWeight = 0;
  if (onlyBands) {
    if (isNonNeutralColorAdjustments({ ...color, hsl: {} })) return 1;
    // Cross-fade to the unedited source as the last active band reaches zero.
    for (const hue of HUE_ORDER) {
      const band = color.hsl?.[hue];
      if (!band) continue;
      bandWeight = Math.max(
        bandWeight, Math.abs(band.hue) / 60, 0.65 * Math.abs(band.saturation), 0.32 * Math.abs(band.lightness),
      );
    }
  }

  return Math.max(smoothstep(bandWeight, 0.004, 0.052), 1 - motion);
}

function hasBakedGeometricWarp(recipe: WorkbenchRecipe): boolean {
  if ((recipe.adjustments.liquify_strokes?.length ?? 0) > 0) {
    return true;
  }
  const s = recipe.strength_overrides as unknown as Record<string, unknown>;
  const faceEnabled = Boolean(s.allow_face_reshape || s.allow_liquify);
  if (faceEnabled) {
    for (const field of FACE_GEOMETRY_FIELDS) {
      const val = s[field];
      if (typeof val === "number" && Math.abs(val) > FLOAT_EPS) return true;
    }
    for (const edit of recipe.face_edits ?? []) {
      const ov = (edit.overrides ?? {}) as unknown as Record<string, unknown>;
      for (const field of FACE_GEOMETRY_FIELDS) {
        const val = ov[field];
        if (typeof val === "number" && Math.abs(val) > FLOAT_EPS) return true;
      }
    }
  }
  const bodyEnabled = Boolean(s.allow_body_reshape || s.allow_liquify);
  if (bodyEnabled) {
    for (const field of BODY_GEOMETRY_FIELDS) {
      const val = s[field];
      if (typeof val === "number" && Math.abs(val) > FLOAT_EPS) return true;
    }
  }
  return false;
}

/**
 * Compute GPU shader delta between the live `current` recipe and the recipe baked into
 * the most recently returned backend preview frame (`rendered`).
 * Supports Global tone/curves/WB/Sat/8-HSL, 3-way Color Grading, Vignette,
 * semantic-masked Subject / Background / Clothing grading, and
 * scale-normalized local texture/tone delta preview.
 */
export function computeDarkroomGpuDelta(
  current: WorkbenchRecipe,
  rendered: WorkbenchRecipe | null | undefined,
  options?: {
    disabled?: boolean;
    hasSemanticMask?: boolean;
    hasLocalMask?: boolean;
    hasBeforeImage?: boolean;
    faceDiagnostics?: FaceDiagnostic[];
    localMaskLayerId?: string | null;
    hasCreativeLut3D?: boolean;
    creativeLutAssetId?: string | null;
    hasColorMatchLut3D?: boolean;
    hasColorMatchMask?: boolean;
    colorMatchKey?: string | null;
  },
): DarkroomGpuDelta | null {
  if (!rendered || options?.disabled) return null;
  if (!nonGpuFieldsMatch(current, rendered)) return null;

  const ca = current.adjustments;
  const ra = rendered.adjustments;

  // 1) Creative 3D LUT (`sampler3D`) strength delta check
  let creativeLutStrengths: [number, number] | null = null;
  if (JSON.stringify(ca.lut ?? null) !== JSON.stringify(ra.lut ?? null)) {
    const curAsset = ca.lut?.asset_id ?? null;
    const oldAsset = ra.lut?.asset_id ?? null;
    const activeAsset = curAsset ?? oldAsset;
    const sameOrToggle = curAsset === oldAsset || curAsset === null || oldAsset === null;
    if (
      !sameOrToggle ||
      !activeAsset ||
      !options?.hasCreativeLut3D ||
      options.creativeLutAssetId !== activeAsset
    ) {
      return null;
    }
    creativeLutStrengths = [ra.lut?.strength ?? 0, ca.lut?.strength ?? 0];
  }

  // 2) AI Color Match (`neural_lut` / `lut_3d` / `reinhard`) `sampler3D` strength delta check
  let colorMatchLutParams: [number, number, number] | null = null;
  if (JSON.stringify(current.color_match ?? null) !== JSON.stringify(rendered.color_match ?? null)) {
    const curKey = buildColorMatchGpuKey(current.color_match);
    const oldKey = buildColorMatchGpuKey(rendered.color_match);
    if (
      !curKey ||
      curKey !== oldKey ||
      !options?.hasColorMatchLut3D ||
      options.colorMatchKey !== curKey
    ) {
      return null;
    }
    colorMatchLutParams = [
      rendered.color_match?.strength ?? 0,
      current.color_match?.strength ?? 0,
      current.color_match?.protect_skin ? 1 : 0,
    ];
  }

  // 3) Camera Calibration delta
  const curCal = ca.camera_calibration;
  const oldCal = ra.camera_calibration;
  const dShadowTint = ((curCal?.shadow_tint ?? 0) - (oldCal?.shadow_tint ?? 0)) / 100;
  let calibMatrix3x3 = buildCameraCalibrationColMajor(null);
  let hasCalibrationDelta = Math.abs(dShadowTint) > FLOAT_EPS;
  if (JSON.stringify(curCal ?? null) !== JSON.stringify(oldCal ?? null)) {
    const mOld = buildCameraCalibrationColMajor(oldCal);
    const mNew = buildCameraCalibrationColMajor(curCal);
    const invOld = invertColMajor3x3(mOld);
    if (!invOld) return null;
    calibMatrix3x3 = multiplyColMajor3x3(mNew, invOld);
    for (let i = 0; i < 9; i += 1) {
      if (Math.abs(calibMatrix3x3[i] - IDENTITY_MAT3[i]) > FLOAT_EPS) {
        hasCalibrationDelta = true;
      }
    }
  }

  // 4) Optical Defringe delta
  const curDef: Partial<DefringeSettings> = ca.defringe ?? {};
  const oldDef: Partial<DefringeSettings> = ra.defringe ?? {};
  const dPurple = ((curDef.purple_amount ?? 0) - (oldDef.purple_amount ?? 0)) / 100;
  const dGreen = ((curDef.green_amount ?? 0) - (oldDef.green_amount ?? 0)) / 100;
  const hueRangeChanged =
    Math.abs((curDef.purple_hue_low ?? 265) - (oldDef.purple_hue_low ?? 265)) > 0.5 ||
    Math.abs((curDef.purple_hue_high ?? 330) - (oldDef.purple_hue_high ?? 330)) > 0.5 ||
    Math.abs((curDef.green_hue_low ?? 85) - (oldDef.green_hue_low ?? 85)) > 0.5 ||
    Math.abs((curDef.green_hue_high ?? 155) - (oldDef.green_hue_high ?? 155)) > 0.5;
  if (hueRangeChanged && ((oldDef.purple_amount ?? 0) > 0.5 || (oldDef.green_amount ?? 0) > 0.5)) {
    return null;
  }
  const hasDefringeDelta = Math.abs(dPurple) > FLOAT_EPS || Math.abs(dGreen) > FLOAT_EPS;
  const defringeAmounts: [number, number] = [dPurple, dGreen];
  const defringeHueBounds: [number, number, number, number] = [
    curDef.purple_hue_low ?? 265,
    curDef.purple_hue_high ?? 330,
    curDef.green_hue_low ?? 85,
    curDef.green_hue_high ?? 155,
  ];

  // 5) Global Dehaze, Detail & Background Blur deltas
  // Disallow u_beforeTex blending whenever cleanup_id or geometric face/body/liquify warps
  // make raw framed_before spatially mismatched with the baked preview frame.
  const effectiveHasBeforeImage =
    Boolean(options?.hasBeforeImage) &&
    !rendered.adjustments.cleanup_id &&
    !hasBakedGeometricWarp(rendered);

  const dGlobalDehaze = ((ca.dehaze ?? 0) - (ra.dehaze ?? 0)) / 100;
  const dClarity = (ca.detail?.clarity ?? 0) - (ra.detail?.clarity ?? 0);
  const dSharpening = (ca.detail?.sharpening ?? 0) - (ra.detail?.sharpening ?? 0);
  const dNoiseReduction = (ca.detail?.noise_reduction ?? 0) - (ra.detail?.noise_reduction ?? 0);
  const dGrain = (ca.detail?.grain ?? 0) - (ra.detail?.grain ?? 0);
  const dBackgroundBlur = (ca.background_blur ?? 0) - (ra.background_blur ?? 0);
  if (Math.abs(dBackgroundBlur) > FLOAT_EPS && !options?.hasSemanticMask) {
    return null;
  }
  if (
    dBackgroundBlur < -FLOAT_EPS &&
    (!effectiveHasBeforeImage || hasNonNeutralBakedBackgroundColor(rendered))
  ) {
    return null;
  }
  const hasGlobalSpatialDelta =
    Math.abs(dGlobalDehaze) > FLOAT_EPS ||
    Math.abs(dClarity) > FLOAT_EPS ||
    Math.abs(dSharpening) > FLOAT_EPS ||
    Math.abs(dNoiseReduction) > FLOAT_EPS ||
    Math.abs(dGrain) > FLOAT_EPS ||
    Math.abs(dBackgroundBlur) > FLOAT_EPS;

  const retouchCheck = resolveRetouchGpuDelta(
    current,
    rendered,
    {
      faceDiagnostics: options?.faceDiagnostics,
      hasBeforeImage: effectiveHasBeforeImage,
      hasSemanticMask: options?.hasSemanticMask,
    },
  );
  if (!retouchCheck.ok) return null;
  const retouchDelta = retouchCheck.delta;
  const needsBeforeImage = retouchCheck.needsBeforeImage || dBackgroundBlur < -FLOAT_EPS;

  const localCheck = resolveSingleLocalLayerGpuDelta(
    current.adjustments.local_adjustments,
    rendered.adjustments.local_adjustments,
    options?.localMaskLayerId,
  );
  if (!localCheck.ok) return null;
  const localDelta = localCheck.delta;
  // Both single-layer masks use full-frame UVs and can share texture unit 3.
  // A combined undo that changes both layers needs the server render.
  const usesColorMatchMask = Boolean(colorMatchLutParams?.[2] && options?.hasColorMatchMask);
  if (localDelta && (usesColorMatchMask || !options?.hasLocalMask)) return null;
  const needsLocalMask = localDelta !== null || usesColorMatchMask;

  const globalScope = computeScopeParams(ca.color, ra.color);
  const subjectScope = computeScopeParams(ca.subject, ra.subject);
  const backgroundScope = computeScopeParams(ca.background, ra.background);
  const clothingScope = computeScopeParams(ca.clothing, ra.clothing);

  if (
    subjectScope.requiresBandReplay ||
    backgroundScope.requiresBandReplay ||
    clothingScope.requiresBandReplay
  ) {
    return null;
  }

  const hasSubjectDelta = scopeHasAnyDelta(subjectScope);
  const hasBackgroundDelta = scopeHasAnyDelta(backgroundScope);
  const hasClothingDelta = scopeHasAnyDelta(clothingScope);
  const needsSemanticMask =
    hasSubjectDelta ||
    hasBackgroundDelta ||
    hasClothingDelta ||
    Boolean(retouchDelta?.useSemanticMask) ||
    Math.abs(dBackgroundBlur) > FLOAT_EPS;

  if (needsSemanticMask && !options?.hasSemanticMask) {
    return null;
  }

  const hasColorGradingDelta = !colorGradingEqual(
    current.adjustments.color_grading,
    rendered.adjustments.color_grading,
  );

  const curVigAmt = current.adjustments.vignette_amount ?? 0;
  const oldVigAmt = rendered.adjustments.vignette_amount ?? 0;
  const curVigMid = current.adjustments.vignette_midpoint ?? 50;
  const oldVigMid = rendered.adjustments.vignette_midpoint ?? 50;
  const curVigFea = current.adjustments.vignette_feather ?? 50;
  const oldVigFea = rendered.adjustments.vignette_feather ?? 50;
  const hasVignetteDelta =
    Math.abs(curVigAmt - oldVigAmt) > VIGNETTE_EPS ||
    (Math.abs(curVigAmt) > VIGNETTE_EPS && (
      Math.abs(curVigMid - oldVigMid) > VIGNETTE_EPS ||
      Math.abs(curVigFea - oldVigFea) > VIGNETTE_EPS
    ));

  const hasAnyGlobal = scopeHasAnyDelta(globalScope);
  if (
    Math.abs(dBackgroundBlur) > FLOAT_EPS &&
    (hasAnyGlobal ||
      hasBackgroundDelta ||
      hasColorGradingDelta ||
      hasCalibrationDelta ||
      hasDefringeDelta ||
      needsLocalMask ||
      Boolean(creativeLutStrengths) ||
      Boolean(colorMatchLutParams) ||
      Boolean(retouchDelta))
  ) {
    return null;
  }
  if (
    !hasAnyGlobal &&
    !hasColorGradingDelta &&
    !hasVignetteDelta &&
    !needsSemanticMask &&
    !needsLocalMask &&
    !retouchDelta &&
    !hasCalibrationDelta &&
    !hasDefringeDelta &&
    !hasGlobalSpatialDelta &&
    !creativeLutStrengths &&
    !colorMatchLutParams
  ) {
    return null;
  }

  const lutRgba256x4 = new Uint8Array(LUT_SIZE * LUT_ROWS * 4);
  // Keep the fractional part of L* until the final sRGB quantization.
  const rows = [globalScope, subjectScope, backgroundScope, clothingScope];
  const maskedSaturation = !hasAnyGlobal &&
    rows.some((s) => s.hasSatDelta && (s.oldSaturation !== 0 || s.oldVibrance !== 0));
  const source = effectiveHasBeforeImage && !retouchDelta && (hasAnyGlobal || maskedSaturation)
    ? selectColorSource(current, rendered, globalScope, maskedSaturation)
    : "rendered";
  const useOriginalForColor = source === "original";
  const useOriginalForMask = source === "masked";
  const useColorDifference = source === "difference";
  const replay = useOriginalForColor || useColorDifference;
  // The previous saturation limit was applied to the hue before
  // grading. A limit change can only be evaluated on the same source.
  if (globalScope.requiresBandReplay && !replay) return null;
  const displayLut = replay || rows.some((s) => s.toneLut)
    ? new Float32Array(lutRgba256x4.length)
    : null;
  rows.forEach((s, i) => writeLutRow(lutRgba256x4, i, s, replay ? null : displayLut));
  let originalResidual = 0;
  let replayMotion = 0;
  let replayHsl: DarkroomGpuDelta["replayHsl"] = null;
  if (displayLut && replay) {
    // The subject row is unused in this mode. Keep the old and new full
    // transforms side-by-side to recover clipped areas without an inverse.
    writeAbsoluteRow(displayLut, 0, ra.color, globalScope.oldTone);
    writeAbsoluteRow(displayLut, 1, ca.color, globalScope.newTone);
    if (Object.keys(ra.color.hsl ?? {}).length || Object.keys(ca.color.hsl ?? {}).length) {
      replayHsl = { old: absoluteHsl(ra.color), next: absoluteHsl(ca.color) };
    }
    // A strong band can amplify tiny hue errors from the input JPEG.
    // Fade its residual over a longer part of the drag to avoid flicker.
    const distance = replayDistance(globalScope, displayLut, replayHsl);
    replayMotion = replayHsl ? smoothstep(distance, 0.008, 0.24) : smoothstep(distance, 0.004, 0.052);
    originalResidual = useColorDifference ? 1 : residualWeight(globalScope, ca.color, replayMotion);
  }

  const activeScopeHslCount =
    Number(subjectScope.hasHslDelta) +
    Number(backgroundScope.hasHslDelta) +
    Number(clothingScope.hasHslDelta);
  if (activeScopeHslCount > 1) {
    return null;
  }

  let scopeHslChannel = 0;
  let scopeHslDelta: Float32Array = new Float32Array(HUE_ORDER.length * 4);
  if (subjectScope.hasHslDelta) {
    scopeHslChannel = 1;
    scopeHslDelta = subjectScope.hslDeltaVec4;
  } else if (backgroundScope.hasHslDelta) {
    scopeHslChannel = 2;
    scopeHslDelta = backgroundScope.hslDeltaVec4;
  } else if (clothingScope.hasHslDelta) {
    scopeHslChannel = 3;
    scopeHslDelta = clothingScope.hslDeltaVec4;
  }

  return {
    lutRgba256: lutRgba256x4.subarray(0, LUT_SIZE * 4),
    lutRgba256x4,
    displayLut,
    highlightRolloff: [highlightRolloff(ca.color), highlightRolloff(ca.subject), highlightRolloff(ca.background), highlightRolloff(ca.clothing)],
    oldRolloff: [highlightRolloff(ra.color), highlightRolloff(ra.subject), highlightRolloff(ra.background), highlightRolloff(ra.clothing)],
    priorBalance: new Float32Array([
      ra.color.temperature, ra.color.tint,
      ra.subject.temperature, ra.subject.tint,
      ra.background.temperature, ra.background.tint,
      ra.clothing.temperature, ra.clothing.tint,
    ]),
    dExposure: current.adjustments.color.exposure - rendered.adjustments.color.exposure,
    dTemp: globalScope.dTemp,
    dTint: globalScope.dTint,
    oldVibrance: globalScope.oldVibrance,
    oldSaturation: globalScope.oldSaturation,
    newVibrance: globalScope.newVibrance,
    newSaturation: globalScope.newSaturation,
    oldVignette: [
      Math.max(-1, Math.min(1, oldVigAmt / 100)),
      clamp01(oldVigMid / 100),
      clamp01(oldVigFea / 100),
    ],
    newVignette: [
      Math.max(-1, Math.min(1, curVigAmt / 100)),
      clamp01(curVigMid / 100),
      clamp01(curVigFea / 100),
    ],
    globalHslDelta: globalScope.hslDeltaVec4,
    replayHsl,
    scopeHslChannel,
    scopeHslDelta,
    oldGrading: packColorGrading(rendered.adjustments.color_grading),
    newGrading: packColorGrading(current.adjustments.color_grading),
    subjectParams: {
      dTemp: subjectScope.dTemp,
      dTint: subjectScope.dTint,
      sat: [
        subjectScope.oldVibrance,
        subjectScope.oldSaturation,
        subjectScope.newVibrance,
        subjectScope.newSaturation,
      ],
      flags: [
        subjectScope.hasToneDelta ? 1 : 0,
        subjectScope.hasWbDelta ? 1 : 0,
        subjectScope.hasSatDelta ? 1 : 0,
        subjectScope.hasChannelCurveDelta ? 1 : 0,
      ],
    },
    backgroundParams: {
      dTemp: backgroundScope.dTemp,
      dTint: backgroundScope.dTint,
      sat: [
        backgroundScope.oldVibrance,
        backgroundScope.oldSaturation,
        backgroundScope.newVibrance,
        backgroundScope.newSaturation,
      ],
      flags: [
        backgroundScope.hasToneDelta ? 1 : 0,
        backgroundScope.hasWbDelta ? 1 : 0,
        backgroundScope.hasSatDelta ? 1 : 0,
        backgroundScope.hasChannelCurveDelta ? 1 : 0,
      ],
    },
    clothingParams: {
      dTemp: clothingScope.dTemp,
      dTint: clothingScope.dTint,
      sat: [
        clothingScope.oldVibrance,
        clothingScope.oldSaturation,
        clothingScope.newVibrance,
        clothingScope.newSaturation,
      ],
      flags: [
        clothingScope.hasToneDelta ? 1 : 0,
        clothingScope.hasWbDelta ? 1 : 0,
        clothingScope.hasSatDelta ? 1 : 0,
        clothingScope.hasChannelCurveDelta ? 1 : 0,
      ],
    },
    hasToneDelta: globalScope.hasToneDelta,
    hasChannelCurveDelta: globalScope.hasChannelCurveDelta,
    hasWbDelta: globalScope.hasWbDelta,
    hasSatDelta: globalScope.hasSatDelta,
    hasVignetteDelta,
    hasGlobalHslDelta: globalScope.hasHslDelta,
    hasHslDelta: globalScope.hasHslDelta || scopeHslChannel > 0,
    hasColorGradingDelta,
    hasSubjectDelta,
    hasBackgroundDelta,
    hasClothingDelta,
    needsSemanticMask,
    localDelta,
    needsLocalMask,
    usesColorMatchMask,
    retouchDelta,
    needsBeforeImage: source !== "rendered" || needsBeforeImage,
    useColorDifference,
    preserveSpotRepairs: useColorDifference && (
      hasSpotRepair(rendered.strength_overrides) ||
      rendered.face_edits.some((face) => hasSpotRepair(face.overrides))
    ),
    useOriginalForColor,
    useOriginalForMask,
    originalResidual,
    replayMotion,
    hasCalibrationDelta,
    calibMatrix3x3,
    dShadowTint,
    hasDefringeDelta,
    defringeAmounts,
    defringeHueBounds,
    dGlobalDehaze,
    globalDetailDelta: [dClarity, dSharpening, dNoiseReduction, dGrain],
    hasGlobalSpatialDelta,
    dBackgroundBlur,
    creativeLutStrengths,
    colorMatchLutParams,
  };
}

const VERTEX_SHADER_SRC = `#version 300 es
in vec2 a_pos;
out vec2 v_uv;
void main() {
  v_uv = vec2(a_pos.x * 0.5 + 0.5, 0.5 - a_pos.y * 0.5);
  gl_Position = vec4(a_pos, 0.0, 1.0);
}
`;

const FRAGMENT_SHADER_SRC = `#version 300 es
precision highp float;

uniform sampler2D u_baseTex;
uniform highp sampler2D u_lutTex;
uniform sampler2D u_maskTex;
uniform sampler2D u_localMaskTex;
uniform bool u_localMaskInRoi;
uniform sampler2D u_beforeTex;
uniform float u_originalResidual;
uniform float u_replayMotion;
uniform bool u_keepRetouch;
uniform bool u_preserveSpots;
uniform bool u_inputsReady;
uniform bool u_useOriginalForMask;
uniform highp sampler2D u_grayTex;
uniform highp sampler3D u_creativeLut3dTex;
uniform highp sampler3D u_cmLut3dTex;
uniform vec4 u_uvRect;
uniform vec2 u_refSize;
uniform mat3 u_calibMat;
uniform vec3 u_calibDefringe;     // x=dShadowTint, y=hasCalib, z=hasDefringe
uniform vec2 u_defringeAmts;      // x=dPurple, y=dGreen
uniform vec4 u_defringeHues;      // x=pLow, y=pHigh, z=gLow, w=gHigh
uniform vec4 u_globalDetail;      // x=dClarity, y=dSharpness, z=dNoiseRed, w=dGrain
uniform vec3 u_globalSpatial;     // x=dDehaze, y=dBgBlur, z=hasBeforeForBg
uniform vec2 u_creativeLutParams; // x=oldStrength, y=newStrength
uniform vec4 u_cmLutParams;       // x=oldStrength, y=newStrength, z=use frame mask, w=activeFlag
uniform vec4 u_retouchParams;      // x=blendFactor, y=smoothLift, z=whitenLift, w=activeFlag
uniform vec4 u_retouchToneParams;  // x=warmthLift, y=shadowLift, z=highlightRec, w=flags (bit0=hasBefore, bit1=hasSem)
uniform vec3 u_retouchBakedTone;
uniform int u_faceCount;
uniform vec4 u_faceBounds[${MAX_PREVIEW_FACES}];
uniform vec4 u_faceOffsets[${MAX_PREVIEW_FACES}]; // RGB offset and unification strength
uniform vec4 u_faceParams[${MAX_PREVIEW_FACES}]; // smoothing, neutral gray, median L*, vivid
uniform vec3 u_localSigmas;       // x=claritySigma, y=sharpnessSigma, z=dehazeSigma (ref px)
uniform vec4 u_localTexParams;    // x=dClarity, y=dSharpness, z=dDehaze, w=dHueShift
uniform vec4 u_localToneParams;   // x=dExposure, y=dContrast, z=dTemp, w=dTint
uniform vec2 u_localSatOpacity;   // x=dSat, y=localActiveFlag
uniform vec4 u_wbDelta;
uniform vec4 u_highlightRolloff;
uniform vec4 u_oldRolloff;
uniform vec4 u_satParams;
uniform vec3 u_oldVig;
uniform vec3 u_newVig;
uniform vec4 u_flags;    // x=globalTone, y=globalWb, z=globalSat, w=vignette
uniform vec4 u_flags2;   // x=globalHsl, y=colorGrading, z=subjBgActive, w=clothingActive
uniform vec4 u_globalHsl[8];
uniform float u_scopeHslChannel;
uniform vec4 u_scopeHsl[8];
uniform vec3 u_cgOldS;
uniform vec3 u_cgOldM;
uniform vec3 u_cgOldH;
uniform vec2 u_cgOldBB;
uniform vec3 u_cgNewS;
uniform vec3 u_cgNewM;
uniform vec3 u_cgNewH;
uniform vec2 u_cgNewBB;
uniform vec4 u_subjWb;
uniform vec4 u_subjSat;
uniform vec4 u_subjFlags;
uniform vec4 u_bgWb;
uniform vec4 u_bgSat;
uniform vec4 u_bgFlags;
uniform vec4 u_clothWb;
uniform vec4 u_clothSat;
uniform vec4 u_clothFlags;

in vec2 v_uv;
out vec4 fragColor;

const float HUE_CENTERS[8] = float[8](0.0, 30.0, 59.0, 120.0, 180.0, 226.0, 276.0, 323.0);
const float HUE_WIDTHS[8]  = float[8](31.0, 31.0, 35.0, 55.0, 39.0, 42.0, 37.0, 39.0);
const float G5_OFFSETS[5] = float[5](
  ${GAUSS5_BILINEAR_OFFSETS.map((o) => o.toFixed(7)).join(", ")}
);
const float G5_WEIGHTS[5] = float[5](
  ${GAUSS5_BILINEAR_WEIGHTS.map((w) => w.toFixed(7)).join(", ")}
);

float srgbToLinearChannel(float c) {
  return (c <= 0.04045) ? (c / 12.92) : pow((c + 0.055) / 1.055, 2.4);
}

float linearToSrgbChannel(float c) {
  float v = clamp(c, 0.0, 1.0);
  return (v <= 0.0031308) ? (v * 12.92) : (1.055 * pow(v, 1.0 / 2.4) - 0.055);
}

// Estimate the old shoulder in linear light. Its peak lost the entire
// compression and its luminance half the relative amount. Regularise the
// inverse by three sRGB codes near white so JPEG noise cannot blow up.
vec3 undoRolloff(vec3 linear, float strength) {
  float peak = max(max(linear.r, linear.g), linear.b);
  float y = dot(linear, vec3(0.2126729, 0.7151522, 0.0721750));
  float span = clamp((1.0 - y) * 0.65, 0.0, 0.18);
  float excess = peak - 1.0 + span;
  if (excess <= 0.0) return linear;
  float t = excess / (span + 0.027);
  float loss = strength * excess * (inversesqrt(1.0 - strength * t * t) - 1.0);
  float p = peak + loss;
  float light = 2.0 * p * y / (p + peak);
  return vec3(light) + (linear - y) * ((p - light) / max(peak - y, 1e-6));
}

vec3 srgbToLab(vec3 rgb, float oldRolloff) {
  vec3 lin = vec3(
    srgbToLinearChannel(rgb.r),
    srgbToLinearChannel(rgb.g),
    srgbToLinearChannel(rgb.b)
  );
  if (oldRolloff > 0.0) lin = undoRolloff(lin, oldRolloff);
  float x = (0.4124564 * lin.r + 0.3575761 * lin.g + 0.1804375 * lin.b) / 0.95047;
  float y = (0.2126729 * lin.r + 0.7151522 * lin.g + 0.0721750 * lin.b);
  float z = (0.0193339 * lin.r + 0.1191920 * lin.g + 0.9503041 * lin.b) / 1.08883;

  float fx = (x > 0.008856) ? pow(x, 1.0 / 3.0) : (7.787 * x + 16.0 / 116.0);
  float fy = (y > 0.008856) ? pow(y, 1.0 / 3.0) : (7.787 * y + 16.0 / 116.0);
  float fz = (z > 0.008856) ? pow(z, 1.0 / 3.0) : (7.787 * z + 16.0 / 116.0);

  return vec3(116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz));
}

vec3 srgbToLab(vec3 rgb) {
  return srgbToLab(rgb, 0.0);
}

vec3 labToDisplay(vec3 lab, float rolloff) {
  float fy = (lab.x + 16.0) / 116.0;
  float fx = lab.y / 500.0 + fy;
  float fz = fy - lab.z / 200.0;

  float x3 = fx * fx * fx;
  float y3 = fy * fy * fy;
  float z3 = fz * fz * fz;

  float x = ((x3 > 0.008856) ? x3 : ((fx - 16.0 / 116.0) / 7.787)) * 0.95047;
  float y = (y3 > 0.008856) ? y3 : ((fy - 16.0 / 116.0) / 7.787);
  float z = ((z3 > 0.008856) ? z3 : ((fz - 16.0 / 116.0) / 7.787)) * 1.08883;

  float r = 3.2404542 * x - 1.5371385 * y - 0.4985314 * z;
  float g = -0.9692660 * x + 1.8760108 * y + 0.0415560 * z;
  float b = 0.0556434 * x - 0.2040259 * y + 1.0572252 * z;

  vec3 linear = vec3(r, g, b);
  if (rolloff > 0.0) {
    // Same linear-light compression as tonal_math._compress_highlights.
    float peak = max(max(r, g), b);
    float span = clamp((1.0 - y) * 0.65, 0.0, 0.18);
    float excess = max(peak - (1.0 - span), 0.0);
    float compressed = excess * span * inversesqrt(span * span + excess * excess + 1e-12);
    float loss = (excess - compressed) * rolloff;
    float white = 0.5 * loss / max(peak - y, 1e-6);
    float scale = 1.0 - white - 0.5 * loss / max(peak, 1e-6);
    linear = linear * scale + vec3(white * y);
  }
  return vec3(
    linearToSrgbChannel(linear.r),
    linearToSrgbChannel(linear.g),
    linearToSrgbChannel(linear.b)
  );
}

vec3 labToSrgb(vec3 lab) {
  return labToDisplay(lab, 0.0);
}

// Account for the white balance already baked into a rendered midtone.
// With changing exposure the same temperature slider has a different weight.
float balanceWeight(float l) {
  return smoothstep(2.0, 22.0, l) * (1.0 - 0.50 * smoothstep(90.0, 100.0, l));
}

void balanceLab(inout vec3 lab, float sourceLight, vec4 wb) {
  float weight = balanceWeight(lab.x);
  vec2 change = weight * wb.xy + (weight - balanceWeight(sourceLight)) * wb.zw;
  vec2 shift = vec2(10.0 * change.y + 2.5 * change.x, 20.0 * change.x);
  float strength = dot(shift, shift);
  if (sourceLight > 91.0 && strength > 1e-10) {
    float guard = smoothstep(91.0, 99.5, sourceLight) * (1.0 - smoothstep(4.0, 81.0, dot(lab.yz, lab.yz)));
    float neutral = clamp(-dot(shift, lab.yz) / strength, 0.0, 1.0);
    shift *= mix(1.0, neutral, guard);
  }
  lab.yz += shift;
}

vec3 updateTone(vec3 rgb, vec3 graded, vec3 prior, vec2 rolloff) {
  vec3 target = labToDisplay(graded, rolloff.y);
  if (rolloff.x > 0.0) {
    // Apply only the change in the shoulder. Another complete pass would
    // fade a bright accent even for a one-step slider movement.
    target += rgb - labToDisplay(prior, rolloff.x);
  }
  return clamp(target, 0.0, 1.0);
}

vec3 rgbToHls(vec3 rgb) {
  float cmax = max(rgb.r, max(rgb.g, rgb.b));
  float cmin = min(rgb.r, min(rgb.g, rgb.b));
  float delta = cmax - cmin;
  float l = 0.5 * (cmax + cmin);
  float s = 0.0;
  float h = 0.0;
  if (delta > 1e-5) {
    s = delta / max(1e-5, 1.0 - abs(2.0 * l - 1.0));
    if (cmax == rgb.r) {
      h = mod((rgb.g - rgb.b) / delta, 6.0);
    } else if (cmax == rgb.g) {
      h = (rgb.b - rgb.r) / delta + 2.0;
    } else {
      h = (rgb.r - rgb.g) / delta + 4.0;
    }
    h /= 6.0;
    if (h < 0.0) h += 1.0;
  }
  return vec3(h, l, clamp(s, 0.0, 1.0));
}

vec3 hlsToRgb(vec3 hls) {
  float h = hls.x;
  float l = hls.y;
  float s = hls.z;
  float c = (1.0 - abs(2.0 * l - 1.0)) * s;
  float hp = mod(h * 6.0, 6.0);
  float x = c * (1.0 - abs(mod(hp, 2.0) - 1.0));
  vec3 rgb1 = vec3(0.0);
  if (hp < 1.0) rgb1 = vec3(c, x, 0.0);
  else if (hp < 2.0) rgb1 = vec3(x, c, 0.0);
  else if (hp < 3.0) rgb1 = vec3(0.0, c, x);
  else if (hp < 4.0) rgb1 = vec3(0.0, x, c);
  else if (hp < 5.0) rgb1 = vec3(x, 0.0, c);
  else rgb1 = vec3(c, 0.0, x);
  float m = l - 0.5 * c;
  return clamp(rgb1 + m, 0.0, 1.0);
}

float lutCoord(float v) {
  return (clamp(v, 0.0, 1.0) * 255.0 + 0.5) / 256.0;
}

vec3 evalColorGradingDelta(float lNorm, vec3 ws, vec3 wm, vec3 wh, vec2 bb) {
  float blendN = clamp(bb.x / 100.0, 0.0, 1.0);
  float balN = clamp(bb.y / 100.0, -1.0, 1.0);
  float pivot = 0.50 - 0.24 * balN;
  float halfWidth = 0.16 + 0.34 * blendN;

  float shadowRaw = 1.0 - smoothstep(max(0.0, pivot - halfWidth), min(1.0, pivot + 0.25 * halfWidth), lNorm);
  float highRaw = smoothstep(max(0.0, pivot - 0.25 * halfWidth), min(1.0, pivot + halfWidth), lNorm);
  float sigmaMid = 0.16 + 0.22 * blendN;
  float diffMid = (lNorm - pivot) / sigmaMid;
  float midBell = exp(-0.5 * diffMid * diffMid);
  float midRaw = clamp(1.0 - shadowRaw - highRaw, 0.0, 1.0) + (0.35 + 0.55 * blendN) * midBell;
  float total = max(shadowRaw + midRaw + highRaw, 1e-6);

  float wS = shadowRaw / total;
  float wM = midRaw / total;
  float wH = highRaw / total;

  float chromaEnv = smoothstep(0.0, 0.06, lNorm) * (1.0 - 0.88 * smoothstep(0.93, 1.0, lNorm));
  float lumaEnv = smoothstep(0.0, 0.07, lNorm) * (1.0 - smoothstep(0.92, 1.0, lNorm));

  float dL = (wS * ws.x + wM * wm.x + wH * wh.x) * lumaEnv;
  float dA = (wS * ws.y + wM * wm.y + wH * wh.y) * chromaEnv;
  float dB = (wS * ws.z + wM * wm.z + wH * wh.z) * chromaEnv;
  return vec3(dL, dA, dB);
}

vec3 shiftBands(vec3 hls, vec4 bands[8]) {
  float origHueDeg = hls.x * 360.0;
  float origSat = hls.z;
  float chroma = smoothstep(0.025, 0.18, origSat);
  if (chroma <= 1e-5) return hls;

  float hueDeg = origHueDeg;
  float l = hls.y;
  float s = origSat;
  for (int i = 0; i < 8; i++) {
    vec4 band = bands[i];
    if (abs(band.x) + abs(band.y) + abs(band.z) < 1e-4) continue;
    float dist = abs(mod(origHueDeg - HUE_CENTERS[i] + 180.0, 360.0) - 180.0);
    float inf = (1.0 - smoothstep(0.0, HUE_WIDTHS[i], dist)) * chroma;
    if (band.w < 1.0) {
      inf *= 1.0 - smoothstep(band.w - 0.15, band.w, origSat);
    }
    hueDeg += inf * band.x;
    s += 0.65 * band.y * inf;
    l += 0.32 * band.z * inf;
  }
  hls.x = mod(hueDeg, 360.0) / 360.0;
  if (hls.x < 0.0) hls.x += 1.0;
  hls.y = clamp(l, 0.0, 1.0);
  hls.z = s;
  return hls;
}

float saturationValue(float s, vec2 params) {
  return s * (1.0 + params.y + 0.7 * params.x * (1.0 - s));
}

float priorSaturation(float s, vec2 params) {
  // Invert s * (a - b*s) on the continuous branch. Bound the inverse
  // gain so that a nearly grey JPEG cannot amplify quantization noise.
  float b = 0.7 * params.x;
  float a = 1.0 + params.y + b;
  float root = sqrt(max(0.0, a * a - 4.0 * b * s));
  return clamp(2.0 * s / max(0.30, a + root), 0.0, 1.0);
}

float saturationChange(float prior, vec4 sat) {
  return clamp(saturationValue(prior, sat.zw), 0.0, 1.0)
       - clamp(saturationValue(prior, sat.xy), 0.0, 1.0);
}

float adjustSaturation(float s, vec4 sat) {
  if (sat.x == 0.0 && sat.y == 0.0) return saturationValue(s, sat.zw);
  return s + saturationChange(priorSaturation(s, sat.xy), sat);
}

// At soft edges, the rendered pixel already contains a mixture. For a
// saturation-only edit H and L are fixed, so the mask weights also blend S.
vec3 adjustMaskedSaturation(vec3 rgb, vec4 background, vec4 foreground, float alpha) {
  vec3 hls = rgbToHls(rgb);
  float prior = priorSaturation(hls.z, mix(background.xy, foreground.xy, alpha));
  float change = mix(saturationChange(prior, background), saturationChange(prior, foreground), alpha);
  hls.z = clamp(hls.z + change, 0.0, 1.0);
  return hlsToRgb(hls);
}

bool saturationOnly(vec4 flags) {
  return flags.x + flags.y + flags.w < 0.5;
}

vec3 applyColorBands(vec3 rgb, vec4 bands[8], bool activeBands, vec4 sat) {
  vec3 hls = rgbToHls(rgb);
  if (activeBands) hls = shiftBands(hls, bands);
  // As in _adjust_hsl, vibrance sees the band adjustment before clipping.
  if (any(notEqual(sat.xy, sat.zw))) hls.z = adjustSaturation(hls.z, sat);
  hls.z = clamp(hls.z, 0.0, 1.0);
  return hlsToRgb(hls);
}

vec3 applyScopeTransform(
  vec3 rgb,
  float lutRowV,
  vec2 rolloff,
  vec4 wbDelta,
  vec4 satParams,
  vec4 scopeFlags, // tone, wb, sat, chCurve
  bool useScopeHsl
) {
  if (scopeFlags.x > 0.5 || scopeFlags.y > 0.5) {
    vec3 lab = srgbToLab(rgb);
    vec3 prior = lab;
    if (scopeFlags.x > 0.5) {
      float mappedL = texture(u_lutTex, vec2(lutCoord(lab.x / 100.0), lutRowV)).r;
      lab.x = mappedL * 100.0;
    }
    balanceLab(lab, prior.x, wbDelta);
    rgb = updateTone(rgb, lab, prior, rolloff);
  }
  if (useScopeHsl || scopeFlags.z > 0.5) {
    rgb = applyColorBands(rgb, u_scopeHsl, useScopeHsl, satParams);
  }
  if (scopeFlags.w > 0.5) {
    rgb = vec3(
      texture(u_lutTex, vec2(lutCoord(rgb.r), lutRowV)).g,
      texture(u_lutTex, vec2(lutCoord(rgb.g), lutRowV)).b,
      texture(u_lutTex, vec2(lutCoord(rgb.b), lutRowV)).a
    );
  }
  return rgb;
}

float vignetteWeight(vec2 fullUv, float midpoint, float feather) {
  vec2 centered = (fullUv - 0.5) * 2.0;
  float dist = length(centered) / 1.41421356;
  float rMid = 0.18 + 0.72 * midpoint;
  float soft = 0.10 + 0.70 * feather;
  return smoothstep(rMid - soft * 0.5, rMid + soft * 0.5, dist);
}

float safePow(float x, float e) {
  return (x <= 0.0) ? 0.0 : pow(x, e);
}

vec3 safePow3(vec3 v, float e) {
  return vec3(safePow(v.r, e), safePow(v.g, e), safePow(v.b, e));
}

vec3 invertVignette(vec3 rgb, vec2 fullUv, vec3 vig) {
  if (abs(vig.x) < 1e-4) return rgb;
  float w = vignetteWeight(fullUv, vig.y, vig.z);
  if (vig.x < 0.0) {
    float gain = max(0.05, pow(2.0, vig.x * 2.4 * w));
    vec3 lin = safePow3(clamp(rgb, 0.0, 1.0), 2.2) / gain;
    return safePow3(clamp(lin, 0.0, 1.0), 1.0 / 2.2);
  }
  float lift = min(0.92, vig.x * 0.65 * w);
  return clamp((rgb - lift) / max(0.08, 1.0 - lift), 0.0, 1.0);
}

vec3 applyVignette(vec3 rgb, vec2 fullUv, vec3 vig) {
  if (abs(vig.x) < 1e-4) return rgb;
  float w = vignetteWeight(fullUv, vig.y, vig.z);
  if (vig.x < 0.0) {
    float gain = pow(2.0, vig.x * 2.4 * w);
    vec3 lin = safePow3(clamp(rgb, 0.0, 1.0), 2.2) * gain;
    return safePow3(clamp(lin, 0.0, 1.0), 1.0 / 2.2);
  }
  float lift = vig.x * 0.65 * w;
  return clamp(rgb + (1.0 - rgb) * lift, 0.0, 1.0);
}

vec2 stepUvForSigma(float sigmaRefPx) {
  vec2 fullStepUv = vec2(sigmaRefPx * 0.5) / max(vec2(1.0), u_refSize);
  return fullStepUv / max(vec2(1e-4), u_uvRect.zw);
}

float sampleBlurLuma9(vec2 uv, float sigmaRefPx) {
  vec2 stepUv = stepUvForSigma(sigmaRefPx);
  float acc = 0.0;
  for (int j = 0; j < 5; j++) {
    float wy = G5_WEIGHTS[j];
    float oy = G5_OFFSETS[j] * stepUv.y;
    for (int i = 0; i < 5; i++) {
      float ox = G5_OFFSETS[i] * stepUv.x;
      vec3 s = texture(u_baseTex, clamp(uv + vec2(ox, oy), 0.0, 1.0)).rgb;
      acc += srgbToLab(s).x * (G5_WEIGHTS[i] * wy);
    }
  }
  return acc;
}

float sampleBlurDark9(vec2 uv, float sigmaRefPx, vec3 air) {
  vec2 stepUv = stepUvForSigma(sigmaRefPx);
  vec3 invAir = 1.0 / max(air, vec3(0.15));
  float acc = 0.0;
  for (int j = 0; j < 5; j++) {
    float wy = G5_WEIGHTS[j];
    float oy = G5_OFFSETS[j] * stepUv.y;
    for (int i = 0; i < 5; i++) {
      float ox = G5_OFFSETS[i] * stepUv.x;
      vec3 s = texture(u_baseTex, clamp(uv + vec2(ox, oy), 0.0, 1.0)).rgb * invAir;
      acc += min(s.r, min(s.g, s.b)) * (G5_WEIGHTS[i] * wy);
    }
  }
  return acc;
}

vec3 applyLocalLayerDelta(vec3 rgb, vec2 uv, vec2 fullUv) {
  // Backend _local_preview_mask encodes alpha = mask * 0.56
  float m = clamp(texture(u_localMaskTex, u_localMaskInRoi ? uv : fullUv).a / 0.56, 0.0, 1.0);
  if (m <= 1e-4) return rgb;
  vec3 adj = rgb;
  // 1) Local tone & WB
  if (abs(u_localToneParams.x) > 1e-4 || abs(u_localToneParams.y) > 1e-4 ||
      abs(u_localToneParams.z) > 1e-4 || abs(u_localToneParams.w) > 1e-4) {
    vec3 lab = srgbToLab(adj);
    float level = lab.x / 100.0;
    float lin = (level > 0.08) ? pow((level + 0.16) / 1.16, 3.0) : (lab.x / 903.3);
    float exposed = clamp(lin * pow(2.0, u_localToneParams.x), 0.0, 1.0);
    level = (exposed > 0.008856) ? (1.16 * pow(exposed, 1.0 / 3.0) - 0.16) : (exposed * 9.033);
    level = clamp((level - 0.5) * pow(2.0, u_localToneParams.y) + 0.5, 0.0, 1.0);
    lab.x = level * 100.0;
    float w = smoothstep(2.0, 22.0, lab.x) * (1.0 - 0.50 * smoothstep(90.0, 100.0, lab.x));
    lab.y += (10.0 * u_localToneParams.w + 2.5 * u_localToneParams.z) * w;
    lab.z += 20.0 * u_localToneParams.z * w;
    adj = labToSrgb(lab);
  }
  // 2) Local saturation & hue_shift (multiplicative scale matching backend HLS s * (1 + sat))
  if (abs(u_localSatOpacity.x - 1.0) > 1e-4 || abs(u_localTexParams.w) > 1e-4) {
    vec3 hls = rgbToHls(adj);
    float chroma = smoothstep(0.025, 0.14, hls.z);
    hls.x = mod(hls.x * 360.0 + u_localTexParams.w * chroma, 360.0) / 360.0;
    if (hls.x < 0.0) hls.x += 1.0;
    hls.z = clamp(hls.z * max(0.0, u_localSatOpacity.x), 0.0, 1.0);
    adj = hlsToRgb(hls);
  }
  // 3) Scale-normalized local dehaze
  if (abs(u_localTexParams.z) > 1e-4) {
    float amt = clamp(u_localTexParams.z, -1.0, 1.0);
    vec3 air = vec3(0.90, 0.90, 0.90);
    if (amt > 0.0) {
      vec3 norm = adj / air;
      float dCur = min(norm.r, min(norm.g, norm.b));
      float dSmooth = sampleBlurDark9(uv, u_localSigmas.z, air);
      float dMix = 0.55 * dSmooth + 0.45 * dCur;
      float tSafe = max(0.30, 1.0 - 0.65 * amt * dMix);
      vec3 rec = clamp((adj - air) / tSafe + air, 0.0, 1.0);
      float srcC = max(adj.r, max(adj.g, adj.b)) - min(adj.r, min(adj.g, adj.b));
      float recC = max(rec.r, max(rec.g, rec.b)) - min(rec.r, min(rec.g, rec.b));
      float recL = dot(rec, vec3(0.2126, 0.7152, 0.0722));
      float cScale = min(1.0, (srcC * 1.38 + 0.04) / max(recC, 1e-4));
      rec = vec3(recL) + (rec - vec3(recL)) * cScale;
      adj = mix(adj, rec, 0.82 * amt);
    } else {
      float blend = (-amt) * 0.52 * 0.65;
      adj = mix(adj, vec3(0.90), blend);
    }
  }
  // 4) Scale-normalized local clarity & edge-gated sharpening in CIE Lab L*
  if (abs(u_localTexParams.x) > 1e-4 || abs(u_localTexParams.y) > 1e-4) {
    vec3 lab = srgbToLab(adj);
    float light = lab.x;
    float baseL = srgbToLab(texture(u_baseTex, uv).rgb).x;
    if (abs(u_localTexParams.x) > 1e-4) {
      float localL = sampleBlurLuma9(uv, u_localSigmas.x);
      float guard = smoothstep(3.0, 14.0, light) * (1.0 - 0.35 * smoothstep(86.0, 99.0, light));
      light = clamp(light + u_localTexParams.x * 0.55 * clamp(baseL - localL, -15.0, 15.0) * guard, 0.0, 100.0);
    }
    if (abs(u_localTexParams.y) > 1e-4) {
      float softL = sampleBlurLuma9(uv, u_localSigmas.y);
      float fine = clamp(baseL - softL, -7.0, 7.0);
      float gate = smoothstep(0.35, 2.0, abs(fine));
      light = clamp(light + u_localTexParams.y * fine * gate, 0.0, 100.0);
    }
    lab.x = light;
    adj = labToSrgb(lab);
  }
  return mix(rgb, adj, m);
}

float estimateSkinProbability(vec3 rgb, vec3 lab, vec2 fullUv, bool useSem) {
  // Soft YCbCr + CIE Lab skin-tone gate covering light, medium, and deep complexions
  // while excluding green foliage, blue skies, neutral grays, and pure black/white garments.
  float cb = -0.168736 * rgb.r - 0.331264 * rgb.g + 0.500000 * rgb.b + 0.5;
  float cr =  0.500000 * rgb.r - 0.418688 * rgb.g - 0.081312 * rgb.b + 0.5;
  float cbMask = smoothstep(0.27, 0.34, cb) * (1.0 - smoothstep(0.49, 0.55, cb));
  float crMask = smoothstep(0.51, 0.56, cr) * (1.0 - smoothstep(0.70, 0.77, cr));
  float lMask = smoothstep(14.0, 26.0, lab.x) * (1.0 - smoothstep(92.0, 99.0, lab.x));
  float abWarm = smoothstep(-2.0, 5.0, lab.y) * smoothstep(0.0, 7.0, lab.z);
  float skin = cbMask * crMask * lMask * abWarm;
  if (useSem) {
    float subj = texture(u_maskTex, fullUv).r;
    skin *= smoothstep(0.08, 0.45, subj);
  }
  return clamp(skin, 0.0, 1.0);
}

// Match the RGB transfer functions in LocalComputeProvider.color_grade_precision.
// Invert only the baked portrait grade. Return a difference, so pixels unaffected
// by the slider do not drift from the displayed JPEG.
const vec3 WARM_RGB = vec3(0.06, 0.015, -0.05);

vec3 recoverHighlights(vec3 p) {
  return max(p - 0.68, vec3(0.0)) * smoothstep(vec3(0.68), vec3(0.96), p) * 0.38;
}

float liftShadows(float y) {
  return smoothstep(0.025, 0.16, y) * (1.0 - smoothstep(0.34, 0.70, y)) * 0.14;
}

vec3 applyPortraitTone(vec3 painted, vec3 offset, float skin, float subject) {
  vec3 diff = u_retouchToneParams.xyz;
  vec3 baked = u_retouchBakedTone;
  vec3 next = baked + diff;
  vec3 warmDelta = WARM_RGB * diff.x * skin;
  if (abs(diff.y) + abs(diff.z) + dot(abs(offset), vec3(1.0)) < 1e-6) {
    return painted + warmDelta;
  }
  vec3 unheated = painted - WARM_RGB * baked.x * skin;
  vec3 mid = unheated;
  if (baked.z * skin > 1e-4) {
    for (int i = 0; i < 5; i++) mid = unheated + recoverHighlights(mid) * baked.z * skin;
  }
  vec3 adjusted = mid + offset;
  if (abs(diff.y) > 1e-4 || baked.y > 1e-4) {
    const vec3 luma = vec3(0.2126, 0.7152, 0.0722);
    float y = dot(mid, luma);
    float low = y - baked.y * subject * 0.14;
    float high = y;
    for (int i = 0; i < 8; i++) {
      float t = (low + high) * 0.5;
      if (t + liftShadows(t) * baked.y * subject < y) low = t;
      else high = t;
    }
    float x = (low + high) * 0.5;
    adjusted += (liftShadows(x + dot(offset, luma)) * next.y - liftShadows(x) * baked.y) * subject;
  }
  vec3 roll = (recoverHighlights(adjusted) * next.z - recoverHighlights(mid) * baked.z) * skin;
  return painted + (adjusted - mid) - roll + warmDelta;
}

// Restore only missing fine detail, never the before frame's color or lighting.
vec3 textureResidual(sampler2D frame, vec2 uv) {
  vec2 stepUv = 1.5 / vec2(textureSize(frame, 0));
  vec2 dx = vec2(stepUv.x, 0.0);
  vec2 dy = vec2(0.0, stepUv.y);
  return texture(frame, uv).rgb - 0.25 * (
    texture(frame, uv + dx).rgb + texture(frame, uv - dx).rgb +
    texture(frame, uv + dy).rgb + texture(frame, uv - dy).rgb);
}

// A sparse skin-weighted reference for the same local yellow, red and
// luminance gates as the reflectance pass. Avoid sampling outside the ROI.
vec3 unifySkin(vec3 lab, vec2 uv, float width, float amount) {
  vec3 sum = vec3(0.0);
  float total = 0.0;
  vec2 stride = stepUvForSigma(max(4.0, width * 0.068));
  for (int j = 0; j < 5; j++) {
    for (int i = 0; i < 5; i++) {
      vec2 pos = uv + vec2(G5_OFFSETS[i], G5_OFFSETS[j]) * stride;
      if (any(lessThan(pos, vec2(0.0))) || any(greaterThan(pos, vec2(1.0)))) continue;
      float w = texture(u_maskTex, u_uvRect.xy + pos * u_uvRect.zw).b * G5_WEIGHTS[i] * G5_WEIGHTS[j];
      sum += srgbToLab(texture(u_baseTex, pos).rgb) * w;
      total += w;
    }
  }
  if (total < 1e-4) return lab;
  vec3 gap = sum / total - lab;
  float blotch = max(smoothstep(0.9, 3.8, -gap.z), smoothstep(1.8, 5.2, -gap.y));
  float dark = smoothstep(1.0, 4.8, gap.x) * (1.0 - smoothstep(9.0, 17.0, gap.x));
  float dull = smoothstep(0.5, 2.6, gap.y) * (0.35 + 0.65 * dark);
  return lab + amount * vec3(
    clamp(gap.x, 0.0, 9.0) * 0.32 * dark,
    clamp(gap.y, -5.5, 4.0) * 0.56 * blotch + clamp(gap.y, 0.0, 3.6) * 0.48 * dull,
    clamp(gap.z, -8.5, 5.5) * 0.66 * blotch
  );
}

vec3 applyLiveRetouchDelta(vec3 rgb, vec2 uv, vec2 fullUv) {
  float flagBits = u_retouchToneParams.w;
  bool hasBefore = mod(flagBits, 2.0) > 0.5;
  bool useSem = flagBits >= 1.5;
  vec3 sem = useSem ? texture(u_maskTex, fullUv).rgb : vec3(1.0);
  float skinW = useSem ? sem.b : estimateSkinProbability(rgb, srgbToLab(rgb), fullUv, false);
  float subjW = sem.r;
  float gradeW = u_faceCount < 0 ? subjW : skinW;
  vec3 original = rgb;
  vec4 tone = vec4(vec3(8.0, 7.0, 9.0) * u_retouchParams.z / 255.0, 0.0);
  float smoothLift = u_retouchParams.y;
  float restore = max(0.0, 1.0 - u_retouchParams.x);
  float width = 0.0;
  float grayOffset = 0.0;
  bool vivid = u_faceCount > 0 && u_faceParams[0].w > 0.5;
  float medianL = 64.0;
  if (skinW > 1e-3 && u_faceCount > 0) {
    int face = 0;
    vec2 tileUv = vec2(0.0);
    // The packed skin texture restricts coverage. Boxes only assign skin
    // pixels to people, in full-frame coordinates even in a zoomed ROI.
    float distance2 = 1e10;
    for (int i = 0; i < ${MAX_PREVIEW_FACES}; i++) {
      if (i >= u_faceCount) break;
      vec4 rect = u_faceBounds[i];
      vec2 rel = (fullUv - rect.xy) * rect.zw;
      float d = dot(rel, rel);
      if (d < distance2) {
        distance2 = d;
        face = i;
        tileUv = rel + 0.5;
        tone = u_faceOffsets[i];
        width = u_refSize.x / rect.z;
        float s = clamp(u_faceParams[i].x, -1.0, 1.0);
        medianL = u_faceParams[i].z;
        smoothLift = max(0.0, s) * 0.72;
        restore = max(0.0, -s) * 0.95;
      }
    }
    float gray = u_faceParams[face].y;
    if (abs(gray) > 1e-4 && all(greaterThanEqual(tileUv, vec2(0.0))) && all(lessThanEqual(tileUv, vec2(1.0)))) {
      // Keep bilinear interpolation within this person's 64x64 tile.
      float inset = 0.5 / float(${GRAY_TILE_EDGE});
      tileUv = clamp(tileUv, vec2(inset), vec2(1.0 - inset));
      tileUv.y = (tileUv.y + float(face)) / float(u_faceCount);
      grayOffset = (texture(u_grayTex, tileUv).r * 255.0 - 128.0) * gray / 1536.0;
    }
  }
  if (hasBefore && restore > 1e-4 && skinW > 1e-3) {
    vec3 residual = textureResidual(u_beforeTex, uv) - textureResidual(u_baseTex, uv);
    rgb += clamp(residual, vec3(-0.05), vec3(0.05)) * restore * skinW * 0.55;
  }

  vec3 curLab = srgbToLab(rgb);
  // 2) Real-time 5x5 edge-preserving Lab bilateral skin smoothing (protects lashes/lips/glasses)
  if (smoothLift > 1e-4 && skinW > 1e-3) {
    float minDim = min(u_refSize.x, u_refSize.y);
    float sigmaRef = clamp(minDim * 0.0042, 2.0, 8.0);
    vec2 stepUv = stepUvForSigma(sigmaRef);
    vec3 accLab = vec3(0.0);
    float accW = 0.0;
    for (int j = 0; j < 5; j++) {
      float wy = G5_WEIGHTS[j];
      float oy = G5_OFFSETS[j] * stepUv.y;
      for (int i = 0; i < 5; i++) {
        float ox = G5_OFFSETS[i] * stepUv.x;
        vec3 sampleRgb = texture(u_baseTex, clamp(uv + vec2(ox, oy), 0.0, 1.0)).rgb;
        vec3 sLab = srgbToLab(sampleRgb);
        float dL = (sLab.x - curLab.x) / 7.2;
        float dA = (sLab.y - curLab.y) / 9.0;
        float dB = (sLab.z - curLab.z) / 9.0;
        float rangeW = exp(-0.5 * (dL * dL + dA * dA + dB * dB));
        float w = (G5_WEIGHTS[i] * wy) * rangeW;
        accLab += sLab * w;
        accW += w;
      }
    }
    if (accW > 1e-5) {
      vec3 smoothLab = accLab / accW;
      // Preserve ~28% micro-pore high-frequency luminance detail so skin stays natural, not waxy
      float detailL = clamp(curLab.x - smoothLab.x, -4.5, 4.5);
      vec3 targetLab = vec3(
        smoothLab.x + detailL * 0.28,
        mix(curLab.y, smoothLab.y, 0.72),
        mix(curLab.z, smoothLab.z, 0.72)
      );
      float k = clamp(smoothLift * skinW, 0.0, 0.80);
      curLab = mix(curLab, targetLab, k);
    }
    rgb = labToSrgb(curLab);
  }
  if (skinW > 1e-3 && abs(tone.w) > 1e-4) {
    rgb = labToSrgb(unifySkin(curLab, uv, width, tone.w * skinW));
  }
  // The measured response includes midtone protection. Only gate extreme pixels again.
  float headroom = smoothstep(9.0, 18.0, curLab.x) * (1.0 - smoothstep(90.0, 100.0, curLab.x));
  vec3 offset = (rgb - original) + skinW * headroom * tone.rgb + grayOffset;
  if (vivid) {
    // Vivid applies warmth and shadows to the face in Lab before its fixed grade.
    if (skinW < 1e-3) return original;
    vec3 lab = srgbToLab(clamp(original + offset, 0.0, 1.0));
    float gap = clamp((76.0 - medianL) / 33.0, 0.0, 0.75);
    float shade = 1.0 - smoothstep(45.0, 80.0, lab.x);
    lab.x += shade * (6.0 + 15.0 * gap) * skinW * u_retouchToneParams.y;
    lab.yz += vec2(14.0, 20.0) * u_retouchToneParams.x * skinW;
    return labToSrgb(lab);
  }
  return clamp(applyPortraitTone(original, offset, gradeW, subjW), 0.0, 1.0);
}

vec3 applyCameraCalibrationGpu(vec3 rgb) {
  vec3 lin = vec3(
    srgbToLinearChannel(rgb.r),
    srgbToLinearChannel(rgb.g),
    srgbToLinearChannel(rgb.b)
  );
  if (abs(u_calibDefringe.x) > 1e-4) {
    float luma = dot(lin, vec3(0.2126, 0.7152, 0.0722));
    float wShadow = safePow(1.0 - smoothstep(0.0, 0.42, luma), 1.5) * smoothstep(0.0, 0.025, luma);
    float shift = u_calibDefringe.x * 0.065 * wShadow;
    lin = clamp(lin + vec3(shift * 0.55, -shift * 0.85, shift * 0.55), 0.0, 1.0);
  }
  lin = clamp(u_calibMat * lin, 0.0, 1.0);
  return vec3(
    linearToSrgbChannel(lin.r),
    linearToSrgbChannel(lin.g),
    linearToSrgbChannel(lin.b)
  );
}

float hueBandMembership(float hueDeg, float lowDeg, float highDeg) {
  float center = 0.5 * (lowDeg + highDeg);
  float halfSpan = max(1.0, 0.5 * (highDeg - lowDeg));
  float dist = abs(mod(hueDeg - center + 180.0, 360.0) - 180.0);
  return 1.0 - smoothstep(halfSpan, halfSpan + 14.0, dist);
}

vec3 applyDefringeGpu(vec3 rgb, vec2 uv) {
  float minDim = min(u_refSize.x, u_refSize.y);
  vec2 pxUv = stepUvForSigma(clamp(minDim * 0.0022, 1.4, 5.5));
  float cLuma = dot(rgb, vec3(0.2126, 0.7152, 0.0722));
  float lMin = cLuma;
  float lMax = cLuma;
  for (int j = -1; j <= 1; j++) {
    for (int i = -1; i <= 1; i++) {
      if (i == 0 && j == 0) continue;
      vec3 s = texture(u_baseTex, clamp(uv + vec2(float(i), float(j)) * pxUv, 0.0, 1.0)).rgb;
      float sl = dot(s, vec3(0.2126, 0.7152, 0.0722));
      lMin = min(lMin, sl);
      lMax = max(lMax, sl);
    }
  }
  float lContrast = lMax - lMin;
  float edgeGate = smoothstep(0.16, 0.44, lContrast) * smoothstep(0.40, 0.76, lMax);
  if (edgeGate <= 1e-4) return rgb;

  float cmax = max(rgb.r, max(rgb.g, rgb.b));
  float cmin = min(rgb.r, min(rgb.g, rgb.b));
  float delta = cmax - cmin;
  float sat = (cmax > 1e-5) ? (delta / cmax) : 0.0;
  float satGate = smoothstep(0.08, 0.26, sat);
  if (satGate <= 1e-4) return rgb;

  float hueDeg = 0.0;
  if (delta > 1e-5) {
    if (cmax == rgb.r) hueDeg = 60.0 * mod((rgb.g - rgb.b) / delta, 6.0);
    else if (cmax == rgb.g) hueDeg = 60.0 * (((rgb.b - rgb.r) / delta) + 2.0);
    else hueDeg = 60.0 * (((rgb.r - rgb.g) / delta) + 4.0);
    if (hueDeg < 0.0) hueDeg += 360.0;
  }
  float pW = hueBandMembership(hueDeg, u_defringeHues.x, u_defringeHues.y) * u_defringeAmts.x;
  float gW = hueBandMembership(hueDeg, u_defringeHues.z, u_defringeHues.w) * u_defringeAmts.y;
  float fAmt = clamp(pW + gW, -0.95, 0.95) * edgeGate * satGate;
  if (abs(fAmt) <= 1e-4) return rgb;

  vec3 lab = srgbToLab(rgb);
  lab.yz *= clamp(1.0 - fAmt * 0.92, 0.0, 1.85);
  return labToSrgb(lab);
}

vec3 sampleLut17(highp sampler3D tex3d, vec3 c) {
  vec3 uvw = clamp(c, 0.0, 1.0) * (16.0 / 17.0) + (0.5 / 17.0);
  return texture(tex3d, uvw).rgb;
}

vec3 apply3dLutStrengthDelta(vec3 y, highp sampler3D tex3d, float oldS, float newS, float weight) {
  float s0 = clamp(oldS * weight, 0.0, 1.0);
  float s1 = clamp(newS * weight, 0.0, 1.0);
  if (abs(s1 - s0) <= 1e-4) return y;
  vec3 x = y;
  if (s0 > 1e-4) {
    x = clamp(y - s0 * (sampleLut17(tex3d, x) - x), 0.0, 1.0);
    x = clamp(y - s0 * (sampleLut17(tex3d, x) - x), 0.0, 1.0);
  }
  return clamp(mix(x, sampleLut17(tex3d, x), s1), 0.0, 1.0);
}

vec3 applyGlobalDehazeGpu(vec3 rgb, vec2 uv, float amt) {
  vec3 air = vec3(0.90);
  if (amt > 0.0) {
    vec3 norm = rgb / air;
    float dCur = min(norm.r, min(norm.g, norm.b));
    float dSmooth = sampleBlurDark9(uv, u_localSigmas.z, air);
    float dMix = 0.55 * dSmooth + 0.45 * dCur;
    float tSafe = max(0.28, 1.0 - 0.68 * amt * dMix);
    vec3 rec = clamp((rgb - air) / tSafe + air, 0.0, 1.0);
    float srcC = max(rgb.r, max(rgb.g, rgb.b)) - min(rgb.r, min(rgb.g, rgb.b));
    float recC = max(rec.r, max(rec.g, rec.b)) - min(rec.r, min(rec.g, rec.b));
    float recL = dot(rec, vec3(0.2126, 0.7152, 0.0722));
    float cScale = min(1.0, (srcC * 1.38 + 0.04) / max(recC, 1e-4));
    rec = vec3(recL) + (rec - vec3(recL)) * cScale;
    return mix(rgb, rec, 0.85 * amt);
  }
  float haze = (-amt) * 0.52 * 0.65;
  return mix(rgb, vec3(0.88), haze);
}

vec3 applyGlobalDetailGpu(vec3 rgb, vec2 uv, vec2 fullUv, bool hasSem) {
  vec3 lab = srgbToLab(rgb);
  float light = lab.x;
  float baseL = srgbToLab(texture(u_baseTex, uv).rgb).x;
  float skinW = estimateSkinProbability(rgb, lab, fullUv, hasSem);

  // 1) Bilateral luminance noise reduction delta
  if (abs(u_globalDetail.z) > 1e-4) {
    float minDim = min(u_refSize.x, u_refSize.y);
    vec2 stepNr = stepUvForSigma(clamp(minDim * 0.0022, 1.2, 4.5));
    float accL = 0.0;
    float accW = 0.0;
    for (int j = 0; j < 5; j++) {
      float wy = G5_WEIGHTS[j];
      float oy = G5_OFFSETS[j] * stepNr.y;
      for (int i = 0; i < 5; i++) {
        float ox = G5_OFFSETS[i] * stepNr.x;
        float sL = srgbToLab(texture(u_baseTex, clamp(uv + vec2(ox, oy), 0.0, 1.0)).rgb).x;
        float dL = (sL - baseL) / 6.0;
        float w = (G5_WEIGHTS[i] * wy) * exp(-0.5 * dL * dL);
        accL += sL * w;
        accW += w;
      }
    }
    if (accW > 1e-5) {
      light = clamp(light + u_globalDetail.z * ((accL / accW) - baseL), 0.0, 100.0);
    }
  }

  // 2) Global clarity delta (protects smooth portrait skin for positive clarity)
  if (abs(u_globalDetail.x) > 1e-4) {
    float localL = sampleBlurLuma9(uv, u_localSigmas.x);
    float skinDamp = (u_globalDetail.x > 0.0) ? (1.0 - 0.60 * skinW) : 1.0;
    light = clamp(light + u_globalDetail.x * 0.55 * clamp(baseL - localL, -15.0, 15.0) * skinDamp, 0.0, 100.0);
  }

  // 3) Global edge-gated sharpening delta
  if (abs(u_globalDetail.y) > 1e-4) {
    float softL = sampleBlurLuma9(uv, u_localSigmas.y);
    float fine = clamp(baseL - softL, -7.0, 7.0);
    float edgeGate = smoothstep(0.35, 2.0, abs(fine));
    float macroEdge = smoothstep(3.2, 6.2, abs(fine));
    edgeGate *= max(1.0 - 0.78 * skinW, macroEdge * 0.65);
    light = clamp(light + u_globalDetail.y * fine * edgeGate, 0.0, 100.0);
  }

  // 4) Canonical 1440px-grid film grain delta
  if (abs(u_globalDetail.w) > 1e-4) {
    float maxRef = max(u_refSize.x, u_refSize.y);
    float gScale = (maxRef > 1440.0) ? (1440.0 / maxRef) : 1.0;
    vec2 gCoord = floor(fullUv * u_refSize * gScale);
    float h1 = fract(sin(dot(gCoord, vec2(12.9898, 78.233))) * 43758.5453);
    float h2 = fract(sin(dot(gCoord + vec2(37.7, 17.3), vec2(39.346, 11.135))) * 24634.6345);
    float gaussApprox = (h1 + h2 - 1.0) * 1.45;
    light = clamp(light + gaussApprox * (u_globalDetail.w * 2.4), 0.0, 100.0);
  }

  lab.x = light;
  return labToSrgb(lab);
}

vec3 applyBackgroundBlurGpu(vec3 rgb, vec2 uv, vec2 fullUv, float dBlur) {
  float subjAlpha = clamp(texture(u_maskTex, fullUv).r, 0.0, 1.0);
  float bgW = 1.0 - subjAlpha;
  if (bgW <= 1e-3) return rgb;
  if (dBlur < 0.0) {
    if (u_globalSpatial.z > 0.5) {
      vec3 bef = texture(u_beforeTex, uv).rgb;
      return mix(rgb, bef, clamp(-dBlur, 0.0, 1.0) * bgW);
    }
    return rgb;
  }
  float minDim = min(u_refSize.x, u_refSize.y);
  float sig = clamp(minDim * 0.016 * dBlur, 1.0, 48.0);
  vec2 stepUv = stepUvForSigma(sig);
  vec3 accLin = vec3(0.0);
  float accW = 0.0;
  for (int j = 0; j < 5; j++) {
    float oy = G5_OFFSETS[j] * stepUv.y;
    for (int i = 0; i < 5; i++) {
      float ox = G5_OFFSETS[i] * stepUv.x;
      float r2 = (G5_OFFSETS[i] * G5_OFFSETS[i] + G5_OFFSETS[j] * G5_OFFSETS[j]) / 16.0;
      float discW = clamp(1.25 - sqrt(r2), 0.0, 1.0);
      if (discW <= 0.0) continue;
      vec2 sUv = clamp(uv + vec2(ox, oy), 0.0, 1.0);
      vec2 sFullUv = u_uvRect.xy + sUv * u_uvRect.zw;
      float sBg = clamp(1.0 - texture(u_maskTex, sFullUv).r, 0.03, 1.0);
      vec3 sRgb = texture(u_baseTex, sUv).rgb;
      vec3 sLin = safePow3(clamp(sRgb, 0.0, 1.0), 2.2);
      float spec = 1.0 + 0.28 * dBlur * smoothstep(0.62, 0.96, dot(sLin, vec3(0.2126, 0.7152, 0.0722)));
      float w = discW * sBg * spec;
      accLin += sLin * w;
      accW += w;
    }
  }
  if (accW <= 1e-5) return rgb;
  vec3 blurred = safePow3(clamp(accLin / accW, 0.0, 1.0), 1.0 / 2.2);
  return mix(rgb, blurred, bgW);
}

vec3 absoluteGrade(vec3 raw, float row, vec2 wb, float rolloff, vec4 bands[8], vec2 sat) {
  float l = texture(u_lutTex, vec2(lutCoord(raw.x / 100.0), row)).r;
  vec3 target = vec3(l * 100.0, raw.yz);
  balanceLab(target, raw.x, vec4(wb, 0.0, 0.0));
  vec3 rgb = labToDisplay(target, rolloff);
  if (u_flags2.x > 0.5 || any(notEqual(sat, vec2(0.0)))) {
    rgb = applyColorBands(rgb, bands, u_flags2.x > 0.5, vec4(0.0, 0.0, sat));
  }
  return vec3(
    texture(u_lutTex, vec2(lutCoord(rgb.r), row)).g,
    texture(u_lutTex, vec2(lutCoord(rgb.g), row)).b,
    texture(u_lutTex, vec2(lutCoord(rgb.b), row)).a
  );
}

// Estimate the colour change on the retouched portrait. For a visible
// discrepancy, check nearby edited pixels for a removed detail. Carry the
// remaining difference through unchanged to preserve local contrast.
vec3 portraitCorrection(vec3 delta, float noise) {
  float luma = dot(delta, vec3(0.2126, 0.7152, 0.0722));
  vec3 chroma = abs(delta - luma);
  float excess = smoothstep(0.017, 0.064, max(max(chroma.r, chroma.g), chroma.b));
  return mix(delta, vec3(luma * (1.0 - excess)), noise);
}

// At full size a healed spot may cover every immediate neighbour.
// Estimate its correction from a wider ring only if multiple pixels
// have matching edited colours and agree about the missing detail.
vec4 broadCorrection(vec3 source, vec3 rendered, vec2 size, float discrepancy) {
  if (!u_preserveSpots || discrepancy < 0.018) return vec4(0.0);
  vec2 extent = max(vec2(1.0), u_refSize * u_uvRect.zw);
  vec2 scale = clamp(20.0 * size / extent, 5.0, 20.0) / size;
  vec3 sum = vec3(0.0);
  float weight = 0.0;
  float energy = 0.0;
  const float c = 0.70710678118;
  const vec2 ring[8] = vec2[8](
    vec2(1, 0), vec2(c, c), vec2(0, 1), vec2(-c, c),
    vec2(-1, 0), vec2(-c, -c), vec2(0, -1), vec2(c, -c)
  );
  for (int i = 0; i < 8; i++) {
    vec2 uv = v_uv + scale * ring[i];
    vec3 nearby = texture(u_baseTex, uv).rgb - rendered;
    float w = 1.0 - smoothstep(0.003, 0.043, dot(nearby, nearby));
    vec3 correction = texture(u_beforeTex, uv).rgb - source - nearby;
    sum += w * correction;
    energy += w * dot(correction, correction);
    weight += w;
  }
  vec3 shift = sum / max(1.0, weight);
  float strength = dot(shift, shift);
  float variance = energy / max(1.0, weight) - strength;
  float agreement = smoothstep(1.65, 4.25, weight) *
    smoothstep(0.0012, 0.006, strength) * smoothstep(0.018, 0.065, discrepancy) *
    (1.0 - smoothstep(0.28, 1.35, variance / max(strength, 0.001)));
  return vec4(shift, agreement);
}

vec3 updatePortrait(vec3 source, vec3 rendered, vec3 next, vec3 old) {
  vec3 residual = rendered - old;
  float d = max(max(abs(residual.r), abs(residual.g)), abs(residual.b));
  float trust = smoothstep(0.018, 0.085, d);
  float denoise = 0.0;
  float travel = 0.0;
  float textureLevel = 0.0;
  if (u_flags2.x > 0.5 && u_replayMotion > 0.0) {
    vec3 left = textureOffset(u_baseTex, v_uv, ivec2(-1, 0)).rgb - rendered;
    vec3 right = textureOffset(u_baseTex, v_uv, ivec2(1, 0)).rgb - rendered;
    vec3 up = textureOffset(u_baseTex, v_uv, ivec2(0, -1)).rgb - rendered;
    vec3 down = textureOffset(u_baseTex, v_uv, ivec2(0, 1)).rgb - rendered;
    textureLevel = min(dot(left, left) + dot(right, right), dot(up, up) + dot(down, down));
    travel = u_replayMotion * smoothstep(0.00025, 0.005, dot(next - old, next - old));
    denoise = travel * smoothstep(0.00015, 0.003, textureLevel);
  }
  if (trust == 0.0 && (d < 0.003 || travel == 0.0)) return next + residual;
  float support = 0.0;
  vec3 localBase = vec3(0.0);
  vec3 localRaw = vec3(0.0);
  vec2 size = vec2(textureSize(u_baseTex, 0));
  // Use texel distances here. An identical patch may be displayed in
  // different-sized crops without changing its sampling density.
  vec2 stepUv = 2.5 / size;
  vec3 sum = vec3(0.0);
  float weight = 0.0;
  float energy = 0.0;
  for (int i = 0; i < 4; i++) {
    vec2 offset = vec2(i < 2 ? -1.0 : 1.0, (i & 1) == 0 ? -1.0 : 1.0);
    vec2 uv = v_uv + offset * stepUv;
    vec3 nearby = texture(u_baseTex, uv).rgb - rendered;
    vec3 rawStep = texture(u_beforeTex, uv).rgb - source;
    float w = 1.0 - smoothstep(0.0008, 0.014, dot(nearby, nearby));
    if (travel > 0.0) {
      float similar = 1.0 - smoothstep(.0012, .014, max(dot(nearby, nearby), dot(rawStep, rawStep)));
      localBase += similar * nearby;
      localRaw += similar * rawStep;
      support += similar;
    }
    vec3 correction = rawStep - nearby;
    sum += w * correction;
    energy += w * dot(correction, correction);
    weight += w;
  }
  vec3 shift = sum / max(1.0, weight);
  // A single agreeing neighbour on a sharp edge is not evidence of
  // a removed blemish. Require multiple similar colour differences.
  float strength = dot(shift, shift);
  float variance = energy / max(1.0, weight) - strength;
  float consensus = smoothstep(1.15, 2.8, weight) * (1.0 - smoothstep(0.0002, 0.003, variance));
  vec3 candidate = source + mix(clamp(residual, -0.16, 0.16), shift, consensus * smoothstep(0.0005, 0.006, strength));
  vec4 broad = broadCorrection(source, rendered, size, d);
  candidate = mix(candidate, source + broad.xyz, broad.w);
  vec3 estimate = srgbToLab(clamp(candidate, 0.0, 1.0));
  vec3 error = rendered - absoluteGrade(estimate, 0.125, u_wbDelta.zw, u_oldRolloff.x, u_scopeHsl, u_satParams.xy);
  vec3 refined = absoluteGrade(estimate, 0.375, u_wbDelta.xy + u_wbDelta.zw, u_highlightRolloff.x, u_globalHsl, u_satParams.zw);
  float gain = clamp(1.0 - dot(error, error) / max(1e-6, dot(residual, residual)), 0.0, 1.0);
  float recovered = broad.w * smoothstep(0.04, 0.55, gain);
  vec3 estimateDelta = mix(residual, refined + error - next, max(trust * gain, recovered));
  vec3 corrected = portraitCorrection(estimateDelta, denoise * (1.0 - recovered));
  float blend = travel * smoothstep(0.003, 0.016, d) * smoothstep(0.000002, 0.000075, textureLevel) * smoothstep(0.35, 1.9, support) * (1.0 - smoothstep(.075, .19, d));
  if (blend > 0.0) {
    float scale = 1.0 / (support + 0.9);
    vec3 mean = srgbToLab(source + localRaw * scale);
    vec3 expected = absoluteGrade(mean, 0.125, u_wbDelta.zw, u_oldRolloff.x, u_scopeHsl, u_satParams.xy);
    vec3 offset = rendered + localBase * scale - expected;
    float allowed = 1.0 - smoothstep(.055, .16, length(offset - estimateDelta));
    float lum = dot(offset, vec3(0.2126, 0.7152, 0.0722));
    float tint = 0.75 * (1.0 - smoothstep(0.06, 0.16, length(offset - lum)));
    corrected = mix(corrected, mix(offset, vec3(lum), tint), blend * allowed * (1.0 - recovered));
  }
  return next + corrected;
}

// For a pure global grade the original still has information that may
// have clipped in the preview. Preserve the current JPEG residual near
// the start of a drag so a small nudge stays small.
vec3 gradeOriginal(vec3 source, vec3 rendered) {
  vec3 raw = srgbToLab(source);
  vec3 rgb = absoluteGrade(raw, 0.375, u_wbDelta.xy + u_wbDelta.zw, u_highlightRolloff.x, u_globalHsl, u_satParams.zw);
  if (u_originalResidual > 0.0) {
    vec3 old = absoluteGrade(raw, 0.125, u_wbDelta.zw, u_oldRolloff.x, u_scopeHsl, u_satParams.xy);
    rgb = u_keepRetouch ? updatePortrait(source, rendered, rgb, old) : rgb + u_originalResidual * (rendered - old);
  }
  return clamp(rgb, 0.0, 1.0);
}

// A complete desaturation destroys the hue in the rendered preview.
// In a saturation-only split the same hue and lightness run through
// the subject/background blend, then the clothing blend.
float scopedSaturation(float s, vec2 mask, vec2 subject, vec2 background, vec2 clothing) {
  float split = mix(clamp(saturationValue(s, background), 0.0, 1.0),
                    clamp(saturationValue(s, subject), 0.0, 1.0), mask.x);
  return mix(split, clamp(saturationValue(split, clothing), 0.0, 1.0), mask.y);
}

vec3 replayMaskedSaturation(vec3 source, vec3 rendered, vec2 mask) {
  vec3 hls = rgbToHls(source);
  float old = scopedSaturation(hls.z, mask, u_subjSat.xy, u_bgSat.xy, u_clothSat.xy);
  float next = scopedSaturation(hls.z, mask, u_subjSat.zw, u_bgSat.zw, u_clothSat.zw);
  vec3 after = hlsToRgb(vec3(hls.xy, next));
  vec3 before = hlsToRgb(vec3(hls.xy, old));
  float keep = 1.0 - smoothstep(0.01, 0.10, abs(next - old));
  return clamp(after + keep * (rendered - before), 0.0, 1.0);
}

void main() {
  vec3 baseRgb = texture(u_baseTex, v_uv).rgb;
  // A failed replacement can leave a previous photo bound. Display
  // the baked preview until all inputs for this adjustment are ready.
  bool replay = u_originalResidual >= 0.0 || u_useOriginalForMask;
  if (!u_inputsReady ||
      (replay && any(notEqual(textureSize(u_beforeTex, 0), textureSize(u_baseTex, 0))))) {
    fragColor = vec4(baseRgb, 1.0);
    return;
  }
  if (u_originalResidual >= 0.0) {
    fragColor = vec4(gradeOriginal(texture(u_beforeTex, v_uv).rgb, baseRgb), 1.0);
    return;
  }
  vec3 rgb = baseRgb;
  vec2 fullUv = u_uvRect.xy + v_uv * u_uvRect.zw;
  if (u_useOriginalForMask) {
    vec2 mask = texture(u_maskTex, fullUv).rg;
    fragColor = vec4(replayMaskedSaturation(texture(u_beforeTex, v_uv).rgb, baseRgb, mask), 1.0);
    return;
  }

  if (u_retouchParams.w > 0.5) {
    rgb = applyLiveRetouchDelta(rgb, v_uv, fullUv);
  }

  if (u_flags.w > 0.5) {
    rgb = invertVignette(rgb, fullUv, u_oldVig);
  }

  if (u_calibDefringe.z > 0.5) {
    rgb = applyDefringeGpu(rgb, v_uv);
  }
  if (u_calibDefringe.y > 0.5) {
    rgb = applyCameraCalibrationGpu(rgb);
  }

  // 1) Global Tone, WB & 3-way Color Grading in CIE Lab
  if (u_flags.x > 0.5 || u_flags.y > 0.5 || u_flags2.y > 0.5) {
    vec3 lab = srgbToLab(rgb, u_flags2.y > 0.5 ? 0.0 : u_oldRolloff.x);
    if (u_flags2.y > 0.5) {
      float oldL = clamp(lab.x / 100.0, 0.0, 1.0);
      lab -= evalColorGradingDelta(oldL, u_cgOldS, u_cgOldM, u_cgOldH, u_cgOldBB);
      lab.x = clamp(lab.x, 0.0, 100.0);
    }
    vec3 prior = lab;
    if (u_flags.x > 0.5) {
      float mappedL = texture(u_lutTex, vec2(lutCoord(lab.x / 100.0), 0.125)).r;
      lab.x = mappedL * 100.0;
    }
    if (u_flags.x > 0.5 || u_flags.y > 0.5) balanceLab(lab, prior.x, u_wbDelta);
    if (u_flags2.y > 0.5) {
      float newL = clamp(lab.x / 100.0, 0.0, 1.0);
      lab += evalColorGradingDelta(newL, u_cgNewS, u_cgNewM, u_cgNewH, u_cgNewBB);
      lab.x = clamp(lab.x, 0.0, 100.0);
      lab.y = clamp(lab.y, -127.0, 127.0);
      lab.z = clamp(lab.z, -127.0, 127.0);
    }
    rgb = u_flags2.y > 0.5 ? labToSrgb(lab) : updateTone(rgb, lab, prior, vec2(u_oldRolloff.x, u_highlightRolloff.x));
  }

  // 2) Global 8-band HSL & Saturation/Vibrance
  if (u_flags2.x > 0.5 || u_flags.z > 0.5) {
    rgb = applyColorBands(rgb, u_globalHsl, u_flags2.x > 0.5, u_satParams);
  }

  // 3) Global RGB channel curves (Row 0)
  rgb = vec3(
    texture(u_lutTex, vec2(lutCoord(rgb.r), 0.125)).g,
    texture(u_lutTex, vec2(lutCoord(rgb.g), 0.125)).b,
    texture(u_lutTex, vec2(lutCoord(rgb.b), 0.125)).a
  );

  // 4) Semantic-masked Subject (R), Background (1-R), and Clothing (G) real-time grading
  if (u_flags2.z > 0.5 || u_flags2.w > 0.5) {
    vec3 sem = texture(u_maskTex, fullUv).rgb;
    if (u_flags2.z > 0.5) {
      float alpha = sem.r;
      if (saturationOnly(u_subjFlags) && saturationOnly(u_bgFlags) &&
          (u_scopeHslChannel < 0.5 || u_scopeHslChannel > 2.5)) {
        rgb = adjustMaskedSaturation(rgb, u_bgSat, u_subjSat, alpha);
      } else {
        bool subjOn = (u_subjFlags.x + u_subjFlags.y + u_subjFlags.z + u_subjFlags.w > 0.5) || abs(u_scopeHslChannel - 1.0) < 0.2;
        bool bgOn = (u_bgFlags.x + u_bgFlags.y + u_bgFlags.z + u_bgFlags.w > 0.5) || abs(u_scopeHslChannel - 2.0) < 0.2;
        vec3 fg = subjOn ? applyScopeTransform(rgb, 0.375, vec2(u_oldRolloff.y, u_highlightRolloff.y), u_subjWb, u_subjSat, u_subjFlags, abs(u_scopeHslChannel - 1.0) < 0.2) : rgb;
        vec3 bg = bgOn ? applyScopeTransform(rgb, 0.625, vec2(u_oldRolloff.z, u_highlightRolloff.z), u_bgWb, u_bgSat, u_bgFlags, abs(u_scopeHslChannel - 2.0) < 0.2) : rgb;
        rgb = mix(bg, fg, alpha);
      }
    }
    if (u_flags2.w > 0.5) {
      float cMask = sem.g;
      if (saturationOnly(u_clothFlags) && u_scopeHslChannel < 2.5) {
        rgb = adjustMaskedSaturation(rgb, vec4(0.0), u_clothSat, cMask);
      } else {
        vec3 clothed = applyScopeTransform(rgb, 0.875, vec2(u_oldRolloff.w, u_highlightRolloff.w), u_clothWb, u_clothSat, u_clothFlags, abs(u_scopeHslChannel - 3.0) < 0.2);
        rgb = mix(rgb, clothed, cMask);
      }
    }
  }

  if (abs(u_creativeLutParams.y - u_creativeLutParams.x) > 1e-4) {
    rgb = apply3dLutStrengthDelta(rgb, u_creativeLut3dTex, u_creativeLutParams.x, u_creativeLutParams.y, 1.0);
  }

  if (abs(u_globalSpatial.y) > 1e-4) {
    rgb = applyBackgroundBlurGpu(rgb, v_uv, fullUv, u_globalSpatial.y);
  }

  if (abs(u_globalSpatial.x) > 1e-4) {
    rgb = applyGlobalDehazeGpu(rgb, v_uv, u_globalSpatial.x);
  }

  if (abs(u_globalDetail.x) + abs(u_globalDetail.y) + abs(u_globalDetail.z) + abs(u_globalDetail.w) > 1e-4) {
    rgb = applyGlobalDetailGpu(rgb, v_uv, fullUv, u_flags2.z > 0.5);
  }

  if (u_localSatOpacity.y > 0.5) {
    rgb = applyLocalLayerDelta(rgb, v_uv, fullUv);
  }

  if (u_cmLutParams.w > 0.5) {
    float cmWeight = 1.0;
    if (u_cmLutParams.z > 0.5) {
      // The LUT already contains its colour-based limits. Only the
      // photographed subject's mask may attenuate the result a second time.
      cmWeight = 1.0 - texture(u_localMaskTex, fullUv).r;
    }
    rgb = apply3dLutStrengthDelta(rgb, u_cmLut3dTex, u_cmLutParams.x, u_cmLutParams.y, cmWeight);
  }

  if (u_flags.w > 0.5) {
    rgb = applyVignette(rgb, fullUv, u_newVig);
  }

  vec3 safeBase = clamp(baseRgb, 0.0, 1.0);
  vec3 safeOut = clamp(rgb, 0.0, 1.0);
  rgb = vec3(
    (isnan(rgb.r) || isinf(rgb.r)) ? safeBase.r : safeOut.r,
    (isnan(rgb.g) || isinf(rgb.g)) ? safeBase.g : safeOut.g,
    (isnan(rgb.b) || isinf(rgb.b)) ? safeBase.b : safeOut.b
  );
  fragColor = vec4(rgb, 1.0);
}
`;

function compileShader(gl: WebGL2RenderingContext, type: number, source: string): WebGLShader | null {
  const shader = gl.createShader(type);
  if (!shader) return null;
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    gl.deleteShader(shader);
    return null;
  }
  return shader;
}

export function createWebglDarkroomRenderer(canvas: HTMLCanvasElement): WebglDarkroomRenderer | null {
  let gl: WebGL2RenderingContext | null = null;
  try {
    gl = canvas.getContext("webgl2", {
      alpha: false,
      antialias: false,
      depth: false,
      stencil: false,
      premultipliedAlpha: false,
      preserveDrawingBuffer: true,
    });
  } catch {
    return null;
  }
  if (!gl) return null;

  const vs = compileShader(gl, gl.VERTEX_SHADER, VERTEX_SHADER_SRC);
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, FRAGMENT_SHADER_SRC);
  if (!vs || !fs) {
    if (vs) gl.deleteShader(vs);
    if (fs) gl.deleteShader(fs);
    return null;
  }

  const program = gl.createProgram();
  if (!program) {
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    return null;
  }
  gl.attachShader(program, vs);
  gl.attachShader(program, fs);
  gl.linkProgram(program);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    gl.deleteProgram(program);
    return null;
  }

  const vao = gl.createVertexArray();
  const vbo = gl.createBuffer();
  const baseTex = gl.createTexture();
  const lutTex = gl.createTexture();
  const maskTex = gl.createTexture();
  const localMaskTex = gl.createTexture();
  const beforeTex = gl.createTexture();
  const grayTex = gl.createTexture();
  let uploadedGray: Uint8Array | null = null;
  const creativeLut3dTex = gl.createTexture();
  const cmLut3dTex = gl.createTexture();
  const releaseResources = () => {
    if (!gl) return;
    for (const tex of [baseTex, lutTex, maskTex, localMaskTex, beforeTex, grayTex, creativeLut3dTex, cmLut3dTex]) {
      if (tex) gl.deleteTexture(tex);
    }
    if (vao) gl.deleteVertexArray(vao);
    if (vbo) gl.deleteBuffer(vbo);
    gl.deleteProgram(program);
  };
  if (!vao || !vbo || !baseTex || !lutTex || !maskTex || !localMaskTex || !beforeTex || !grayTex || !creativeLut3dTex || !cmLut3dTex) {
    releaseResources();
    return null;
  }

  gl.bindVertexArray(vao);
  gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
  gl.bufferData(
    gl.ARRAY_BUFFER,
    new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]),
    gl.STATIC_DRAW,
  );
  const posLoc = gl.getAttribLocation(program, "a_pos");
  gl.enableVertexAttribArray(posLoc);
  gl.vertexAttribPointer(posLoc, 2, gl.FLOAT, false, 0, 0);
  gl.bindVertexArray(null);

  const configureTexture = (tex: WebGLTexture, nearest = false) => {
    gl!.bindTexture(gl!.TEXTURE_2D, tex);
    const filter = nearest ? gl!.NEAREST : gl!.LINEAR;
    gl!.texParameteri(gl!.TEXTURE_2D, gl!.TEXTURE_MIN_FILTER, filter);
    gl!.texParameteri(gl!.TEXTURE_2D, gl!.TEXTURE_MAG_FILTER, filter);
    gl!.texParameteri(gl!.TEXTURE_2D, gl!.TEXTURE_WRAP_S, gl!.CLAMP_TO_EDGE);
    gl!.texParameteri(gl!.TEXTURE_2D, gl!.TEXTURE_WRAP_T, gl!.CLAMP_TO_EDGE);
  };
  configureTexture(baseTex);
  configureTexture(lutTex);
  configureTexture(maskTex);
  configureTexture(localMaskTex);
  configureTexture(beforeTex);
  configureTexture(grayTex);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, 1, 1, 0, gl.RED, gl.UNSIGNED_BYTE, new Uint8Array([128]));

  // Initialize 1x1 fallback textures so texture units 2, 3 & 4 are always complete.
  gl.activeTexture(gl.TEXTURE2);
  gl.bindTexture(gl.TEXTURE_2D, maskTex);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([0, 0, 0, 255]));
  gl.activeTexture(gl.TEXTURE3);
  gl.bindTexture(gl.TEXTURE_2D, localMaskTex);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([0, 0, 0, 0]));
  gl.activeTexture(gl.TEXTURE4);
  gl.bindTexture(gl.TEXTURE_2D, beforeTex);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([0, 0, 0, 255]));

  const init3dTex = (unit: number, tex3d: WebGLTexture) => {
    gl!.activeTexture(unit);
    gl!.bindTexture(gl!.TEXTURE_3D, tex3d);
    gl!.texParameteri(gl!.TEXTURE_3D, gl!.TEXTURE_MIN_FILTER, gl!.LINEAR);
    gl!.texParameteri(gl!.TEXTURE_3D, gl!.TEXTURE_MAG_FILTER, gl!.LINEAR);
    gl!.texParameteri(gl!.TEXTURE_3D, gl!.TEXTURE_WRAP_S, gl!.CLAMP_TO_EDGE);
    gl!.texParameteri(gl!.TEXTURE_3D, gl!.TEXTURE_WRAP_T, gl!.CLAMP_TO_EDGE);
    gl!.texParameteri(gl!.TEXTURE_3D, gl!.TEXTURE_WRAP_R, gl!.CLAMP_TO_EDGE);
    gl!.texImage3D(
      gl!.TEXTURE_3D,
      0,
      gl!.RGBA,
      1,
      1,
      1,
      0,
      gl!.RGBA,
      gl!.UNSIGNED_BYTE,
      new Uint8Array([128, 128, 128, 255]),
    );
  };
  init3dTex(gl.TEXTURE5, creativeLut3dTex);
  init3dTex(gl.TEXTURE6, cmLut3dTex);
  // Some drivers defer allocation until the texture receives its first
  // pixels. Do not clear that failure at the start of the next upload.
  if (typeof gl.getError === "function" && gl.getError() !== gl.NO_ERROR) {
    releaseResources();
    return null;
  }

  const loc = (name: string) => gl!.getUniformLocation(program, name);
  const uniforms = {
    baseTex: loc("u_baseTex"),
    lutTex: loc("u_lutTex"),
    maskTex: loc("u_maskTex"),
    localMaskTex: loc("u_localMaskTex"),
    localMaskInRoi: loc("u_localMaskInRoi"),
    beforeTex: loc("u_beforeTex"),
    originalResidual: loc("u_originalResidual"),
    replayMotion: loc("u_replayMotion"),
    keepRetouch: loc("u_keepRetouch"),
    preserveSpots: loc("u_preserveSpots"),
    inputsReady: loc("u_inputsReady"),
    useOriginalForMask: loc("u_useOriginalForMask"),
    grayTex: loc("u_grayTex"),
    creativeLut3dTex: loc("u_creativeLut3dTex"),
    cmLut3dTex: loc("u_cmLut3dTex"),
    uvRect: loc("u_uvRect"),
    refSize: loc("u_refSize"),
    calibMat: loc("u_calibMat"),
    calibDefringe: loc("u_calibDefringe"),
    defringeAmts: loc("u_defringeAmts"),
    defringeHues: loc("u_defringeHues"),
    globalDetail: loc("u_globalDetail"),
    globalSpatial: loc("u_globalSpatial"),
    creativeLutParams: loc("u_creativeLutParams"),
    cmLutParams: loc("u_cmLutParams"),
    retouchParams: loc("u_retouchParams"),
    retouchToneParams: loc("u_retouchToneParams"),
    retouchBakedTone: loc("u_retouchBakedTone"),
    faceCount: loc("u_faceCount"),
    faceBounds: loc("u_faceBounds[0]"),
    faceOffsets: loc("u_faceOffsets[0]"),
    faceParams: loc("u_faceParams[0]"),
    localSigmas: loc("u_localSigmas"),
    localTexParams: loc("u_localTexParams"),
    localToneParams: loc("u_localToneParams"),
    localSatOpacity: loc("u_localSatOpacity"),
    wbDelta: loc("u_wbDelta"),
    highlightRolloff: loc("u_highlightRolloff"),
    oldRolloff: loc("u_oldRolloff"),
    satParams: loc("u_satParams"),
    oldVig: loc("u_oldVig"),
    newVig: loc("u_newVig"),
    flags: loc("u_flags"),
    flags2: loc("u_flags2"),
    globalHsl: loc("u_globalHsl"),
    scopeHslChannel: loc("u_scopeHslChannel"),
    scopeHsl: loc("u_scopeHsl"),
    cgOldS: loc("u_cgOldS"),
    cgOldM: loc("u_cgOldM"),
    cgOldH: loc("u_cgOldH"),
    cgOldBB: loc("u_cgOldBB"),
    cgNewS: loc("u_cgNewS"),
    cgNewM: loc("u_cgNewM"),
    cgNewH: loc("u_cgNewH"),
    cgNewBB: loc("u_cgNewBB"),
    subjWb: loc("u_subjWb"),
    subjSat: loc("u_subjSat"),
    subjFlags: loc("u_subjFlags"),
    bgWb: loc("u_bgWb"),
    bgSat: loc("u_bgSat"),
    bgFlags: loc("u_bgFlags"),
    clothWb: loc("u_clothWb"),
    clothSat: loc("u_clothSat"),
    clothFlags: loc("u_clothFlags"),
  };

  let disposed = false;
  let hasBase = false;
  let hasBefore = false;
  let hasSemanticMask = false;
  let hasLocalMask = false;
  let hasCreativeLut = false;
  let hasMatchLut = false;
  const drainGlErrors = () => {
    if (!gl || typeof gl.getError !== "function") return;
    for (let i = 0; i < 8; i += 1) {
      if (gl.getError() === gl.NO_ERROR) break;
    }
  };
  const checkGlHealthy = () => {
    if (!gl || gl.isContextLost()) return false;
    if (typeof gl.getError !== "function") return true;
    return gl.getError() === gl.NO_ERROR;
  };

  // Check each replacement before the next upload or draw drains GL
  // errors. Both a rejected source and an allocation failure invalidate
  // only this input. Other adjustments can still use the renderer.
  function uploadImage(
    unit: number,
    texture: WebGLTexture,
    source: TexImageSource | null,
    empty: Uint8Array,
  ): boolean {
    if (disposed || !gl || gl.isContextLost()) return false;
    drainGlErrors();
    try {
      gl.activeTexture(unit);
      gl.bindTexture(gl.TEXTURE_2D, texture);
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, 0);
      if (source) {
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, source);
      } else {
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, empty);
      }
      return checkGlHealthy() && Boolean(source);
    } catch {
      return false;
    }
  }

  function uploadLut(unit: number, texture: WebGLTexture, rgba17: Uint8Array | null): boolean {
    if (disposed || !gl || gl.isContextLost()) return false;
    drainGlErrors();
    try {
      gl.activeTexture(unit);
      gl.bindTexture(gl.TEXTURE_3D, texture);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      const valid = rgba17?.length === 17 * 17 * 17 * 4;
      const side = valid ? 17 : 1;
      gl.texImage3D(
        gl.TEXTURE_3D, 0, gl.RGBA, side, side, side, 0, gl.RGBA, gl.UNSIGNED_BYTE,
        valid ? rgba17 : new Uint8Array([128, 128, 128, 255]),
      );
      return checkGlHealthy() && valid;
    } catch {
      return false;
    }
  }

  const opaqueBlack = new Uint8Array([0, 0, 0, 255]);
  const transparentBlack = new Uint8Array(4);
  return {
    supported: true,
    uploadBaseImage(source: TexImageSource, width: number, height: number): boolean {
      if (disposed || !gl || gl.isContextLost()) return false;
      if (width > 0 && height > 0) {
        if (canvas.width !== width) canvas.width = width;
        if (canvas.height !== height) canvas.height = height;
      }
      hasBase = uploadImage(gl.TEXTURE0, baseTex, source, opaqueBlack);
      return hasBase;
    },
    uploadBeforeImage(source: TexImageSource | null) {
      hasBefore = uploadImage(gl!.TEXTURE4, beforeTex, source, opaqueBlack);
    },
    uploadSemanticMask(source: TexImageSource | null) {
      hasSemanticMask = uploadImage(gl!.TEXTURE2, maskTex, source, opaqueBlack);
    },
    uploadLocalMask(source: TexImageSource | null) {
      hasLocalMask = uploadImage(gl!.TEXTURE3, localMaskTex, source, transparentBlack);
    },
    uploadCreativeLut3D(rgba17: Uint8Array | null) {
      hasCreativeLut = uploadLut(gl!.TEXTURE5, creativeLut3dTex, rgba17);
    },
    uploadColorMatchLut3D(rgba17: Uint8Array | null) {
      hasMatchLut = uploadLut(gl!.TEXTURE6, cmLut3dTex, rgba17);
    },
    render(
      delta: DarkroomGpuDelta,
      uvRect: [number, number, number, number] = [0, 0, 1, 1],
      refSize?: [number, number],
      localMaskInRoi = false,
    ): boolean {
      if (disposed || !gl || !hasBase || gl.isContextLost()) return false;
      drainGlErrors();
      gl.viewport(0, 0, canvas.width, canvas.height);
      gl.useProgram(program);

      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, baseTex);
      gl.uniform1i(uniforms.baseTex, 0);

      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, lutTex);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      gl.texImage2D(
        gl.TEXTURE_2D,
        0,
        delta.displayLut ? gl.RGBA16F : gl.RGBA,
        LUT_SIZE,
        LUT_ROWS,
        0,
        gl.RGBA,
        delta.displayLut ? gl.FLOAT : gl.UNSIGNED_BYTE,
        delta.displayLut ?? delta.lutRgba256x4,
      );
      gl.uniform1i(uniforms.lutTex, 1);

      gl.activeTexture(gl.TEXTURE2);
      gl.bindTexture(gl.TEXTURE_2D, maskTex);
      gl.uniform1i(uniforms.maskTex, 2);

      gl.activeTexture(gl.TEXTURE3);
      gl.bindTexture(gl.TEXTURE_2D, localMaskTex);
      gl.uniform1i(uniforms.localMaskTex, 3);
      gl.uniform1i(uniforms.localMaskInRoi, localMaskInRoi ? 1 : 0);

      gl.activeTexture(gl.TEXTURE4);
      gl.bindTexture(gl.TEXTURE_2D, beforeTex);
      gl.uniform1i(uniforms.beforeTex, 4);
      gl.uniform1f(uniforms.replayMotion, delta.replayMotion);
      const ready = (!delta.needsBeforeImage || hasBefore) &&
        (!delta.needsSemanticMask || hasSemanticMask) &&
        (!delta.needsLocalMask || hasLocalMask) &&
        (!delta.creativeLutStrengths || hasCreativeLut) &&
        (!delta.colorMatchLutParams || hasMatchLut);
      gl.uniform1i(uniforms.inputsReady, ready ? 1 : 0);
      gl.uniform1i(uniforms.useOriginalForMask, delta.useOriginalForMask ? 1 : 0);
      gl.uniform1i(uniforms.keepRetouch, delta.useColorDifference ? 1 : 0);
      gl.uniform1i(uniforms.preserveSpots, delta.preserveSpotRepairs ? 1 : 0);
      gl.uniform1f(uniforms.originalResidual, (delta.useOriginalForColor || delta.useColorDifference) ? delta.originalResidual : -1);

      gl.activeTexture(gl.TEXTURE5);
      gl.bindTexture(gl.TEXTURE_3D, creativeLut3dTex);
      gl.uniform1i(uniforms.creativeLut3dTex, 5);

      gl.activeTexture(gl.TEXTURE6);
      gl.bindTexture(gl.TEXTURE_3D, cmLut3dTex);
      gl.uniform1i(uniforms.cmLut3dTex, 6);

      gl.activeTexture(gl.TEXTURE7);
      gl.bindTexture(gl.TEXTURE_2D, grayTex);
      gl.uniform1i(uniforms.grayTex, 7);
      const samples = delta.retouchDelta?.faces?.graySamples;
      if (samples && samples !== uploadedGray) {
        // A failed replacement leaves the old texture (or undefined storage).
        // Invalidate both identities until a complete upload succeeds.
        uploadedGray = null;
        try {
          gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, GRAY_TILE_EDGE, samples.length / GRAY_TILE_EDGE,
            0, gl.RED, gl.UNSIGNED_BYTE, samples);
        } catch {
          return false;
        }
        if (!checkGlHealthy()) return false;
        uploadedGray = samples;
      }

      gl.uniformMatrix3fv(uniforms.calibMat, false, delta.calibMatrix3x3);
      gl.uniform3f(
        uniforms.calibDefringe,
        delta.dShadowTint,
        delta.hasCalibrationDelta ? 1 : 0,
        delta.hasDefringeDelta ? 1 : 0,
      );
      gl.uniform2f(uniforms.defringeAmts, delta.defringeAmounts[0], delta.defringeAmounts[1]);
      gl.uniform4f(
        uniforms.defringeHues,
        delta.defringeHueBounds[0],
        delta.defringeHueBounds[1],
        delta.defringeHueBounds[2],
        delta.defringeHueBounds[3],
      );
      gl.uniform4f(
        uniforms.globalDetail,
        delta.globalDetailDelta[0],
        delta.globalDetailDelta[1],
        delta.globalDetailDelta[2],
        delta.globalDetailDelta[3],
      );
      gl.uniform3f(
        uniforms.globalSpatial,
        delta.dGlobalDehaze,
        delta.dBackgroundBlur,
        delta.needsBeforeImage ? 1 : 0,
      );
      if (delta.creativeLutStrengths) {
        gl.uniform2f(uniforms.creativeLutParams, delta.creativeLutStrengths[0], delta.creativeLutStrengths[1]);
      } else {
        gl.uniform2f(uniforms.creativeLutParams, 0, 0);
      }
      if (delta.colorMatchLutParams) {
        gl.uniform4f(
          uniforms.cmLutParams,
          delta.colorMatchLutParams[0],
          delta.colorMatchLutParams[1],
          delta.usesColorMatchMask ? 1 : 0,
          1,
        );
      } else {
        gl.uniform4f(uniforms.cmLutParams, 0, 0, 0, 0);
      }

      if (delta.retouchDelta) {
        const rd = delta.retouchDelta;
        const flagBits = (rd.hasBeforeImage ? 1 : 0) + (rd.useSemanticMask ? 2 : 0);
        gl.uniform4f(uniforms.retouchParams, rd.blendFactor, rd.smoothLift, rd.whitenLift, 1);
        gl.uniform3fv(uniforms.retouchBakedTone, rd.bakedTone);
        gl.uniform1i(uniforms.faceCount, rd.noFaces ? -1 : rd.faces ? rd.faces.params.length / 4 : 0);
        if (rd.faces) {
          gl.uniform4fv(uniforms.faceBounds, rd.faces.bounds);
          gl.uniform4fv(uniforms.faceOffsets, rd.faces.offsets);
          gl.uniform4fv(uniforms.faceParams, rd.faces.params);
        }
        gl.uniform4f(
          uniforms.retouchToneParams,
          rd.warmthLift,
          rd.shadowLift,
          rd.highlightRecovery,
          flagBits,
        );
      } else {
        gl.uniform4f(uniforms.retouchParams, 1, 0, 0, 0);
        gl.uniform4f(uniforms.retouchToneParams, 0, 0, 0, 0);
      }

      const effRefW = Math.max(1, refSize?.[0] ?? canvas.width);
      const effRefH = Math.max(1, refSize?.[1] ?? canvas.height);
      const localSigmas = resolveLocalSpatialSigmas(effRefW, effRefH);
      gl.uniform4f(uniforms.uvRect, uvRect[0], uvRect[1], uvRect[2], uvRect[3]);
      gl.uniform2f(uniforms.refSize, effRefW, effRefH);
      gl.uniform3f(
        uniforms.localSigmas,
        localSigmas.claritySigma,
        localSigmas.sharpnessSigma,
        localSigmas.dehazeSigma,
      );
      if (delta.localDelta) {
        const ld = delta.localDelta;
        gl.uniform4f(uniforms.localTexParams, ld.dClarity, ld.dSharpness, ld.dDehaze, ld.dHueShift);
        gl.uniform4f(uniforms.localToneParams, ld.dExposure, ld.dContrast, ld.dTemp, ld.dTint);
        gl.uniform2f(uniforms.localSatOpacity, ld.satScale, 1);
      } else {
        gl.uniform4f(uniforms.localTexParams, 0, 0, 0, 0);
        gl.uniform4f(uniforms.localToneParams, 0, 0, 0, 0);
        gl.uniform2f(uniforms.localSatOpacity, 1, 0);
      }
      const previous = delta.priorBalance;
      gl.uniform4f(uniforms.wbDelta, delta.dTemp, delta.dTint, previous[0], previous[1]);
      gl.uniform4fv(uniforms.oldRolloff, delta.oldRolloff);
      gl.uniform4fv(uniforms.highlightRolloff, delta.highlightRolloff);
      gl.uniform4f(
        uniforms.satParams,
        delta.oldVibrance,
        delta.oldSaturation,
        delta.newVibrance,
        delta.newSaturation,
      );
      gl.uniform3f(uniforms.oldVig, delta.oldVignette[0], delta.oldVignette[1], delta.oldVignette[2]);
      gl.uniform3f(uniforms.newVig, delta.newVignette[0], delta.newVignette[1], delta.newVignette[2]);
      gl.uniform4f(
        uniforms.flags,
        delta.hasToneDelta ? 1 : 0,
        delta.hasWbDelta ? 1 : 0,
        delta.hasSatDelta ? 1 : 0,
        delta.hasVignetteDelta ? 1 : 0,
      );
      gl.uniform4f(
        uniforms.flags2,
        delta.hasGlobalHslDelta || delta.replayHsl ? 1 : 0,
        delta.hasColorGradingDelta ? 1 : 0,
        delta.hasSubjectDelta || delta.hasBackgroundDelta ? 1 : 0,
        delta.hasClothingDelta ? 1 : 0,
      );
      // A replay has no local scope. Its two band tables hold the target and prior grades.
      gl.uniform4fv(uniforms.globalHsl, delta.replayHsl?.next ?? delta.globalHslDelta);
      gl.uniform1f(uniforms.scopeHslChannel, delta.scopeHslChannel);
      gl.uniform4fv(uniforms.scopeHsl, delta.replayHsl?.old ?? delta.scopeHslDelta);

      gl.uniform3fv(uniforms.cgOldS, delta.oldGrading.shadows);
      gl.uniform3fv(uniforms.cgOldM, delta.oldGrading.midtones);
      gl.uniform3fv(uniforms.cgOldH, delta.oldGrading.highlights);
      gl.uniform2f(uniforms.cgOldBB, delta.oldGrading.blending, delta.oldGrading.balance);
      gl.uniform3fv(uniforms.cgNewS, delta.newGrading.shadows);
      gl.uniform3fv(uniforms.cgNewM, delta.newGrading.midtones);
      gl.uniform3fv(uniforms.cgNewH, delta.newGrading.highlights);
      gl.uniform2f(uniforms.cgNewBB, delta.newGrading.blending, delta.newGrading.balance);

      gl.uniform4f(uniforms.subjWb, delta.subjectParams.dTemp, delta.subjectParams.dTint, previous[2], previous[3]);
      gl.uniform4fv(uniforms.subjSat, delta.subjectParams.sat);
      gl.uniform4fv(uniforms.subjFlags, delta.subjectParams.flags);
      gl.uniform4f(uniforms.bgWb, delta.backgroundParams.dTemp, delta.backgroundParams.dTint, previous[4], previous[5]);
      gl.uniform4fv(uniforms.bgSat, delta.backgroundParams.sat);
      gl.uniform4fv(uniforms.bgFlags, delta.backgroundParams.flags);
      gl.uniform4f(uniforms.clothWb, delta.clothingParams.dTemp, delta.clothingParams.dTint, previous[6], previous[7]);
      gl.uniform4fv(uniforms.clothSat, delta.clothingParams.sat);
      gl.uniform4fv(uniforms.clothFlags, delta.clothingParams.flags);

      gl.bindVertexArray(vao);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      gl.bindVertexArray(null);
      return checkGlHealthy();
    },
    dispose() {
      if (disposed || !gl) return;
      disposed = true;
      releaseResources();
    },
  };
}

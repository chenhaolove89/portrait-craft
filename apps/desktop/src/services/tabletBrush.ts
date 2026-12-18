import type { SourcePoint } from "../types/api";

export interface PointerEventLike {
  pointerType?: string;
  pressure?: number;
  tiltX?: number;
  tiltY?: number;
}

export interface PointerDynamics {
  /** True when event originates from a pressure-capable stylus/tablet pen. */
  isPen: boolean;
  /** Clamped raw hardware pressure in [0, 1] (1 for mouse/touch). */
  rawPressure: number;
  /** Final flow/opacity multiplier in [0.08, 1.0] after sensitivity curve & tilt modulation. */
  effectivePressure: number;
  /** Normalized stylus tilt magnitude in [0, 1] (0 = upright, 1 = >= 65 deg tilt). */
  tiltMagnitude: number;
  /** Flow softening factor derived from stylus tilt in [0.78, 1.0]. */
  tiltFactor: number;
}

export interface InterpolatedStrokeAppendOptions {
  /** Brush radius in normalized image coordinates (short-edge or width fraction). */
  radiusNorm?: number;
  /** Maximum number of points permitted in the stroke. */
  maxPoints?: number;
  /** When true (e.g. pointerup), always capture the final point even if below spacing. */
  force?: boolean;
}

export interface InterpolatedStrokeResult {
  points: SourcePoint[];
  pressures: number[];
  changed: boolean;
}

function clamp(v: number, min: number, max: number): number {
  if (!Number.isFinite(v)) return min;
  if (v < min) return min;
  if (v > max) return max;
  return v;
}

function roundCoord(v: number): number {
  return Math.round(clamp(v, 0, 1) * 10000) / 10000;
}

function roundPressure(v: number): number {
  return Math.round(clamp(v, 0.05, 1) * 1000) / 1000;
}

/**
 * Resolve stylus pressure & optional Wacom tilt into a smooth flow/opacity multiplier.
 *
 * - For mouse, trackpad, or hardware without pressure (`pointerType !== "pen"` or `pressure <= 0`),
 *   smoothly falls back to constant `1.0` so non-tablet workflows remain 100% consistent.
 * - For Wacom / pen devices, applies a gentle commercial-retouching gamma curve (`p^1.15`),
 *   blended with user `sensitivity` in `[0, 1]`, plus optional tilt softening (`tiltX`/`tiltY`).
 */
export function resolvePointerDynamics(
  event: PointerEventLike,
  sensitivity = 0.85,
  previousPressure?: number,
): PointerDynamics {
  const ptrType = (event.pointerType ?? "").toLowerCase();
  const isPen = ptrType === "pen" || ptrType === "stylus";
  const raw = typeof event.pressure === "number" && Number.isFinite(event.pressure)
    ? event.pressure
    : 0;

  if (!isPen || raw <= 0) {
    if (
      isPen &&
      typeof previousPressure === "number" &&
      Number.isFinite(previousPressure) &&
      previousPressure > 0
    ) {
      return {
        isPen: true,
        rawPressure: 0,
        effectivePressure: roundPressure(clamp(previousPressure, 0.08, 1)),
        tiltMagnitude: 0,
        tiltFactor: 1,
      };
    }
    return {
      isPen: false,
      rawPressure: 1,
      effectivePressure: 1,
      tiltMagnitude: 0,
      tiltFactor: 1,
    };
  }

  const s = clamp(sensitivity, 0, 1);
  const clampedRaw = clamp(raw, 0, 1);
  const curved = Math.pow(clampedRaw, 1.15);
  const pressureGain = (1 - s) + s * curved;

  const tx = typeof event.tiltX === "number" && Number.isFinite(event.tiltX) ? event.tiltX : 0;
  const ty = typeof event.tiltY === "number" && Number.isFinite(event.tiltY) ? event.tiltY : 0;
  const tiltMag = clamp(Math.hypot(tx, ty) / 65, 0, 1);
  // Subtle airbrush-style flow softening when pen is heavily tilted
  const tiltFactor = 1 - 0.22 * s * tiltMag;
  const effective = roundPressure(clamp(pressureGain * tiltFactor, 0.08, 1));

  return {
    isPen: true,
    rawPressure: clampedRaw,
    effectivePressure: effective,
    tiltMagnitude: tiltMag,
    tiltFactor,
  };
}

/**
 * Append a pointer sample with distance-based spacing interpolation so fast stylus/mouse strokes
 * never exhibit skipped dabs or jagged polyline breaks, while smoothly interpolating pressure.
 */
export function appendInterpolatedStrokePoint(
  points: readonly SourcePoint[],
  pressures: readonly number[],
  nextPoint: SourcePoint,
  nextPressure: number,
  options: InterpolatedStrokeAppendOptions = {},
): InterpolatedStrokeResult {
  const maxPoints = Math.max(2, Math.floor(options.maxPoints ?? 1024));
  const force = Boolean(options.force);
  const clampedPt: SourcePoint = [roundCoord(nextPoint[0]), roundCoord(nextPoint[1])];
  const clampedP = roundPressure(nextPressure);

  if (points.length === 0) {
    return {
      points: [clampedPt],
      pressures: [clampedP],
      changed: true,
    };
  }

  if (points.length >= maxPoints) {
    return {
      points: points as SourcePoint[],
      pressures: pressures as number[],
      changed: false,
    };
  }

  const lastPt = points[points.length - 1];
  const lastP = pressures.length === points.length ? pressures[pressures.length - 1] : clampedP;
  const dx = clampedPt[0] - lastPt[0];
  const dy = clampedPt[1] - lastPt[1];
  const dist = Math.hypot(dx, dy);

  const radiusNorm = Math.max(0.004, options.radiusNorm ?? 0.03);
  const minDist = Math.max(0.0014, Math.min(0.0045, radiusNorm * 0.14));
  if (!force && dist < minDist) {
    return {
      points: points as SourcePoint[],
      pressures: pressures as number[],
      changed: false,
    };
  }

  if (force && dist < 1e-5) {
    return {
      points: points as SourcePoint[],
      pressures: pressures as number[],
      changed: false,
    };
  }

  const outPts: SourcePoint[] = [...points];
  const outPressures: number[] =
    pressures.length === points.length
      ? [...pressures]
      : points.map(() => lastP);

  // Interpolate intermediate points when moving faster than ~32% of brush radius
  const spacing = clamp(radiusNorm * 0.32, 0.0035, 0.018);
  const remainingSlots = maxPoints - outPts.length;
  const rawSteps = dist > spacing * 1.45 ? Math.ceil(dist / spacing) : 1;
  const steps = Math.max(1, Math.min(rawSteps, remainingSlots, 16));

  // Optional subtle quadratic smoothing using previous segment tangent when >= 2 points exist
  const prevPt = outPts.length >= 2 ? outPts[outPts.length - 2] : null;
  const ctrlX = prevPt
    ? lastPt[0] + (lastPt[0] - prevPt[0]) * 0.18 + dx * 0.32
    : (lastPt[0] + clampedPt[0]) * 0.5;
  const ctrlY = prevPt
    ? lastPt[1] + (lastPt[1] - prevPt[1]) * 0.18 + dy * 0.32
    : (lastPt[1] + clampedPt[1]) * 0.5;

  for (let s = 1; s <= steps; s += 1) {
    const t = s / steps;
    let ix: number;
    let iy: number;
    if (steps > 1 && prevPt) {
      const omt = 1 - t;
      ix = omt * omt * lastPt[0] + 2 * omt * t * ctrlX + t * t * clampedPt[0];
      iy = omt * omt * lastPt[1] + 2 * omt * t * ctrlY + t * t * clampedPt[1];
    } else {
      ix = lastPt[0] + dx * t;
      iy = lastPt[1] + dy * t;
    }
    const ip = lastP + (clampedP - lastP) * t;
    outPts.push([roundCoord(ix), roundCoord(iy)]);
    outPressures.push(roundPressure(ip));
  }

  return {
    points: outPts,
    pressures: outPressures,
    changed: true,
  };
}

/**
 * Only persist `pressures` onto the serialized stroke when real stylus variation exists.
 * Mouse strokes remain cleanly compact and 100% compatible with legacy recipe snapshots.
 */
export function compactStrokePressures(
  pressures: readonly number[] | undefined,
  pointCount: number,
): number[] | undefined {
  if (!pressures || pressures.length !== pointCount || pointCount === 0) return undefined;
  const hasVariation = pressures.some((p) => p < 0.995);
  if (!hasVariation) return undefined;
  return pressures.map(roundPressure);
}

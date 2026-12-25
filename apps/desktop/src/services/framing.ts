import type { AspectRatio, Framing, SourcePoint } from "../types/api";

export interface FrameGeometry {
  width: number;
  height: number;
  left: number;
  top: number;
  cropWidth: number;
  cropHeight: number;
}

export interface FrameTransform extends FrameGeometry {
  safeBox: [number, number, number, number];
  hasWarp: boolean;
  hasDistortion: boolean;
  k1: number;
  k2: number;
  homography: number[];
  invHomography: number[];
}

const clamp = (value: number) => Math.max(0, Math.min(1, value));

export function normalizeFraming(framing?: Partial<Framing> | null): Framing {
  const rotation = framing?.rotation === 90 || framing?.rotation === 180 || framing?.rotation === 270
    ? framing.rotation
    : 0;
  const aspectRatio: AspectRatio =
    framing?.aspect_ratio === "free" ||
    framing?.aspect_ratio === "1:1" ||
    framing?.aspect_ratio === "3:2" ||
    framing?.aspect_ratio === "2:3" ||
    framing?.aspect_ratio === "4:3" ||
    framing?.aspect_ratio === "3:4" ||
    framing?.aspect_ratio === "4:5" ||
    framing?.aspect_ratio === "16:9"
      ? framing.aspect_ratio
      : "original";
  const rawCrop = framing?.crop_box;
  let cropBox: [number, number, number, number] | null = null;
  if (
    Array.isArray(rawCrop) &&
    rawCrop.length === 4 &&
    rawCrop.every((v) => typeof v === "number" && Number.isFinite(v) && v >= 0 && v <= 1) &&
    rawCrop[2] - rawCrop[0] >= 0.02 &&
    rawCrop[3] - rawCrop[1] >= 0.02
  ) {
    cropBox = [rawCrop[0], rawCrop[1], rawCrop[2], rawCrop[3]];
  }
  const num = (v: unknown, min: number, max: number) =>
    typeof v === "number" && Number.isFinite(v) ? Math.max(min, Math.min(max, v)) : 0;
  return {
    rotation,
    flip_horizontal: framing?.flip_horizontal === true,
    flip_vertical: framing?.flip_vertical === true,
    straighten_angle: num(framing?.straighten_angle, -45, 45),
    perspective_horizontal: num(framing?.perspective_horizontal, -100, 100),
    perspective_vertical: num(framing?.perspective_vertical, -100, 100),
    lens_distortion: num(framing?.lens_distortion, -100, 100),
    aspect_ratio: aspectRatio,
    crop_box: cropBox,
  };
}

export function aspectRatioValue(
  aspectRatio: AspectRatio,
  baseWidth: number,
  baseHeight: number,
): number | null {
  if (aspectRatio === "free") return null;
  if (aspectRatio === "original") return baseWidth / Math.max(1e-6, baseHeight);
  const [x, y] = aspectRatio.split(":").map(Number);
  return x / y;
}

function mul3(a: number[], b: number[]): number[] {
  const out = new Array<number>(9).fill(0);
  for (let r = 0; r < 3; r += 1) {
    for (let c = 0; c < 3; c += 1) {
      out[r * 3 + c] =
        a[r * 3] * b[c] +
        a[r * 3 + 1] * b[3 + c] +
        a[r * 3 + 2] * b[6 + c];
    }
  }
  return out;
}

function inv3(m: number[]): number[] {
  const [a, b, c, d, e, f, g, h, i] = m;
  const A = e * i - f * h;
  const B = -(d * i - f * g);
  const C = d * h - e * g;
  const D = -(b * i - c * h);
  const E = a * i - c * g;
  const F = -(a * h - b * g);
  const G = b * f - c * e;
  const H = -(a * f - c * d);
  const I = a * e - b * d;
  const det = a * A + b * B + c * C;
  if (Math.abs(det) < 1e-12) return [1, 0, 0, 0, 1, 0, 0, 0, 1];
  const invDet = 1 / det;
  return [
    A * invDet, D * invDet, G * invDet,
    B * invDet, E * invDet, H * invDet,
    C * invDet, F * invDet, I * invDet,
  ];
}

function projectPoint(h: number[], x: number, y: number): [number, number] {
  const z = h[6] * x + h[7] * y + h[8];
  const safeZ = Math.abs(z) < 1e-12 ? (z >= 0 ? 1e-12 : -1e-12) : z;
  return [(h[0] * x + h[1] * y + h[2]) / safeZ, (h[3] * x + h[4] * y + h[5]) / safeZ];
}

function translation3(tx: number, ty: number): number[] {
  return [1, 0, tx, 0, 1, ty, 0, 0, 1];
}

function buildRectificationHomography(
  ow: number,
  oh: number,
  straightenAngle: number,
  perspectiveHorizontal: number,
  perspectiveVertical: number,
): number[] {
  const cx = ow * 0.5;
  const cy = oh * 0.5;
  const focal = 1.65 * Math.max(ow, oh);
  const k = [focal, 0, cx, 0, focal, cy, 0, 0, 1];
  const kInv = [1 / focal, 0, -cx / focal, 0, 1 / focal, -cy / focal, 0, 0, 1];

  const pitch = (perspectiveVertical * 0.22 * Math.PI) / 180;
  const yaw = (perspectiveHorizontal * 0.22 * Math.PI) / 180;
  const roll = (straightenAngle * Math.PI) / 180;

  const cosP = Math.cos(pitch);
  const sinP = Math.sin(pitch);
  const cosY = Math.cos(yaw);
  const sinY = Math.sin(yaw);
  const cosR = Math.cos(roll);
  const sinR = Math.sin(roll);

  const rx = [1, 0, 0, 0, cosP, -sinP, 0, sinP, cosP];
  const ry = [cosY, 0, sinY, 0, 1, 0, -sinY, 0, cosY];
  const hPersp = mul3(mul3(k, mul3(ry, rx)), kInv);
  const [px, py] = projectPoint(hPersp, cx, cy);
  const tCenter = translation3(cx - px, cy - py);
  const hRoll = [
    cosR, -sinR, cx * (1 - cosR) + cy * sinR,
    sinR, cosR, cy * (1 - cosR) - cx * sinR,
    0, 0, 1,
  ];
  return mul3(hRoll, mul3(tCenter, hPersp));
}

function computeSafeInscribedBox(
  ow: number,
  oh: number,
  hO2R: number[],
): [number, number, number, number] {
  const eps = Math.min(ow, oh) > 4 ? 0.5 : 0;
  const quad: [number, number][] = [
    projectPoint(hO2R, eps, eps),
    projectPoint(hO2R, ow - eps, eps),
    projectPoint(hO2R, ow - eps, oh - eps),
    projectPoint(hO2R, eps, oh - eps),
  ];
  const cx = ow * 0.5;
  const cy = oh * 0.5;
  const halfW = ow * 0.5;
  const halfH = oh * 0.5;

  const lines: Array<[number, number, number]> = [];
  for (let idx = 0; idx < 4; idx += 1) {
    const [x1, y1] = quad[idx];
    const [x2, y2] = quad[(idx + 1) % 4];
    let a = y1 - y2;
    let b = x2 - x1;
    let c = x1 * y2 - x2 * y1;
    if (a * cx + b * cy + c < 0) {
      a = -a;
      b = -b;
      c = -c;
    }
    lines.push([a, b, c]);
  }

  let sMax = 1.0;
  for (const [sx, sy] of [[-1, -1], [1, -1], [1, 1], [-1, 1]] as const) {
    const dx = sx * halfW;
    const dy = sy * halfH;
    for (const [a, b, c] of lines) {
      const centerVal = a * cx + b * cy + c;
      const slope = a * dx + b * dy;
      if (slope < -1e-12) {
        sMax = Math.min(sMax, Math.max(0, centerVal) / -slope);
      }
    }
  }
  const sSafe = Math.max(0.05, Math.min(1.0, sMax * 0.9985));
  return [
    cx - sSafe * halfW,
    cy - sSafe * halfH,
    cx + sSafe * halfW,
    cy + sSafe * halfH,
  ];
}

function lensDistortionCoeffs(lensDistortion: number): [number, number] {
  const d = Math.max(-1, Math.min(1, lensDistortion / 100));
  const k1 = -0.34 * d;
  const k2 = 0.08 * k1 * Math.abs(k1);
  return [k1, k2];
}

function undistortedToOrientedPoint(
  ux: number,
  uy: number,
  ow: number,
  oh: number,
  k1: number,
  k2: number,
): [number, number] {
  const cx = (ow - 1) * 0.5;
  const cy = (oh - 1) * 0.5;
  const rNorm = Math.max(1, Math.hypot(ow * 0.5, oh * 0.5));
  const dx = ux - cx;
  const dy = uy - cy;
  const r2 = (dx / rNorm) ** 2 + (dy / rNorm) ** 2;
  const factor = 1 + k1 * r2 + k2 * r2 * r2;
  return [cx + dx * factor, cy + dy * factor];
}

function orientedToUndistortedPoint(
  ox: number,
  oy: number,
  ow: number,
  oh: number,
  k1: number,
  k2: number,
): [number, number] {
  const cx = (ow - 1) * 0.5;
  const cy = (oh - 1) * 0.5;
  const rNorm = Math.max(1, Math.hypot(ow * 0.5, oh * 0.5));
  const dxSrc = (ox - cx) / rNorm;
  const dySrc = (oy - cy) / rNorm;
  const rSrc = Math.hypot(dxSrc, dySrc);
  if (rSrc < 1e-8) return [ox, oy];

  const evalG = (rv: number) => {
    const r2 = rv * rv;
    return rv * (1 + k1 * r2 + k2 * r2 * r2);
  };
  const evalDG = (rv: number) => {
    const r2 = rv * rv;
    return 1 + 3 * k1 * r2 + 5 * k2 * r2 * r2;
  };

  let lo = 0;
  let hi = rSrc;
  if (k1 < 0) {
    // g'(r) = 1 + 3*k1*u + 5*k2*u^2 = 0 has a unique positive root uMax = rMax^2
    let rMax: number;
    if (Math.abs(k2) > 1e-12) {
      const disc = Math.max(0, 9 * k1 * k1 - 20 * k2);
      const uMax = (-3 * k1 - Math.sqrt(disc)) / (10 * k2);
      rMax = uMax > 0 ? Math.sqrt(uMax) : 1 / Math.sqrt(-3 * k1);
    } else {
      rMax = 1 / Math.sqrt(-3 * k1);
    }
    const gMax = evalG(rMax);
    if (rSrc >= gMax) {
      const rOut = rMax + (rSrc - gMax);
      const ratioOut = rOut / rSrc;
      return [cx + (ox - cx) * ratioOut, cy + (oy - cy) * ratioOut];
    }
    hi = rMax;
  }

  let r = Math.min(hi, Math.max(lo, rSrc));
  for (let i = 0; i < 16; i += 1) {
    const f = evalG(r) - rSrc;
    if (Math.abs(f) < 1e-7) break;
    if (f < 0) lo = r;
    else hi = r;
    const df = evalDG(r);
    const newton = Math.abs(df) > 1e-6 ? r - f / df : Number.NaN;
    if (Number.isFinite(newton) && newton > lo && newton < hi) {
      r = newton;
    } else {
      r = 0.5 * (lo + hi);
    }
  }
  const ratio = r / rSrc;
  return [cx + (ox - cx) * ratio, cy + (oy - cy) * ratio];
}

function computeSafeBoxWithDistortion(
  ow: number,
  oh: number,
  hR2O: number[],
  k1: number,
  k2: number,
): [number, number, number, number] {
  const cx = ow * 0.5;
  const cy = oh * 0.5;
  const halfW = ow * 0.5;
  const halfH = oh * 0.5;
  const eps = Math.min(ow, oh) > 4 ? 0.5 : 0;
  const samples: Array<[number, number]> = [];
  for (let i = 0; i <= 16; i += 1) {
    const t = -1 + (2 * i) / 16;
    samples.push([t, -1], [1, t], [t, 1], [-1, t]);
  }
  const fits = (scale: number) => {
    for (const [u, v] of samples) {
      const rx = cx + u * scale * halfW;
      const ry = cy + v * scale * halfH;
      const [ux, uy] = projectPoint(hR2O, rx, ry);
      const [ox, oy] = undistortedToOrientedPoint(ux, uy, ow, oh, k1, k2);
      if (ox < eps || ox > ow - 1 - eps || oy < eps || oy > oh - 1 - eps) {
        return false;
      }
    }
    return true;
  };
  let sSafe = 1;
  if (!fits(1)) {
    let lo = 0.05;
    let hi = 1;
    for (let i = 0; i < 22; i += 1) {
      const mid = 0.5 * (lo + hi);
      if (fits(mid)) lo = mid;
      else hi = mid;
    }
    sSafe = Math.max(0.05, Math.min(1, lo * 0.998));
  }
  return [cx - sSafe * halfW, cy - sSafe * halfH, cx + sSafe * halfW, cy + sSafe * halfH];
}

export function frameTransform(
  [sourceWidth, sourceHeight]: [number, number],
  settings: Framing,
): FrameTransform {
  const f = normalizeFraming(settings);
  const rotated = f.rotation === 90 || f.rotation === 270;
  const width = rotated ? sourceHeight : sourceWidth;
  const height = rotated ? sourceWidth : sourceHeight;
  const straighten = f.straighten_angle ?? 0;
  const perspH = f.perspective_horizontal ?? 0;
  const perspV = f.perspective_vertical ?? 0;
  const distortion = f.lens_distortion ?? 0;
  const hasPerspective =
    Math.abs(straighten) > 1e-4 || Math.abs(perspH) > 1e-4 || Math.abs(perspV) > 1e-4;
  const hasDistortion = Math.abs(distortion) > 1e-4;
  const [k1, k2] = hasDistortion ? lensDistortionCoeffs(distortion) : [0, 0];
  const hasWarp = hasPerspective || hasDistortion;

  const hO2R = hasPerspective
    ? buildRectificationHomography(width, height, straighten, perspH, perspV)
    : [1, 0, 0, 0, 1, 0, 0, 0, 1];
  const safeBox: [number, number, number, number] = hasDistortion
    ? computeSafeBoxWithDistortion(width, height, inv3(hO2R), k1, k2)
    : hasPerspective
      ? computeSafeInscribedBox(width, height, hO2R)
      : [0, 0, width, height];

  const [sx0, sy0, sx1, sy1] = safeBox;
  const safeW = Math.max(1, sx1 - sx0);
  const safeH = Math.max(1, sy1 - sy0);
  const targetRatio = aspectRatioValue(f.aspect_ratio, width, height);

  if (!f.crop_box && !hasWarp) {
    let cropWidth = width;
    let cropHeight = height;
    if (f.aspect_ratio !== "original" && f.aspect_ratio !== "free") {
      const [x, y] = f.aspect_ratio.split(":").map(Number);
      cropWidth = Math.max(1, Math.min(width, Math.round((height * x) / y)));
      cropHeight = Math.max(1, Math.min(height, Math.round((width * y) / x)));
    }
    const left = Math.floor((width - cropWidth) / 2);
    const top = Math.floor((height - cropHeight) / 2);
    return {
      width,
      height,
      left,
      top,
      cropWidth,
      cropHeight,
      safeBox,
      hasWarp: false,
      hasDistortion: false,
      k1: 0,
      k2: 0,
      homography: translation3(left === 0 ? 0 : -left, top === 0 ? 0 : -top),
      invHomography: translation3(left, top),
    };
  }

  let rx0 = f.crop_box ? sx0 + f.crop_box[0] * safeW : sx0;
  let ry0 = f.crop_box ? sy0 + f.crop_box[1] * safeH : sy0;
  let rx1 = f.crop_box ? sx0 + f.crop_box[2] * safeW : sx1;
  let ry1 = f.crop_box ? sy0 + f.crop_box[3] * safeH : sy1;
  let rw = Math.max(1, rx1 - rx0);
  let rh = Math.max(1, ry1 - ry0);

  if (targetRatio !== null) {
    const curRatio = rw / rh;
    if (Math.abs(curRatio - targetRatio) / Math.max(1e-6, targetRatio) > 1e-3) {
      const rcx = (rx0 + rx1) * 0.5;
      const rcy = (ry0 + ry1) * 0.5;
      const cw = Math.min(rw, rh * targetRatio);
      const ch = Math.min(rh, rw / targetRatio);
      rx0 = rcx - cw * 0.5;
      rx1 = rcx + cw * 0.5;
      ry0 = rcy - ch * 0.5;
      ry1 = rcy + ch * 0.5;
      rw = Math.max(1, rx1 - rx0);
      rh = Math.max(1, ry1 - ry0);
    }
  }

  if (!hasWarp) {
    const left = Math.max(0, Math.min(width - 1, Math.round(rx0)));
    const top = Math.max(0, Math.min(height - 1, Math.round(ry0)));
    const cropWidth = Math.max(1, Math.min(width - left, Math.round(rw)));
    const cropHeight = Math.max(1, Math.min(height - top, Math.round(rh)));
    return {
      width,
      height,
      left,
      top,
      cropWidth,
      cropHeight,
      safeBox,
      hasWarp: false,
      hasDistortion: false,
      k1: 0,
      k2: 0,
      homography: translation3(left === 0 ? 0 : -left, top === 0 ? 0 : -top),
      invHomography: translation3(left, top),
    };
  }

  const outW = Math.max(1, Math.round(rw));
  const outH = Math.max(1, Math.round(rh));
  const sxScale = outW / rw;
  const syScale = outH / rh;
  const tCrop = [sxScale, 0, -rx0 * sxScale, 0, syScale, -ry0 * syScale, 0, 0, 1];
  const hO2F = mul3(tCrop, hO2R);
  return {
    width,
    height,
    left: Math.max(0, Math.min(width - 1, Math.floor(rx0))),
    top: Math.max(0, Math.min(height - 1, Math.floor(ry0))),
    cropWidth: outW,
    cropHeight: outH,
    safeBox,
    hasWarp: true,
    hasDistortion,
    k1,
    k2,
    homography: hO2F,
    invHomography: inv3(hO2F),
  };
}

export function frameGeometry(
  sourceSize: [number, number],
  settings: Framing,
): FrameGeometry {
  const { width, height, left, top, cropWidth, cropHeight } = frameTransform(sourceSize, settings);
  return { width, height, left, top, cropWidth, cropHeight };
}

/** Convert a displayed, framed point into normalized original-image coordinates without clamping to [0, 1]. */
export function toSourcePointUnclamped(
  point: SourcePoint,
  sourceSize: [number, number],
  settings: Framing,
): SourcePoint {
  const [width, height] = sourceSize;
  const f = normalizeFraming(settings);
  const frame = frameTransform(sourceSize, f);
  const fx = point[0] * Math.max(1, frame.cropWidth - 1);
  const fy = point[1] * Math.max(1, frame.cropHeight - 1);
  let [x, y] = frame.hasWarp
    ? projectPoint(frame.invHomography, fx, fy)
    : [frame.left + fx, frame.top + fy];
  if (frame.hasDistortion) {
    [x, y] = undistortedToOrientedPoint(x, y, frame.width, frame.height, frame.k1, frame.k2);
  }
  if (f.flip_vertical) y = frame.height - 1 - y;
  if (f.flip_horizontal) x = frame.width - 1 - x;
  switch (f.rotation) {
    case 90: [x, y] = [y, height - 1 - x]; break;
    case 180: [x, y] = [width - 1 - x, height - 1 - y]; break;
    case 270: [x, y] = [width - 1 - y, x]; break;
  }
  return [x / Math.max(1, width - 1), y / Math.max(1, height - 1)];
}

/** Convert a displayed, framed point into normalized original-image coordinates. */
export function toSourcePoint(
  point: SourcePoint,
  sourceSize: [number, number],
  settings: Framing,
): SourcePoint {
  const [sx, sy] = toSourcePointUnclamped([clamp(point[0]), clamp(point[1])], sourceSize, settings);
  return [clamp(sx), clamp(sy)];
}

/** Convert a saved source-space point into the displayed, framed canvas without clamping to [0, 1]. */
export function toFramedPointUnclamped(
  point: SourcePoint,
  sourceSize: [number, number],
  settings: Framing,
): SourcePoint {
  const [width, height] = sourceSize;
  const f = normalizeFraming(settings);
  const frame = frameTransform(sourceSize, f);
  let x = point[0] * Math.max(1, width - 1);
  let y = point[1] * Math.max(1, height - 1);
  switch (f.rotation) {
    case 90: [x, y] = [height - 1 - y, x]; break;
    case 180: [x, y] = [width - 1 - x, height - 1 - y]; break;
    case 270: [x, y] = [y, width - 1 - x]; break;
  }
  if (f.flip_horizontal) x = frame.width - 1 - x;
  if (f.flip_vertical) y = frame.height - 1 - y;
  if (!frame.hasWarp) {
    return [
      (x - frame.left) / Math.max(1, frame.cropWidth - 1),
      (y - frame.top) / Math.max(1, frame.cropHeight - 1),
    ];
  }
  if (frame.hasDistortion) {
    [x, y] = orientedToUndistortedPoint(x, y, frame.width, frame.height, frame.k1, frame.k2);
  }
  const [fx, fy] = projectPoint(frame.homography, x, y);
  return [
    fx / Math.max(1, frame.cropWidth - 1),
    fy / Math.max(1, frame.cropHeight - 1),
  ];
}

/** Convert a saved source-space point into the displayed, framed canvas. */
export function toFramedPoint(
  point: SourcePoint,
  sourceSize: [number, number],
  settings: Framing,
): SourcePoint {
  const [fx, fy] = toFramedPointUnclamped([clamp(point[0]), clamp(point[1])], sourceSize, settings);
  return [clamp(fx), clamp(fy)];
}

/** Return the active crop_box inside the untrimmed safe_box normalized to [0..1]. */
export function resolveNormalizedCropBox(
  sourceSize: [number, number],
  settings: Framing,
): [number, number, number, number] {
  const f = normalizeFraming(settings);
  if (f.crop_box) return f.crop_box;
  const rotated = f.rotation === 90 || f.rotation === 270;
  const ow = rotated ? sourceSize[1] : sourceSize[0];
  const oh = rotated ? sourceSize[0] : sourceSize[1];
  const ratio = aspectRatioValue(f.aspect_ratio, ow, oh);
  if (ratio === null || f.aspect_ratio === "original") return [0, 0, 1, 1];
  const untrimmed = frameTransform(sourceSize, {
    ...f,
    aspect_ratio: "free",
    crop_box: null,
  });
  const sw = Math.max(1, untrimmed.safeBox[2] - untrimmed.safeBox[0]);
  const sh = Math.max(1, untrimmed.safeBox[3] - untrimmed.safeBox[1]);
  const currentRatio = sw / sh;
  if (currentRatio > ratio) {
    const nw = ratio / currentRatio;
    const margin = (1 - nw) * 0.5;
    return [margin, 0, 1 - margin, 1];
  }
  const nh = currentRatio / ratio;
  const margin = (1 - nh) * 0.5;
  return [0, margin, 1, 1 - margin];
}

export function brushDisplaySize(
  size: number,
  sourceSize: [number, number],
  settings: Framing,
  displaySize: [number, number],
): number {
  const frame = frameGeometry(sourceSize, settings);
  return size * Math.min(...sourceSize) * Math.min(
    displaySize[0] / frame.cropWidth,
    displaySize[1] / frame.cropHeight,
  );
}

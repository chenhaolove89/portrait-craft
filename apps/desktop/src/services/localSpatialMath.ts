/**
 * Physical-scale-normalized local texture operators (clarity, sharpness, dehaze, hue_shift)
 * shared by the desktop WebGL2 real-time darkroom shader and CPU parity verification tests.
 *
 * Formulas, kernel sigmas, and 9-tap separable Gaussian weights are bit-aligned with
 * backend `portrait_craft.retouch.local_masks` so Preview / 1:1 ROI / 16-bit Export
 * satisfy MAE <= 1.0 / 255.
 */

export const GAUSS9_OFFSETS: readonly number[] = [-4, -3, -2, -1, 0, 1, 2, 3, 4];

const RAW_G9 = GAUSS9_OFFSETS.map((k) => Math.exp(-0.5 * (k / 2) * (k / 2)));
const RAW_G9_SUM = RAW_G9.reduce((acc, v) => acc + v, 0);

export const GAUSS9_WEIGHTS: readonly number[] = RAW_G9.map((v) => v / RAW_G9_SUM);

/**
 * 5-tap GPU bilinear equivalent of the 9-tap Gaussian kernel (GL_LINEAR hardware lerp).
 * Folding adjacent pairs (k=1,2) and (k=3,4) yields exact 2D 9x9 separable Gaussian
 * weights in only 5x5 = 25 texture fetches inside WebGL2.
 */
const W0 = GAUSS9_WEIGHTS[4];
const W1 = GAUSS9_WEIGHTS[5];
const W2 = GAUSS9_WEIGHTS[6];
const W3 = GAUSS9_WEIGHTS[7];
const W4 = GAUSS9_WEIGHTS[8];
const WA = W1 + W2;
const WB = W3 + W4;
const OA = (1 * W1 + 2 * W2) / WA;
const OB = (3 * W3 + 4 * W4) / WB;

export const GAUSS5_BILINEAR_OFFSETS: readonly number[] = [-OB, -OA, 0, OA, OB];
export const GAUSS5_BILINEAR_WEIGHTS: readonly number[] = [WB, WA, W0, WA, WB];

export interface LocalSpatialSigmas {
  claritySigma: number;
  sharpnessSigma: number;
  dehazeSigma: number;
}

/**
 * Resolve reference-pixel Gaussian sigmas strictly normalized to the source photograph's
 * physical short edge (matches Python `resolve_local_spatial_sigmas`).
 */
export function resolveLocalSpatialSigmas(refWidth: number, refHeight: number): LocalSpatialSigmas {
  const shortEdge = Math.max(1, Math.min(Math.round(refWidth), Math.round(refHeight)));
  return {
    claritySigma: Math.max(2.0, Math.min(24.0, shortEdge * 0.004)),
    sharpnessSigma: Math.max(0.75, Math.min(4.0, shortEdge * 0.00085)),
    dehazeSigma: Math.max(4.0, Math.min(48.0, shortEdge * 0.012)),
  };
}

/**
 * Convert a reference-pixel sigma into WebGL2 texture UV sampling step, taking into account
 * the active ROI `uvRect` so Fit previews and 1:1 ROI crops cover the exact same physical area.
 */
export function resolveWebglUvStepForSigma(
  sigmaRefPx: number,
  refSize: [number, number],
  uvRect: [number, number, number, number] = [0, 0, 1, 1],
): [number, number] {
  const refW = Math.max(1, refSize[0]);
  const refH = Math.max(1, refSize[1]);
  const uvW = Math.max(1e-4, uvRect[2]);
  const uvH = Math.max(1e-4, uvRect[3]);
  const stepRef = sigmaRefPx * 0.5;
  return [stepRef / refW / uvW, stepRef / refH / uvH];
}

function clamp01(v: number): number {
  return v <= 0 ? 0 : v >= 1 ? 1 : v;
}

function smoothstep(x: number, e0: number, e1: number): number {
  const d = e1 - e0;
  if (Math.abs(d) < 1e-8) return x >= e1 ? 1 : 0;
  const t = clamp01((x - e0) / d);
  return t * t * (3 - 2 * t);
}

function srgbToLinear(c: number): number {
  return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}

function linearToSrgb(c: number): number {
  const v = clamp01(c);
  return v <= 0.0031308 ? v * 12.92 : 1.055 * Math.pow(v, 1 / 2.4) - 0.055;
}

function rgbToLab(r: number, g: number, b: number): [number, number, number] {
  const lr = srgbToLinear(r);
  const lg = srgbToLinear(g);
  const lb = srgbToLinear(b);
  const x = (0.4124564 * lr + 0.3575761 * lg + 0.1804375 * lb) / 0.95047;
  const y = 0.2126729 * lr + 0.7151522 * lg + 0.072175 * lb;
  const z = (0.0193339 * lr + 0.119192 * lg + 0.9503041 * lb) / 1.08883;
  const f = (t: number) => (t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116);
  const fx = f(x);
  const fy = f(y);
  const fz = f(z);
  return [116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)];
}

function labToRgb(l: number, a: number, b: number): [number, number, number] {
  const fy = (l + 16) / 116;
  const fx = a / 500 + fy;
  const fz = fy - b / 200;
  const x3 = fx * fx * fx;
  const y3 = fy * fy * fy;
  const z3 = fz * fz * fz;
  const x = (x3 > 0.008856 ? x3 : (fx - 16 / 116) / 7.787) * 0.95047;
  const y = y3 > 0.008856 ? y3 : (fy - 16 / 116) / 7.787;
  const z = (z3 > 0.008856 ? z3 : (fz - 16 / 116) / 7.787) * 1.08883;
  const r = 3.2404542 * x - 1.5371385 * y - 0.4985314 * z;
  const g = -0.969266 * x + 1.8760108 * y + 0.041556 * z;
  const bl = 0.0556434 * x - 0.2040259 * y + 1.0572252 * z;
  return [linearToSrgb(r), linearToSrgb(g), linearToSrgb(bl)];
}

/**
 * Exact separable 9-tap bilinear Gaussian matching both WebGL2 GL_LINEAR+CLAMP_TO_EDGE
 * and backend `local_masks._separable_9tap_gaussian_2d`.
 */
export function separable9TapGaussian2d(
  field: Float32Array,
  width: number,
  height: number,
  stepX: number,
  stepY: number,
): Float32Array {
  const horiz = new Float32Array(width * height);
  const out = new Float32Array(width * height);
  const maxX = Math.max(0, width - 1);
  const maxY = Math.max(0, height - 1);

  for (let y = 0; y < height; y += 1) {
    const row = y * width;
    for (let x = 0; x < width; x += 1) {
      let acc = 0;
      for (let i = 0; i < 9; i += 1) {
        const pos = Math.max(0, Math.min(maxX, x + GAUSS9_OFFSETS[i] * stepX));
        const lo = Math.floor(pos);
        const hi = Math.min(maxX, lo + 1);
        const frac = pos - lo;
        acc += (field[row + lo] * (1 - frac) + field[row + hi] * frac) * GAUSS9_WEIGHTS[i];
      }
      horiz[row + x] = acc;
    }
  }

  for (let y = 0; y < height; y += 1) {
    const row = y * width;
    for (let x = 0; x < width; x += 1) {
      let acc = 0;
      for (let i = 0; i < 9; i += 1) {
        const pos = Math.max(0, Math.min(maxY, y + GAUSS9_OFFSETS[i] * stepY));
        const lo = Math.floor(pos);
        const hi = Math.min(maxY, lo + 1);
        const frac = pos - lo;
        acc += (horiz[lo * width + x] * (1 - frac) + horiz[hi * width + x] * frac) * GAUSS9_WEIGHTS[i];
      }
      out[row + x] = acc;
    }
  }
  return out;
}

export interface LocalSpatialOpParams {
  clarity: number;
  sharpness: number;
  dehaze: number;
  airlight?: [number, number, number];
}

/**
 * Deterministic TypeScript reference evaluator mirroring the WebGL2 local spatial shader
 * on a float32 RGB buffer [0..1] (length = width * height * 3).
 */
export function evaluateLocalSpatialOperatorsCpu(
  rgbFloat: Float32Array,
  width: number,
  height: number,
  refSize: [number, number],
  params: LocalSpatialOpParams,
  uvRect: [number, number, number, number] = [0, 0, 1, 1],
): Float32Array {
  const sigmas = resolveLocalSpatialSigmas(refSize[0], refSize[1]);
  const n = width * height;
  const working = new Float32Array(rgbFloat);

  // 1) Local dehaze / haze
  const dehazeAmt = Math.max(-1, Math.min(1, params.dehaze));
  if (Math.abs(dehazeAmt) > 1e-4) {
    const air = params.airlight ?? [0.9, 0.9, 0.9];
    const [du, dv] = resolveWebglUvStepForSigma(sigmas.dehazeSigma, refSize, uvRect);
    const stepX = du * width;
    const stepY = dv * height;

    if (dehazeAmt > 0) {
      const dark = new Float32Array(n);
      const a0 = Math.max(0.15, air[0]);
      const a1 = Math.max(0.15, air[1]);
      const a2 = Math.max(0.15, air[2]);
      for (let i = 0; i < n; i += 1) {
        const o = i * 3;
        dark[i] = Math.min(working[o] / a0, working[o + 1] / a1, working[o + 2] / a2);
      }
      const darkSmooth = separable9TapGaussian2d(dark, width, height, stepX, stepY);
      const mix = 0.82 * dehazeAmt;
      for (let i = 0; i < n; i += 1) {
        const o = i * 3;
        const r = working[o];
        const g = working[o + 1];
        const b = working[o + 2];
        const dMix = 0.55 * darkSmooth[i] + 0.45 * dark[i];
        const tSafe = Math.max(0.3, 1 - 0.65 * dehazeAmt * dMix);
        let rr = (r - air[0]) / tSafe + air[0];
        let rg = (g - air[1]) / tSafe + air[1];
        let rb = (b - air[2]) / tSafe + air[2];
        const softToe = (v: number) => (v < 0.06 ? 0.06 * Math.tanh(Math.max(0, v) / 0.06) : v);
        rr = clamp01(softToe(rr));
        rg = clamp01(softToe(rg));
        rb = clamp01(softToe(rb));
        const srcChroma = Math.max(r, g, b) - Math.min(r, g, b);
        const recChroma = Math.max(rr, rg, rb) - Math.min(rr, rg, rb);
        const recLuma = 0.2126 * rr + 0.7152 * rg + 0.0722 * rb;
        const cScale = Math.min(1, (srcChroma * 1.38 + 0.04) / Math.max(recChroma, 1e-4));
        rr = recLuma + (rr - recLuma) * cScale;
        rg = recLuma + (rg - recLuma) * cScale;
        rb = recLuma + (rb - recLuma) * cScale;
        working[o] = clamp01(r * (1 - mix) + rr * mix);
        working[o + 1] = clamp01(g * (1 - mix) + rg * mix);
        working[o + 2] = clamp01(b * (1 - mix) + rb * mix);
      }
    } else {
      const haze = -dehazeAmt * 0.52;
      const blend = haze * 0.65;
      const rPlane = new Float32Array(n);
      const gPlane = new Float32Array(n);
      const bPlane = new Float32Array(n);
      for (let i = 0; i < n; i += 1) {
        rPlane[i] = working[i * 3];
        gPlane[i] = working[i * 3 + 1];
        bPlane[i] = working[i * 3 + 2];
      }
      const gr = separable9TapGaussian2d(rPlane, width, height, stepX, stepY);
      const gg = separable9TapGaussian2d(gPlane, width, height, stepX, stepY);
      const gb = separable9TapGaussian2d(bPlane, width, height, stepX, stepY);
      const ar = Math.max(0.84, air[0]);
      const ag = Math.max(0.84, air[1]);
      const ab = Math.max(0.84, air[2]);
      for (let i = 0; i < n; i += 1) {
        const o = i * 3;
        working[o] = clamp01(working[o] * (1 - blend) + (0.65 * ar + 0.35 * gr[i]) * blend);
        working[o + 1] = clamp01(working[o + 1] * (1 - blend) + (0.65 * ag + 0.35 * gg[i]) * blend);
        working[o + 2] = clamp01(working[o + 2] * (1 - blend) + (0.65 * ab + 0.35 * gb[i]) * blend);
      }
    }
  }

  // 2) Local clarity & edge-gated sharpening in CIE Lab L*
  if (Math.abs(params.clarity) > 1e-4 || params.sharpness > 1e-4) {
    const lPlane = new Float32Array(n);
    const aPlane = new Float32Array(n);
    const bPlane = new Float32Array(n);
    for (let i = 0; i < n; i += 1) {
      const o = i * 3;
      const [l, a, b] = rgbToLab(working[o], working[o + 1], working[o + 2]);
      lPlane[i] = l;
      aPlane[i] = a;
      bPlane[i] = b;
    }

    if (Math.abs(params.clarity) > 1e-4) {
      const [du, dv] = resolveWebglUvStepForSigma(sigmas.claritySigma, refSize, uvRect);
      const localL = separable9TapGaussian2d(lPlane, width, height, du * width, dv * height);
      for (let i = 0; i < n; i += 1) {
        const l = lPlane[i];
        const guard = smoothstep(l, 3, 14) * (1 - 0.35 * smoothstep(l, 86, 99));
        const diff = Math.max(-15, Math.min(15, l - localL[i]));
        lPlane[i] = Math.max(0, Math.min(100, l + params.clarity * 0.55 * diff * guard));
      }
    }

    if (params.sharpness > 1e-4) {
      const [du, dv] = resolveWebglUvStepForSigma(sigmas.sharpnessSigma, refSize, uvRect);
      const softL = separable9TapGaussian2d(lPlane, width, height, du * width, dv * height);
      for (let i = 0; i < n; i += 1) {
        const l = lPlane[i];
        const fine = Math.max(-7, Math.min(7, l - softL[i]));
        const gate = smoothstep(Math.abs(fine), 0.35, 2.0);
        lPlane[i] = Math.max(0, Math.min(100, l + params.sharpness * fine * gate));
      }
    }

    for (let i = 0; i < n; i += 1) {
      const [r, g, b] = labToRgb(lPlane[i], aPlane[i], bPlane[i]);
      const o = i * 3;
      working[o] = r;
      working[o + 1] = g;
      working[o + 2] = b;
    }
  }

  return working;
}

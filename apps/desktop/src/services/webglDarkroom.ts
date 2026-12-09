import type { ColorAdjustments, ToneCurve, WorkbenchRecipe } from "../types/api";

const IDENTITY_CURVE: ToneCurve = [0, 0.25, 0.5, 0.75, 1];
const LUT_SIZE = 256;
const FLOAT_EPS = 1e-4;
const VIGNETTE_EPS = 0.05;

export interface DarkroomGpuDelta {
  /** 256x1 RGBA8 LUT texture: R=Lab L* tone, G=Red curve, B=Green curve, A=Blue curve. */
  lutRgba256: Uint8Array;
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
  hasToneDelta: boolean;
  hasChannelCurveDelta: boolean;
  hasWbDelta: boolean;
  hasSatDelta: boolean;
  hasVignetteDelta: boolean;
}

export interface WebglDarkroomRenderer {
  readonly supported: boolean;
  uploadBaseImage(source: TexImageSource, width: number, height: number): void;
  render(delta: DarkroomGpuDelta, uvRect?: [number, number, number, number]): void;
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

/**
 * Exact 256-point Lab L* transfer curve matching backend `_tone_lut`.
 */
export function buildToneLut256(color: ColorAdjustments): Float32Array {
  const out = new Float32Array(LUT_SIZE);
  const curveLut = buildPchipCurveLut(resolveCurve(color.curve), LUT_SIZE);
  const expGain = Math.pow(2, color.exposure);
  const contrastGain = Math.pow(2, color.contrast);
  const invSpan = 1 / Math.max(1e-4, color.white_point - color.black_point);
  const invGamma = 1 / Math.max(0.1, color.gamma);

  for (let i = 0; i < LUT_SIZE; i += 1) {
    const level0 = i / (LUT_SIZE - 1);
    const light = level0 * 100;
    const linear = level0 > 0.08 ? Math.pow((level0 + 0.16) / 1.16, 3) : light / 903.3;
    const exposed = clamp01(linear * expGain);
    let level = exposed > 0.008856 ? 1.16 * Math.cbrt(exposed) - 0.16 : exposed * 9.033;
    level = (level - 0.5) * contrastGain + 0.5;
    const shadowBell = smoothstep(level, 0.015, 0.14) * (1 - smoothstep(level, 0.12, 0.68));
    level += 0.32 * color.shadows * shadowBell;
    level += 0.27 * color.highlights * smoothstep(level, 0.37, 0.98);
    level += 0.17 * color.blacks * (1 - smoothstep(level, 0.0, 0.28));
    level += 0.17 * color.whites * smoothstep(level, 0.71, 1.0);
    const normalized = Math.pow(clamp01((level - color.black_point) * invSpan), invGamma);
    out[i] = sampleLut(curveLut, normalized);
  }
  return out;
}

/**
 * Compose `newLut(oldLut^-1(y))` so the GPU shader transforms the already-rendered base frame
 * into the live slider target without double-applying the old adjustments.
 */
export function buildInverseCompositionLut256(
  oldLut: Float32Array,
  newLut: Float32Array,
  fallbackExposureDelta = 0,
): Uint8Array {
  const n = LUT_SIZE;
  const monoOld = new Float32Array(n);
  monoOld[0] = oldLut[0];
  for (let i = 1; i < n; i += 1) {
    monoOld[i] = Math.max(monoOld[i - 1], oldLut[i]);
  }

  const out = new Uint8Array(n);
  const expFallbackScale = Math.pow(2, fallbackExposureDelta * 0.45);
  for (let i = 0; i < n; i += 1) {
    const y = i / (n - 1);
    let mapped: number;
    if (y <= monoOld[0] + 1e-6) {
      mapped = newLut[0];
      if (fallbackExposureDelta < 0) {
        mapped = clamp01(Math.min(mapped, y * expFallbackScale));
      }
    } else if (y >= monoOld[n - 1] - 1e-6) {
      mapped = newLut[n - 1];
      if (fallbackExposureDelta > 0) {
        mapped = clamp01(Math.max(mapped, y * expFallbackScale));
      }
    } else {
      let lo = 0;
      let hi = n - 1;
      while (lo + 1 < hi) {
        const mid = (lo + hi) >> 1;
        if (monoOld[mid] <= y) lo = mid;
        else hi = mid;
      }
      const span = monoOld[hi] - monoOld[lo];
      const frac = span > 1e-6 ? (y - monoOld[lo]) / span : 0;
      const x = (lo + clamp01(frac)) / (n - 1);
      mapped = sampleLut(newLut, x);
    }
    out[i] = Math.max(0, Math.min(255, Math.round(clamp01(mapped) * 255)));
  }
  return out;
}

/**
 * Compute GPU shader delta between the live `current` recipe and the recipe baked into
 * the most recently returned backend preview frame (`rendered`).
 * Returns `null` when the frame already matches or when non-darkroom geometry/preset changed.
 */
export function computeDarkroomGpuDelta(
  current: WorkbenchRecipe,
  rendered: WorkbenchRecipe | null | undefined,
  options?: { disabled?: boolean },
): DarkroomGpuDelta | null {
  if (!rendered || options?.disabled) return null;
  if (current.preset !== rendered.preset) return null;
  if (JSON.stringify(current.adjustments.framing) !== JSON.stringify(rendered.adjustments.framing)) {
    return null;
  }

  const cur = current.adjustments.color;
  const old = rendered.adjustments.color;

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

  if (!hasToneDelta && !hasChannelCurveDelta && !hasWbDelta && !hasSatDelta && !hasVignetteDelta) {
    return null;
  }

  const dExposure = cur.exposure - old.exposure;
  const toneLut = hasToneDelta
    ? buildInverseCompositionLut256(buildToneLut256(old), buildToneLut256(cur), dExposure)
    : null;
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

  const lutRgba256 = new Uint8Array(LUT_SIZE * 4);
  for (let i = 0; i < LUT_SIZE; i += 1) {
    lutRgba256[i * 4] = toneLut ? toneLut[i] : i;
    lutRgba256[i * 4 + 1] = redLut ? redLut[i] : i;
    lutRgba256[i * 4 + 2] = greenLut ? greenLut[i] : i;
    lutRgba256[i * 4 + 3] = blueLut ? blueLut[i] : i;
  }

  return {
    lutRgba256,
    dExposure,
    dTemp,
    dTint,
    oldVibrance: old.vibrance,
    oldSaturation: old.saturation,
    newVibrance: cur.vibrance,
    newSaturation: cur.saturation,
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
    hasToneDelta,
    hasChannelCurveDelta,
    hasWbDelta,
    hasSatDelta,
    hasVignetteDelta,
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
uniform sampler2D u_lutTex;
uniform vec4 u_uvRect;
uniform vec2 u_wbDelta;
uniform vec4 u_satParams;
uniform vec3 u_oldVig;
uniform vec3 u_newVig;
uniform vec4 u_flags;

in vec2 v_uv;
out vec4 fragColor;

float srgbToLinearChannel(float c) {
  return (c <= 0.04045) ? (c / 12.92) : pow((c + 0.055) / 1.055, 2.4);
}

float linearToSrgbChannel(float c) {
  float v = clamp(c, 0.0, 1.0);
  return (v <= 0.0031308) ? (v * 12.92) : (1.055 * pow(v, 1.0 / 2.4) - 0.055);
}

vec3 srgbToLab(vec3 rgb) {
  vec3 lin = vec3(
    srgbToLinearChannel(rgb.r),
    srgbToLinearChannel(rgb.g),
    srgbToLinearChannel(rgb.b)
  );
  float x = (0.4124564 * lin.r + 0.3575761 * lin.g + 0.1804375 * lin.b) / 0.95047;
  float y = (0.2126729 * lin.r + 0.7151522 * lin.g + 0.0721750 * lin.b);
  float z = (0.0193339 * lin.r + 0.1191920 * lin.g + 0.9503041 * lin.b) / 1.08883;

  float fx = (x > 0.008856) ? pow(x, 1.0 / 3.0) : (7.787 * x + 16.0 / 116.0);
  float fy = (y > 0.008856) ? pow(y, 1.0 / 3.0) : (7.787 * y + 16.0 / 116.0);
  float fz = (z > 0.008856) ? pow(z, 1.0 / 3.0) : (7.787 * z + 16.0 / 116.0);

  return vec3(116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz));
}

vec3 labToSrgb(vec3 lab) {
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

  return vec3(
    linearToSrgbChannel(r),
    linearToSrgbChannel(g),
    linearToSrgbChannel(b)
  );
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

float vignetteWeight(vec2 fullUv, float midpoint, float feather) {
  vec2 centered = (fullUv - 0.5) * 2.0;
  float dist = length(centered) / 1.41421356;
  float rMid = 0.18 + 0.72 * midpoint;
  float soft = 0.10 + 0.70 * feather;
  return smoothstep(rMid - soft * 0.5, rMid + soft * 0.5, dist);
}

vec3 invertVignette(vec3 rgb, vec2 fullUv, vec3 vig) {
  if (abs(vig.x) < 1e-4) return rgb;
  float w = vignetteWeight(fullUv, vig.y, vig.z);
  if (vig.x < 0.0) {
    float gain = max(0.05, pow(2.0, vig.x * 2.4 * w));
    vec3 lin = pow(clamp(rgb, 0.0, 1.0), vec3(2.2)) / gain;
    return pow(clamp(lin, 0.0, 1.0), vec3(1.0 / 2.2));
  }
  float lift = min(0.92, vig.x * 0.65 * w);
  return clamp((rgb - lift) / max(0.08, 1.0 - lift), 0.0, 1.0);
}

vec3 applyVignette(vec3 rgb, vec2 fullUv, vec3 vig) {
  if (abs(vig.x) < 1e-4) return rgb;
  float w = vignetteWeight(fullUv, vig.y, vig.z);
  if (vig.x < 0.0) {
    float gain = pow(2.0, vig.x * 2.4 * w);
    vec3 lin = pow(clamp(rgb, 0.0, 1.0), vec3(2.2)) * gain;
    return pow(clamp(lin, 0.0, 1.0), vec3(1.0 / 2.2));
  }
  float lift = vig.x * 0.65 * w;
  return clamp(rgb + (1.0 - rgb) * lift, 0.0, 1.0);
}

void main() {
  vec3 rgb = texture(u_baseTex, v_uv).rgb;
  vec2 fullUv = u_uvRect.xy + v_uv * u_uvRect.zw;

  if (u_flags.w > 0.5) {
    rgb = invertVignette(rgb, fullUv, u_oldVig);
  }

  if (u_flags.x > 0.5 || u_flags.y > 0.5) {
    vec3 lab = srgbToLab(rgb);
    if (u_flags.x > 0.5) {
      float mappedL = texture(u_lutTex, vec2(lutCoord(lab.x / 100.0), 0.5)).r;
      lab.x = mappedL * 100.0;
    }
    if (u_flags.y > 0.5) {
      float weight = smoothstep(2.0, 22.0, lab.x) * (1.0 - 0.50 * smoothstep(90.0, 100.0, lab.x));
      lab.y += (10.0 * u_wbDelta.y + 2.5 * u_wbDelta.x) * weight;
      lab.z += 20.0 * u_wbDelta.x * weight;
    }
    rgb = labToSrgb(lab);
  }

  if (u_flags.z > 0.5) {
    vec3 hls = rgbToHls(rgb);
    float s = hls.z;
    float fOld = max(0.15, 1.0 + u_satParams.y + 0.7 * u_satParams.x * (1.0 - s));
    float fNew = max(0.0, 1.0 + u_satParams.w + 0.7 * u_satParams.z * (1.0 - s));
    hls.z = clamp(s * (fNew / fOld), 0.0, 1.0);
    rgb = hlsToRgb(hls);
  }

  rgb = vec3(
    texture(u_lutTex, vec2(lutCoord(rgb.r), 0.5)).g,
    texture(u_lutTex, vec2(lutCoord(rgb.g), 0.5)).b,
    texture(u_lutTex, vec2(lutCoord(rgb.b), 0.5)).a
  );

  if (u_flags.w > 0.5) {
    rgb = applyVignette(rgb, fullUv, u_newVig);
  }

  fragColor = vec4(clamp(rgb, 0.0, 1.0), 1.0);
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
      preserveDrawingBuffer: false,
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
  if (!vao || !vbo || !baseTex || !lutTex) {
    gl.deleteProgram(program);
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

  const configureTexture = (tex: WebGLTexture) => {
    gl!.bindTexture(gl!.TEXTURE_2D, tex);
    gl!.texParameteri(gl!.TEXTURE_2D, gl!.TEXTURE_MIN_FILTER, gl!.LINEAR);
    gl!.texParameteri(gl!.TEXTURE_2D, gl!.TEXTURE_MAG_FILTER, gl!.LINEAR);
    gl!.texParameteri(gl!.TEXTURE_2D, gl!.TEXTURE_WRAP_S, gl!.CLAMP_TO_EDGE);
    gl!.texParameteri(gl!.TEXTURE_2D, gl!.TEXTURE_WRAP_T, gl!.CLAMP_TO_EDGE);
  };
  configureTexture(baseTex);
  configureTexture(lutTex);

  const uniforms = {
    baseTex: gl.getUniformLocation(program, "u_baseTex"),
    lutTex: gl.getUniformLocation(program, "u_lutTex"),
    uvRect: gl.getUniformLocation(program, "u_uvRect"),
    wbDelta: gl.getUniformLocation(program, "u_wbDelta"),
    satParams: gl.getUniformLocation(program, "u_satParams"),
    oldVig: gl.getUniformLocation(program, "u_oldVig"),
    newVig: gl.getUniformLocation(program, "u_newVig"),
    flags: gl.getUniformLocation(program, "u_flags"),
  };

  let disposed = false;
  let hasBase = false;

  return {
    supported: true,
    uploadBaseImage(source: TexImageSource, width: number, height: number) {
      if (disposed || !gl || gl.isContextLost()) return;
      if (width > 0 && height > 0) {
        if (canvas.width !== width) canvas.width = width;
        if (canvas.height !== height) canvas.height = height;
      }
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, baseTex);
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, 0);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, source);
      hasBase = true;
    },
    render(delta: DarkroomGpuDelta, uvRect: [number, number, number, number] = [0, 0, 1, 1]) {
      if (disposed || !gl || !hasBase || gl.isContextLost()) return;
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
        gl.RGBA,
        LUT_SIZE,
        1,
        0,
        gl.RGBA,
        gl.UNSIGNED_BYTE,
        delta.lutRgba256,
      );
      gl.uniform1i(uniforms.lutTex, 1);

      gl.uniform4f(uniforms.uvRect, uvRect[0], uvRect[1], uvRect[2], uvRect[3]);
      gl.uniform2f(uniforms.wbDelta, delta.dTemp, delta.dTint);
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

      gl.bindVertexArray(vao);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      gl.bindVertexArray(null);
    },
    dispose() {
      if (disposed || !gl) return;
      disposed = true;
      gl.deleteTexture(baseTex);
      gl.deleteTexture(lutTex);
      gl.deleteBuffer(vbo);
      gl.deleteVertexArray(vao);
      gl.deleteProgram(program);
    },
  };
}

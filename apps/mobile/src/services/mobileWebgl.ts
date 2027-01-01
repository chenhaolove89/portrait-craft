import { t } from "../i18n";
/** Zero-dependency on-device WebGL2 60fps darkroom engine + offline Canvas exporter. */

import {
  HUE_BAND_ORDER,
  type MobileColorRecipe,
  type MobileHistogramRgb,
} from "../types/mobile";

const KELVIN_MIN = 2000;
const KELVIN_NEUTRAL = 5500;
const KELVIN_MAX = 10000;

function clamp(value: number, min: number, max: number): number {
  if (!Number.isFinite(value)) return min;
  return Math.min(max, Math.max(min, value));
}

/**
 * Map normalized temperature [-1, 1] to Kelvin [2000K, 10000K] with 0 == 5500K.
 * Uses piecewise-linear segments around 5500K for exact invertibility.
 */
export function relativeTempToKelvin(temp: number): number {
  const t = clamp(temp, -1, 1);
  if (t >= 0) {
    return Math.round(KELVIN_NEUTRAL + t * (KELVIN_MAX - KELVIN_NEUTRAL));
  }
  return Math.round(KELVIN_NEUTRAL + t * (KELVIN_NEUTRAL - KELVIN_MIN));
}

/** Inverse mapping from Kelvin [2000K, 10000K] back to normalized temperature [-1, 1]. */
export function kelvinToRelativeTemp(kelvin: number): number {
  const k = clamp(kelvin, KELVIN_MIN, KELVIN_MAX);
  if (k >= KELVIN_NEUTRAL) {
    return (k - KELVIN_NEUTRAL) / (KELVIN_MAX - KELVIN_NEUTRAL);
  }
  return (k - KELVIN_NEUTRAL) / (KELVIN_NEUTRAL - KELVIN_MIN);
}

/**
 * Build a 256-entry tone-mapping LUT in [0, 1] reflecting exposure, contrast,
 * highlights, shadows, whites, and blacks. Guaranteed monotonic non-decreasing
 * so tonal transitions remain artifact-free.
 */
export function buildToneCurveLut(recipe: MobileColorRecipe): Float32Array {
  const lut: Float32Array = new Float32Array(256);
  const exposureMul = Math.pow(2, clamp(recipe.exposure, -4, 4) * 0.72);
  const contrast = clamp(recipe.contrast, -1, 1);
  const highlights = clamp(recipe.highlights, -1, 1);
  const shadows = clamp(recipe.shadows, -1, 1);
  const whites = clamp(recipe.whites, -1, 1);
  const blacks = clamp(recipe.blacks, -1, 1);

  const isIdentity =
    Math.abs(recipe.exposure) < 1e-6 &&
    Math.abs(contrast) < 1e-6 &&
    Math.abs(highlights) < 1e-6 &&
    Math.abs(shadows) < 1e-6 &&
    Math.abs(whites) < 1e-6 &&
    Math.abs(blacks) < 1e-6;

  if (isIdentity) {
    for (let i = 0; i < 256; i++) {
      lut[i] = i / 255;
    }
    return lut;
  }

  let prev = 0;
  for (let i = 0; i < 256; i++) {
    const x = i / 255;
    // Apply exposure in quasi-linear space then smoothly roll off highlights.
    let y = x * exposureMul;
    if (y > 0.85) {
      const excess = y - 0.85;
      y = 0.85 + (0.15 * excess) / (excess + 0.15);
    }

    // Shadows (bell centered near darks) & Blacks (toe).
    const shadowWeight = Math.pow(1 - x, 2.2) * x * 4.0;
    const blackWeight = Math.pow(1 - x, 3.2);
    y += shadows * 0.24 * shadowWeight;
    y += blacks * 0.14 * blackWeight;

    // Highlights (bell centered near brights) & Whites (shoulder).
    const highlightWeight = Math.pow(x, 2.2) * (1 - x) * 4.0;
    const whiteWeight = Math.pow(x, 3.2);
    y += highlights * 0.24 * highlightWeight;
    y += whites * 0.14 * whiteWeight;

    // Filmic S-curve contrast centered at mid-gray 0.5.
    const centered = y - 0.5;
    y = 0.5 + centered * (1 + contrast * 0.55) + contrast * 0.08 * Math.sin(Math.PI * 2 * clamp(y, 0, 1)) * -0.35;

    const clamped = clamp(y, 0, 1);
    const mono = i === 0 ? clamped : Math.max(prev, clamped);
    lut[i] = mono;
    prev = mono;
  }
  return lut;
}

const VERTEX_SHADER_SRC = `#version 300 es
in vec2 a_position;
in vec2 a_texCoord;
out vec2 v_uv;
void main() {
  gl_Position = vec4(a_position, 0.0, 1.0);
  v_uv = a_texCoord;
}
`;

const FRAGMENT_SHADER_SRC = `#version 300 es
precision highp float;

in vec2 v_uv;
out vec4 outColor;

uniform sampler2D u_image;
uniform sampler2D u_toneLut;
uniform float u_temperature;
uniform float u_tint;
uniform float u_vibrance;
uniform float u_saturation;
uniform float u_vignette;
uniform float u_focusPeaking;
uniform float u_zebraThreshold;
uniform vec3 u_hsl[8];

const float HUE_CENTERS[8] = float[8](
  0.0, 30.0, 60.0, 120.0, 180.0, 225.0, 275.0, 320.0
);

vec3 rgbToHsl(vec3 c) {
  float maxC = max(max(c.r, c.g), c.b);
  float minC = min(min(c.r, c.g), c.b);
  float l = 0.5 * (maxC + minC);
  float d = maxC - minC;
  if (d < 1e-5) {
    return vec3(0.0, 0.0, l);
  }
  float s = l > 0.5 ? d / (2.0 - maxC - minC) : d / (maxC + minC);
  float h = 0.0;
  if (maxC == c.r) {
    h = mod((c.g - c.b) / d + (c.g < c.b ? 6.0 : 0.0), 6.0);
  } else if (maxC == c.g) {
    h = (c.b - c.r) / d + 2.0;
  } else {
    h = (c.r - c.g) / d + 4.0;
  }
  return vec3(h * 60.0, s, l);
}

float hue2rgb(float p, float q, float t) {
  if (t < 0.0) t += 1.0;
  if (t > 1.0) t -= 1.0;
  if (t < 1.0 / 6.0) return p + (q - p) * 6.0 * t;
  if (t < 0.5) return q;
  if (t < 2.0 / 3.0) return p + (q - p) * (2.0 / 3.0 - t) * 6.0;
  return p;
}

vec3 hslToRgb(vec3 hsl) {
  float h = mod(hsl.x, 360.0) / 360.0;
  float s = clamp(hsl.y, 0.0, 1.0);
  float l = clamp(hsl.z, 0.0, 1.0);
  if (s < 1e-5) {
    return vec3(l);
  }
  float q = l < 0.5 ? l * (1.0 + s) : l + s - l * s;
  float p = 2.0 * l - q;
  return vec3(
    hue2rgb(p, q, h + 1.0 / 3.0),
    hue2rgb(p, q, h),
    hue2rgb(p, q, h - 1.0 / 3.0)
  );
}

float hueBandWeight(float hueDeg, float centerDeg) {
  float diff = abs(hueDeg - centerDeg);
  diff = min(diff, 360.0 - diff);
  return smoothstep(42.0, 0.0, diff);
}

void main() {
  vec4 src = texture(u_image, v_uv);
  vec3 rgb = src.rgb;

  // 1. Perceptual luminance tone curve LUT preserving chromaticity ratio.
  float luma = dot(rgb, vec3(0.2126, 0.7152, 0.0722));
  float mappedLuma = texture(u_toneLut, vec2(clamp(luma, 0.0, 1.0), 0.5)).r;
  float gain = luma > 1e-4 ? mappedLuma / luma : 1.0;
  vec3 ratioRgb = clamp(rgb * gain, 0.0, 1.0);
  vec3 channelRgb = vec3(
    texture(u_toneLut, vec2(clamp(rgb.r, 0.0, 1.0), 0.5)).r,
    texture(u_toneLut, vec2(clamp(rgb.g, 0.0, 1.0), 0.5)).r,
    texture(u_toneLut, vec2(clamp(rgb.b, 0.0, 1.0), 0.5)).r
  );
  rgb = mix(channelRgb, ratioRgb, 0.65);

  // 2. White balance (Temperature + Tint).
  rgb.r *= 1.0 + u_temperature * 0.22 + u_tint * 0.08;
  rgb.g *= 1.0 - u_tint * 0.14;
  rgb.b *= 1.0 - u_temperature * 0.22 + u_tint * 0.08;
  rgb = clamp(rgb, 0.0, 1.0);

  // 3. Skin-aware vibrance + global saturation.
  float gray = dot(rgb, vec3(0.2126, 0.7152, 0.0722));
  float maxC = max(max(rgb.r, rgb.g), rgb.b);
  float minC = min(min(rgb.r, rgb.g), rgb.b);
  float currentSat = maxC - minC;
  float skinProtect = smoothstep(0.05, 0.25, rgb.r - rgb.b) * smoothstep(0.0, 0.2, rgb.r - rgb.g);
  float vibAmount = u_vibrance * (1.0 - currentSat * 0.75) * (1.0 - skinProtect * 0.35);
  rgb = clamp(mix(vec3(gray), rgb, 1.0 + vibAmount + u_saturation), 0.0, 1.0);

  // 4. 8-band selective HSL adjustments.
  vec3 hsl = rgbToHsl(rgb);
  if (hsl.y > 0.015) {
    float dh = 0.0;
    float ds = 0.0;
    float dl = 0.0;
    for (int i = 0; i < 8; i++) {
      float w = hueBandWeight(hsl.x, HUE_CENTERS[i]);
      dh += w * u_hsl[i].x;
      ds += w * u_hsl[i].y;
      dl += w * u_hsl[i].z;
    }
    hsl.x = mod(hsl.x + dh + 360.0, 360.0);
    hsl.y = clamp(hsl.y * (1.0 + ds), 0.0, 1.0);
    hsl.z = clamp(hsl.z + dl * 0.24 * (1.0 - abs(2.0 * hsl.z - 1.0)), 0.0, 1.0);
    rgb = hslToRgb(hsl);
  }

  // 5. Radial vignette (-100 darkens edges, +100 brightens edges).
  if (abs(u_vignette) > 0.5) {
    vec2 centered = (v_uv - 0.5) * 2.0;
    float dist = length(centered);
    float falloff = smoothstep(0.45, 1.45, dist);
    float factor = 1.0 + (u_vignette / 100.0) * 0.78 * falloff;
    rgb = clamp(rgb * factor, 0.0, 1.0);
  }

  // 6. Live monitor assist: focus peaking (screen-space gradient) & overexposure zebra stripes.
  if (u_focusPeaking > 0.5) {
    float edge = fwidth(luma);
    float peakMask = smoothstep(0.045, 0.13, edge);
    rgb = mix(rgb, vec3(1.0, 0.16, 0.28), peakMask * 0.85);
  }
  if (u_zebraThreshold <= 1.0) {
    float outLuma = dot(rgb, vec3(0.2126, 0.7152, 0.0722));
    if (outLuma >= u_zebraThreshold) {
      float stripe = step(7.0, mod(gl_FragCoord.x + gl_FragCoord.y, 14.0));
      rgb = mix(vec3(0.08, 0.08, 0.1), vec3(1.0, 0.96, 0.85), stripe);
    }
  }

  outColor = vec4(rgb, src.a);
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

export type MobileWebglSource = HTMLImageElement | HTMLCanvasElement | HTMLVideoElement;

export interface WebglMonitorAssistOptions {
  focusPeaking?: boolean;
  zebra?: boolean;
}

/** Stateful WebGL2 renderer bound to a canvas for zero-latency slider & live-video previews. */
export class MobileWebglRenderer {
  private readonly canvas: HTMLCanvasElement;
  private readonly gl: WebGL2RenderingContext | null;
  private program: WebGLProgram | null = null;
  private imageTex: WebGLTexture | null = null;
  private lutTex: WebGLTexture | null = null;
  private vao: WebGLVertexArrayObject | null = null;
  private uploadedImage: MobileWebglSource | null = null;

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    let gl: WebGL2RenderingContext | null = null;
    try {
      gl = canvas.getContext("webgl2", {
        alpha: false,
        antialias: false,
        depth: false,
        preserveDrawingBuffer: true,
      });
    } catch {
      gl = null;
    }
    this.gl = gl;
    if (gl) {
      this.initPipeline(gl);
    }
  }

  public get isWebglReady(): boolean {
    return this.gl !== null && this.program !== null && this.vao !== null;
  }

  private initPipeline(gl: WebGL2RenderingContext): void {
    const vs = compileShader(gl, gl.VERTEX_SHADER, VERTEX_SHADER_SRC);
    const fs = compileShader(gl, gl.FRAGMENT_SHADER, FRAGMENT_SHADER_SRC);
    if (!vs || !fs) return;
    const program = gl.createProgram();
    if (!program) return;
    gl.attachShader(program, vs);
    gl.attachShader(program, fs);
    gl.linkProgram(program);
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
      gl.deleteProgram(program);
      return;
    }
    this.program = program;

    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    // Full-screen quad (x, y, u, v). Flip v so image top aligns with canvas top.
    const quad = new Float32Array([
      -1, -1, 0, 1,
       1, -1, 1, 1,
      -1,  1, 0, 0,
       1,  1, 1, 0,
    ]);
    gl.bufferData(gl.ARRAY_BUFFER, quad, gl.STATIC_DRAW);

    const posLoc = gl.getAttribLocation(program, "a_position");
    const uvLoc = gl.getAttribLocation(program, "a_texCoord");
    gl.enableVertexAttribArray(posLoc);
    gl.vertexAttribPointer(posLoc, 2, gl.FLOAT, false, 16, 0);
    gl.enableVertexAttribArray(uvLoc);
    gl.vertexAttribPointer(uvLoc, 2, gl.FLOAT, false, 16, 8);
    gl.bindVertexArray(null);
    this.vao = vao;

    this.imageTex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.imageTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);

    this.lutTex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.lutTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  }

  public setSource(source: MobileWebglSource): void {
    this.uploadedImage = source;
    if (!this.gl || !this.imageTex) return;
    const gl = this.gl;
    gl.bindTexture(gl.TEXTURE_2D, this.imageTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, source);
  }

  public render(recipe: MobileColorRecipe, assist?: WebglMonitorAssistOptions): boolean {
    if (!this.uploadedImage) return false;
    if (!this.isWebglReady || !this.gl || !this.program || !this.lutTex || !this.imageTex) {
      return renderFallback2d(this.canvas, this.uploadedImage, recipe);
    }

    const gl = this.gl;
    const lut = buildToneCurveLut(recipe);
    const lutBytes = new Uint8Array(256 * 4);
    for (let i = 0; i < 256; i++) {
      const v = Math.round(clamp(lut[i], 0, 1) * 255);
      lutBytes[i * 4] = v;
      lutBytes[i * 4 + 1] = v;
      lutBytes[i * 4 + 2] = v;
      lutBytes[i * 4 + 3] = 255;
    }

    gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    gl.useProgram(this.program);
    gl.bindVertexArray(this.vao);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.imageTex);
    gl.uniform1i(gl.getUniformLocation(this.program, "u_image"), 0);

    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.lutTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 256, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, lutBytes);
    gl.uniform1i(gl.getUniformLocation(this.program, "u_toneLut"), 1);

    gl.uniform1f(gl.getUniformLocation(this.program, "u_temperature"), recipe.temperature);
    gl.uniform1f(gl.getUniformLocation(this.program, "u_tint"), recipe.tint);
    gl.uniform1f(gl.getUniformLocation(this.program, "u_vibrance"), recipe.vibrance);
    gl.uniform1f(gl.getUniformLocation(this.program, "u_saturation"), recipe.saturation);
    gl.uniform1f(gl.getUniformLocation(this.program, "u_vignette"), recipe.vignette);
    gl.uniform1f(
      gl.getUniformLocation(this.program, "u_focusPeaking"),
      assist?.focusPeaking ? 1.0 : 0.0,
    );
    gl.uniform1f(
      gl.getUniformLocation(this.program, "u_zebraThreshold"),
      assist?.zebra ? 0.95 : 2.0,
    );

    const hslVec = new Float32Array(24);
    HUE_BAND_ORDER.forEach((key, idx) => {
      const band = recipe.hsl[key];
      hslVec[idx * 3] = band.hue;
      hslVec[idx * 3 + 1] = band.saturation;
      hslVec[idx * 3 + 2] = band.lightness;
    });
    gl.uniform3fv(gl.getUniformLocation(this.program, "u_hsl[0]"), hslVec);

    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    gl.bindVertexArray(null);
    return true;
  }

  public dispose(): void {
    if (!this.gl) return;
    const gl = this.gl;
    if (this.imageTex) gl.deleteTexture(this.imageTex);
    if (this.lutTex) gl.deleteTexture(this.lutTex);
    if (this.vao) gl.deleteVertexArray(this.vao);
    if (this.program) gl.deleteProgram(this.program);
    this.imageTex = null;
    this.lutTex = null;
    this.vao = null;
    this.program = null;
    this.uploadedImage = null;
  }
}

/** Graceful 2D Canvas fallback when WebGL2 is unavailable (headless tests / legacy WebViews). */
export function renderFallback2d(
  canvas: HTMLCanvasElement,
  source: MobileWebglSource,
  recipe: MobileColorRecipe,
): boolean {
  const ctx = canvas.getContext("2d");
  if (!ctx) return false;
  const brightness = Math.pow(2, clamp(recipe.exposure, -4, 4) * 0.45);
  const contrast = 1 + clamp(recipe.contrast, -1, 1) * 0.45;
  const saturate = Math.max(0, 1 + recipe.saturation + recipe.vibrance * 0.5);
  ctx.save();
  ctx.filter = `brightness(${brightness.toFixed(3)}) contrast(${contrast.toFixed(3)}) saturate(${saturate.toFixed(3)})`;
  ctx.drawImage(source, 0, 0, canvas.width, canvas.height);
  ctx.restore();
  return true;
}

/** Compute a fast 256-bin RGB + Luma histogram on device for offline preview telemetry. */
export function computeCanvasHistogramRgb(
  canvas: HTMLCanvasElement,
): MobileHistogramRgb | null {
  try {
    const sampleSize = 160;
    const tmp = document.createElement("canvas");
    tmp.width = sampleSize;
    tmp.height = sampleSize;
    const ctx = tmp.getContext("2d");
    if (!ctx) return null;
    ctx.drawImage(canvas, 0, 0, sampleSize, sampleSize);
    const { data } = ctx.getImageData(0, 0, sampleSize, sampleSize);
    const r = new Array<number>(256).fill(0);
    const g = new Array<number>(256).fill(0);
    const b = new Array<number>(256).fill(0);
    const luma = new Array<number>(256).fill(0);
    for (let i = 0; i < data.length; i += 4) {
      const rv = data[i];
      const gv = data[i + 1];
      const bv = data[i + 2];
      r[rv] += 1;
      g[gv] += 1;
      b[bv] += 1;
      const lv = Math.min(255, Math.round(0.2126 * rv + 0.7152 * gv + 0.0722 * bv));
      luma[lv] += 1;
    }
    return { r, g, b, luma, skin_zone: { low: 145, high: 215 } };
  } catch {
    return null;
  }
}

/** Export a high-resolution offline image Blob directly on the phone without network access. */
export async function exportOfflineCanvasBlob(
  source: HTMLImageElement,
  recipe: MobileColorRecipe,
  options?: {
    maxEdge?: number;
    mimeType?: "image/jpeg" | "image/png";
    quality?: number;
  },
): Promise<Blob> {
  const maxEdge = options?.maxEdge ?? 2400;
  const mimeType = options?.mimeType ?? "image/jpeg";
  const quality = options?.quality ?? 0.93;
  const srcW = source.naturalWidth || source.width || 1080;
  const srcH = source.naturalHeight || source.height || 1080;
  const scale = Math.min(1, maxEdge / Math.max(srcW, srcH));

  const offscreen = document.createElement("canvas");
  offscreen.width = Math.max(1, Math.round(srcW * scale));
  offscreen.height = Math.max(1, Math.round(srcH * scale));

  const renderer = new MobileWebglRenderer(offscreen);
  renderer.setSource(source);
  renderer.render(recipe);
  renderer.dispose();

  return await new Promise<Blob>((resolve, reject) => {
    offscreen.toBlob(
      (blob) => {
        if (blob) {
          resolve(blob);
        } else {
          reject(new Error(t("photo.encode")));
        }
      },
      mimeType,
      quality,
    );
  });
}

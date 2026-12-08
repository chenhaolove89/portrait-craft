/**
 * Commercial darkroom color science utilities for real-time viewport inspection:
 * - Accurate sRGB -> CIE XYZ (D65) -> CIE L*a*b* conversion
 * - Highlight / shadow clipping analysis (R/G/B >= 253 red, <= 2 blue)
 */

export interface LabColor {
  l: number;
  a: number;
  b: number;
}

export interface PixelReadout {
  r: number;
  g: number;
  b: number;
  lab: LabColor;
  normX: number;
  normY: number;
}

export interface ClippingStats {
  highlightPixels: number;
  shadowPixels: number;
  totalPixels: number;
}

function srgbChannelToLinear(c8: number): number {
  const c = Math.max(0, Math.min(255, c8)) / 255;
  return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
}

function labF(t: number): number {
  const delta = 6 / 29;
  const threshold = delta * delta * delta;
  return t > threshold ? Math.cbrt(t) : t / (3 * delta * delta) + 4 / 29;
}

/** Convert 8-bit sRGB (0..255) to D65 CIE L*a*b* (L*: 0..100, a* and b*: approx -128..+127). */
export function srgbToLab(r: number, g: number, b: number): LabColor {
  const lr = srgbChannelToLinear(r);
  const lg = srgbChannelToLinear(g);
  const lb = srgbChannelToLinear(b);

  // IEC 61966-2-1 sRGB -> CIE XYZ (D65)
  const x = lr * 0.4124564 + lg * 0.3575761 + lb * 0.1804375;
  const y = lr * 0.2126729 + lg * 0.7151522 + lb * 0.0721750;
  const z = lr * 0.0193339 + lg * 0.1191920 + lb * 0.9503041;

  // D65 reference white
  const fx = labF(x / 0.95047);
  const fy = labF(y / 1.00000);
  const fz = labF(z / 1.08883);

  const l = Math.max(0, Math.min(100, 116 * fy - 16));
  const a = 500 * (fx - fy);
  const bVal = 200 * (fy - fz);
  return {
    l: Math.round(l * 10) / 10,
    a: Math.round(a * 10) / 10,
    b: Math.round(bVal * 10) / 10,
  };
}

/**
 * Populate an overlay RGBA buffer highlighting clipped highlights (>= 253) in soft crimson
 * and crushed shadows (<= 2) in cool cobalt blue. Purely visual; never mutates source pixels.
 */
export function analyzeClippingPixels(
  sourceRgba: Uint8ClampedArray,
  overlayRgba: Uint8ClampedArray,
  highlightThreshold = 253,
  shadowThreshold = 2,
): ClippingStats {
  let highlightPixels = 0;
  let shadowPixels = 0;
  const totalPixels = Math.floor(sourceRgba.length / 4);

  for (let i = 0; i < sourceRgba.length; i += 4) {
    const r = sourceRgba[i];
    const g = sourceRgba[i + 1];
    const b = sourceRgba[i + 2];
    const alpha = sourceRgba[i + 3];
    if (alpha === 0) {
      overlayRgba[i] = 0;
      overlayRgba[i + 1] = 0;
      overlayRgba[i + 2] = 0;
      overlayRgba[i + 3] = 0;
      continue;
    }
    const isHighlight = r >= highlightThreshold || g >= highlightThreshold || b >= highlightThreshold;
    const isShadow = r <= shadowThreshold || g <= shadowThreshold || b <= shadowThreshold;
    if (isHighlight) {
      highlightPixels += 1;
      overlayRgba[i] = 236;
      overlayRgba[i + 1] = 74;
      overlayRgba[i + 2] = 78;
      overlayRgba[i + 3] = 178;
    } else if (isShadow) {
      shadowPixels += 1;
      overlayRgba[i] = 72;
      overlayRgba[i + 1] = 142;
      overlayRgba[i + 2] = 248;
      overlayRgba[i + 3] = 178;
    } else {
      overlayRgba[i] = 0;
      overlayRgba[i + 1] = 0;
      overlayRgba[i + 2] = 0;
      overlayRgba[i + 3] = 0;
    }
  }
  return { highlightPixels, shadowPixels, totalPixels };
}

export function formatSignedLab(val: number): string {
  const fixed = val.toFixed(1);
  return val > 0 ? `+${fixed}` : fixed;
}

export function rgbNormToCss([r, g, b]: [number, number, number]): string {
  const toByte = (v: number) => Math.max(0, Math.min(255, Math.round(v * 255)));
  return `rgb(${toByte(r)}, ${toByte(g)}, ${toByte(b)})`;
}

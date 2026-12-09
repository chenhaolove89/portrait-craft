/**
 * Bidirectional physical Mired-scale conversion between Portrait Craft's normalized
 * temperature slider (`-1..+1`, neutral `0`) and daylight-anchored Kelvin (`2200K..25000K`).
 * Anchored at 5500K daylight so +0.85 ≈ 9500K and -0.65 ≈ 3500K.
 */

const MIRED_REF = 1 / 5500;
const MIRED_WARM = 1 / 9500;
const MIRED_SPAN = MIRED_REF - MIRED_WARM;
const SCALE_AT_WARM = 0.85;

function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}

export function kelvinToRelativeTemp(kelvin: number): number {
  const k = clamp(kelvin, 2000, 50000);
  const norm = (MIRED_REF - 1 / k) / MIRED_SPAN;
  return Math.round(clamp(norm * SCALE_AT_WARM, -0.85, 0.85) * 10000) / 10000;
}

export function relativeTempToKelvin(relativeTemp: number): number {
  const t = clamp(relativeTemp, -1, 1);
  const invK = MIRED_REF - (t / SCALE_AT_WARM) * MIRED_SPAN;
  const rawKelvin = invK > 1 / 25000 ? 1 / invK : 25000;
  const clamped = clamp(rawKelvin, 2200, 25000);
  return Math.round(clamped / 50) * 50;
}

export function formatKelvinLabel(relativeTemp: number): string {
  const k = relativeTempToKelvin(relativeTemp);
  return `${k}K`;
}

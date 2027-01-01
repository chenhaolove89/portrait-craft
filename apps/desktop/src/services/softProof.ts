import { tr } from "../i18n";
export type SoftProofMode = "off" | "srgb" | "display_p3";

export interface SoftProofStats {
  outOfGamutPixels: number;
  totalPixels: number;
  outOfGamutPct: number;
}

export const SOFT_PROOF_LABELS: Record<SoftProofMode, string> = {
  get off() { return tr("softProof.softProofOff"); },
  get srgb() { return tr("softProof.softProofSrgb"); },
  get display_p3() { return tr("softProof.softProofDisplayP3"); },
};

function srgbToLinear(c: number): number {
  return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
}

function linearToSrgb(c: number): number {
  const clamped = c < 0 ? 0 : c > 1 ? 1 : c;
  return clamped <= 0.0031308 ? clamped * 12.92 : 1.055 * (clamped ** (1 / 2.4)) - 0.055;
}

// D65 Display P3 <-> sRGB exact 3x3 linear matrices (aligned with backend core/precision.py)
const P3_TO_SRGB: readonly [number, number, number, number, number, number, number, number, number] = [
  1.2249401, -0.2249402, 0.0,
  -0.0420569, 1.0420571, 0.0,
  -0.0196376, -0.0786361, 1.0982736,
];

const SRGB_TO_P3: readonly [number, number, number, number, number, number, number, number, number] = [
  0.8224621, 0.1775380, 0.0,
  0.0331941, 0.9668058, 0.0,
  0.0170827, 0.0723974, 0.9105199,
];

/**
 * Render ICC soft-proof simulation and/or fluorescent Out-of-Gamut warning onto `out`.
 *
 * - When `mode === "srgb"`, simulates narrow sRGB gamut compression from wide-gamut tones
 *   and highlights vivid crimson/neon pixels that clip or sit on the sRGB gamut hull.
 * - When `mode === "display_p3"`, previews wide Display P3 rendering tone response while
 *   flagging extreme channel saturation near Display P3 clipping bounds when `gamutWarning` is on.
 * - When `mode === "off"` and `gamutWarning` is on, draws only a transparent fluorescent
 *   overlay highlighting out-of-gamut pixels so the underlying image stays untouched.
 */
export function renderSoftProofPixels(
  src: Uint8ClampedArray,
  out: Uint8ClampedArray,
  options: {
    mode: SoftProofMode;
    gamutWarning: boolean;
    warningColor?: [number, number, number];
    warningAlpha?: number;
  },
): SoftProofStats {
  const { mode, gamutWarning } = options;
  const [warnR, warnG, warnB] = options.warningColor ?? [10, 246, 214];
  const warnAlpha = Math.max(0.2, Math.min(1, options.warningAlpha ?? 0.78));
  const totalPixels = Math.floor(src.length / 4);
  let outOfGamutPixels = 0;

  if (mode === "off" && !gamutWarning) {
    out.fill(0);
    return { outOfGamutPixels: 0, totalPixels, outOfGamutPct: 0 };
  }

  for (let i = 0; i < src.length; i += 4) {
    const r8 = src[i];
    const g8 = src[i + 1];
    const b8 = src[i + 2];
    const r = r8 / 255;
    const g = g8 / 255;
    const b = b8 / 255;

    const cmax = r > g ? (r > b ? r : b) : (g > b ? g : b);
    const cmin = r < g ? (r < b ? r : b) : (g < b ? g : b);
    const chroma = cmax - cmin;
    const sat = cmax > 1e-4 ? chroma / cmax : 0;

    // Interpret high-chroma wide-gamut tones against target gamut boundaries.
    const lr = srgbToLinear(r);
    const lg = srgbToLinear(g);
    const lb = srgbToLinear(b);

    let proofR = r;
    let proofG = g;
    let proofB = b;
    let isOutOfGamut = false;

    if (mode === "srgb" || mode === "off") {
      // Evaluate Display-P3 -> sRGB gamut excursion alongside sRGB gamut hull stress.
      const sr = P3_TO_SRGB[0] * lr + P3_TO_SRGB[1] * lg + P3_TO_SRGB[2] * lb;
      const sg = P3_TO_SRGB[3] * lr + P3_TO_SRGB[4] * lg + P3_TO_SRGB[5] * lb;
      const sb = P3_TO_SRGB[6] * lr + P3_TO_SRGB[7] * lg + P3_TO_SRGB[8] * lb;

      const exceedsP3ToSrgb =
        sr < -0.015 || sg < -0.015 || sb < -0.015 ||
        sr > 1.015 || sg > 1.015 || sb > 1.015;
      const onSrgbHull = chroma >= 0.72 && sat >= 0.84 && cmax >= 0.78;
      isOutOfGamut = exceedsP3ToSrgb || onSrgbHull;

      if (mode === "srgb") {
        // Soft-proof sRGB gamut roll-off: compress wide P3 excursion back into sRGB paper/web gamut.
        const cr = sr < 0 ? 0 : sr > 1 ? 1 : sr;
        const cg = sg < 0 ? 0 : sg > 1 ? 1 : sg;
        const cb = sb < 0 ? 0 : sb > 1 ? 1 : sb;
        const backR = SRGB_TO_P3[0] * cr + SRGB_TO_P3[1] * cg + SRGB_TO_P3[2] * cb;
        const backG = SRGB_TO_P3[3] * cr + SRGB_TO_P3[4] * cg + SRGB_TO_P3[5] * cb;
        const backB = SRGB_TO_P3[6] * cr + SRGB_TO_P3[7] * cg + SRGB_TO_P3[8] * cb;
        // Blend perceptual sRGB proof simulation (subtle gamut compression & white-point roll-off).
        const simR = linearToSrgb(backR);
        const simG = linearToSrgb(backG);
        const simB = linearToSrgb(backB);
        proofR = r * 0.25 + simR * 0.75;
        proofG = g * 0.25 + simG * 0.75;
        proofB = b * 0.25 + simB * 0.75;
      }
    } else if (mode === "display_p3") {
      // Display P3 proof simulation: wider gamut capacity, flag only extreme near-clipping chroma.
      const pr = SRGB_TO_P3[0] * lr + SRGB_TO_P3[1] * lg + SRGB_TO_P3[2] * lb;
      const pg = SRGB_TO_P3[3] * lr + SRGB_TO_P3[4] * lg + SRGB_TO_P3[5] * lb;
      const pb = SRGB_TO_P3[6] * lr + SRGB_TO_P3[7] * lg + SRGB_TO_P3[8] * lb;
      proofR = linearToSrgb(pr * 0.35 + lr * 0.65);
      proofG = linearToSrgb(pg * 0.35 + lg * 0.65);
      proofB = linearToSrgb(pb * 0.35 + lb * 0.65);
      isOutOfGamut = chroma >= 0.88 && sat >= 0.94 && cmax >= 0.94;
    }

    if (isOutOfGamut) {
      outOfGamutPixels += 1;
    }

    if (mode === "off") {
      if (gamutWarning && isOutOfGamut) {
        out[i] = warnR;
        out[i + 1] = warnG;
        out[i + 2] = warnB;
        out[i + 3] = Math.round(warnAlpha * 255);
      } else {
        out[i] = 0;
        out[i + 1] = 0;
        out[i + 2] = 0;
        out[i + 3] = 0;
      }
    } else {
      let fr = Math.round(proofR * 255);
      let fg = Math.round(proofG * 255);
      let fb = Math.round(proofB * 255);
      if (gamutWarning && isOutOfGamut) {
        fr = Math.round(fr * (1 - warnAlpha) + warnR * warnAlpha);
        fg = Math.round(fg * (1 - warnAlpha) + warnG * warnAlpha);
        fb = Math.round(fb * (1 - warnAlpha) + warnB * warnAlpha);
      }
      out[i] = fr;
      out[i + 1] = fg;
      out[i + 2] = fb;
      out[i + 3] = 255;
    }
  }

  return {
    outOfGamutPixels,
    totalPixels,
    outOfGamutPct: totalPixels > 0 ? Math.round((outOfGamutPixels / totalPixels) * 1000) / 10 : 0,
  };
}

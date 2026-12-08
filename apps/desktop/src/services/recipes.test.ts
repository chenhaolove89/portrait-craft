import { describe, expect, it } from "vitest";
import type { EditSettings, WorkbenchRecipe } from "../types/api";
import { clearFaceStrengthField, clearFaceStrengths, normalizeRecipe, setFaceStrength } from "./recipes";
import { withoutManualEdits } from "./manualRepair";
import { makeRecipe } from "./testFixtures";

describe("per-person recipes", () => {
  it("updates only the selected face and keeps a deterministic face order", () => {
    const original = makeRecipe();
    const withSecondFace = setFaceStrength(original, 2, "dodge_burn", 0.7);
    const withBothFaces = setFaceStrength(withSecondFace, 0, "skin_smoothing", 0.12);

    expect(withBothFaces.face_edits.map((edit) => edit.face_index)).toEqual([0, 2]);
    expect(withBothFaces.face_edits[0].overrides).toEqual({ skin_smoothing: 0.12 });
    expect(withBothFaces.face_edits[1].overrides).toEqual({ dodge_burn: 0.7 });
    expect(withBothFaces.strength_overrides).toEqual(original.strength_overrides);
    expect(original.face_edits).toEqual([]);
  });

  it("migrates legacy export settings and preserves a 16-bit TIFF recipe", () => {
    const legacy: Partial<WorkbenchRecipe> = makeRecipe();
    delete legacy.export_bit_depth;
    delete legacy.tiff_compression;
    const migrated = normalizeRecipe(legacy as WorkbenchRecipe);
    expect(migrated.export_bit_depth).toBe(8);
    expect(migrated.tiff_compression).toBe("none");

    const archival = normalizeRecipe({
      ...makeRecipe(),
      export_format: "tiff",
      export_bit_depth: 16,
      tiff_compression: "deflate",
    });
    expect(archival.export_format).toBe("tiff");
    expect(archival.export_bit_depth).toBe(16);
    expect(archival.tiff_compression).toBe("deflate");
  });

  it("migrates legacy recipes without enabling semantic edits", () => {
    const adjustments: Partial<EditSettings> = { ...makeRecipe().adjustments };
    delete adjustments.background_blur;
    delete adjustments.clothing;
    delete adjustments.facial_details;
    delete adjustments.lut;
    const migrated = normalizeRecipe({
      ...makeRecipe(), adjustments: adjustments as EditSettings,
    });
    expect(migrated.adjustments.background_blur).toBe(0);
    expect(migrated.adjustments.lut).toBeNull();
    expect(migrated.adjustments.facial_details).toEqual(makeRecipe().adjustments.facial_details);
    expect(Object.values(migrated.adjustments.facial_details).every(({ enabled }) => !enabled)).toBe(true);
    expect(migrated.adjustments.clothing).toEqual(makeRecipe().adjustments.clothing);
    expect(migrated.adjustments.clothing).not.toBe(migrated.adjustments.color);
    migrated.adjustments.clothing.exposure = 0.5;
    expect(migrated.adjustments.color.exposure).toBe(0);
  });

  it("preserves saved detail settings and per-person edits", () => {
    const saved = setFaceStrength(makeRecipe(), 0, "teeth_whitening", 0);
    saved.adjustments.facial_details.teeth_whitening = { enabled: true, strength: 0.24 };
    const migrated = normalizeRecipe(saved);
    expect(migrated.adjustments.facial_details.teeth_whitening).toEqual({ enabled: true, strength: 0.24 });
    expect(migrated.face_edits[0].overrides).toEqual({ teeth_whitening: 0 });
  });

  it("retains other local controls and can restore a person to global settings", () => {
    let recipe = setFaceStrength(makeRecipe(), 1, "under_eye_cleanup", 0.5);
    recipe = setFaceStrength(recipe, 1, "blemish_removal", 0.1);
    expect(recipe.face_edits[0].overrides).toEqual({
      under_eye_cleanup: 0.5,
      blemish_removal: 0.1,
    });

    recipe = clearFaceStrengths(recipe, 1);
    expect(recipe.face_edits).toEqual([]);
  });

  it("migrates legacy recipes without specialized portrait sliders to zero and preserves per-face overrides", () => {
    const legacy = makeRecipe();
    const rawStrengths = { ...legacy.strength_overrides } as Record<string, unknown>;
    delete rawStrengths.shine_removal;
    delete rawStrengths.eye_bag_removal;
    delete rawStrengths.nasolabial_fold;
    const migrated = normalizeRecipe({
      ...legacy,
      strength_overrides: rawStrengths as unknown as WorkbenchRecipe["strength_overrides"],
    });
    expect(migrated.strength_overrides.shine_removal).toBe(0);
    expect(migrated.strength_overrides.eye_bag_removal).toBe(0);
    expect(migrated.strength_overrides.nasolabial_fold).toBe(0);

    const perFace = setFaceStrength(migrated, 0, "eye_bag_removal", 0.6);
    expect(perFace.face_edits[0].overrides.eye_bag_removal).toBe(0.6);
  });

  it("clears a single face strength override and drops empty face entries", () => {
    let recipe = setFaceStrength(makeRecipe(), 0, "skin_whitening", 0.72);
    recipe = setFaceStrength(recipe, 0, "eye_bag_removal", 0.35);
    const trimmed = clearFaceStrengthField(recipe, 0, "skin_whitening");
    expect(trimmed.face_edits[0].overrides).toEqual({ eye_bag_removal: 0.35 });
    const emptied = clearFaceStrengthField(trimmed, 0, "eye_bag_removal");
    expect(emptied.face_edits).toEqual([]);
  });

  it("migrates new underarm, clothing dewrinkle, and outer flyaway settings cleanly", () => {
    const legacy = makeRecipe();
    const rawStrengths = { ...legacy.strength_overrides } as Record<string, unknown>;
    delete rawStrengths.underarm_cleanup;
    delete rawStrengths.clothing_dewrinkle;
    const rawDetails = { ...legacy.adjustments.facial_details } as Record<string, unknown>;
    delete rawDetails.outer_flyaway_removal;

    const migrated = normalizeRecipe({
      ...legacy,
      strength_overrides: rawStrengths as unknown as WorkbenchRecipe["strength_overrides"],
      adjustments: {
        ...legacy.adjustments,
        facial_details: rawDetails as unknown as WorkbenchRecipe["adjustments"]["facial_details"],
      },
    });
    expect(migrated.strength_overrides.underarm_cleanup).toBe(0);
    expect(migrated.strength_overrides.clothing_dewrinkle).toBe(0);
    expect(migrated.adjustments.facial_details.outer_flyaway_removal).toEqual({ enabled: false, strength: 0.16 });
  });

  it("normalizes P0 curve channels, dehaze/vignette, framing fields, and strips manual liquify from presets", () => {
    const legacy = makeRecipe();
    const migrated = normalizeRecipe({
      ...legacy,
      adjustments: {
        ...legacy.adjustments,
        dehaze: 35,
        vignette_amount: -40,
        liquify_strokes: [{ mode: "push", radius: 0.08, strength: 0.5, points: [[0.4, 0.5], [0.45, 0.5]] }],
        liquify_freeze_strokes: [{ mode: "paint", size: 0.1, feather: 0.4, flow: 0.9, points: [[0.2, 0.2]] }],
      },
    });
    expect(migrated.adjustments.color.curve_red).toEqual([0, 0.25, 0.5, 0.75, 1]);
    expect(migrated.adjustments.vignette_midpoint).toBe(50);
    expect(migrated.adjustments.framing.flip_vertical).toBe(false);
    expect(migrated.adjustments.liquify_strokes).toHaveLength(1);

    const cleanForPreset = withoutManualEdits(migrated.adjustments);
    expect(cleanForPreset.liquify_strokes).toEqual([]);
    expect(cleanForPreset.liquify_freeze_strokes).toEqual([]);
  });
});

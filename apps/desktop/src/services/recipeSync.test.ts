import { describe, expect, it } from "vitest";
import { buildDeliveryPlan } from "./delivery";
import { changePhotoSelection } from "./photoSelection";
import { syncRecipeFields } from "./recipeSync";
import { makeRecipe } from "./testFixtures";
import { parseWorkspace } from "./workspace";
import { appendHistory, createHistory, syncPhotoHistories, undoPhotoSync } from "./useEditHistory";

const now = "2026-12-07T10:00:00.000Z";
const paths = ["first", "second", "third", "fourth"];

describe("group retouching", () => {
  it("uses the current photo as the source while selecting visible ranges and individual targets", () => {
    const range = changePhotoSelection(null, "first", "third", paths,
      { shiftKey: true, ctrlKey: false, metaKey: false });
    expect(range?.paths).toEqual(["first", "second", "third"]);
    const added = changePhotoSelection(range, "first", "fourth", paths,
      { shiftKey: false, ctrlKey: true, metaKey: false });
    expect(added?.paths).toEqual(paths);
    const removed = changePhotoSelection(added, "first", "second", paths,
      { shiftKey: false, ctrlKey: false, metaKey: true });
    expect(removed?.paths).toEqual(["first", "third", "fourth"]);
    expect(changePhotoSelection(removed, "first", "missing", paths,
      { shiftKey: false, ctrlKey: true, metaKey: false })).toBe(removed);
  });

  it("syncs only selected parameters to existing and untouched photos and reverses the batch", () => {
    const baseline = makeRecipe();
    const source = makeRecipe(0.7);
    source.adjustments.color.contrast = 0.6;
    source.strength_overrides.warmth_shift = 0.45;
    source.strength_overrides.shadow_lift = 0.5;
    source.strength_overrides.neutral_gray = 0.35;
    source.strength_overrides.body_skin_tone = 0.68;
    source.adjustments.repairs.push({
      kind: "heal", size: 0.02, feather: 0.2, flow: 0.8, points: [[0.35, 0.26]],
    });
    const target = makeRecipe(-0.15);
    target.adjustments.color.contrast = -0.3;
    target.adjustments.framing.rotation = 90;
    target.face_edits = [{ face_index: 0, overrides: { blemish_removal: 0.8 } }];
    target.adjustments.repairs.push({
      kind: "clone", size: 0.03, feather: 0.3, flow: 0.8, source: [0.2, 0.3], points: [[0.4, 0.6]],
    });
    target.adjustments.mask_corrections.skin.push({
      mode: "erase", size: 0.03, feather: 0.3, flow: 0.9, points: [[0.45, 0.66]],
    });
    const original = { first: createHistory(source, now), second: createHistory(target, now) };
    const { histories, batch } = syncPhotoHistories(original, {
      sourcePath: "first", sourceRecipe: source,
      targets: ["first", "second", "third", "second"],
      fields: ["exposure", "skin"], defaultRecipe: baseline,
    }, now);
    expect(batch?.entries.map((entry) => entry.path)).toEqual(["second", "third"]);
    expect(histories.first).toBe(original.first);
    const selected = histories.second.entries[histories.second.index].recipe;
    const previouslyUntouched = histories.third.entries[histories.third.index].recipe;
    expect(selected.adjustments.color.exposure).toBe(0.7);
    expect(selected.adjustments.color.contrast).toBe(-0.3);
    expect(selected.strength_overrides.warmth_shift).toBe(0.45);
    expect(selected.strength_overrides.body_skin_tone).toBe(0.68);
    expect(selected.strength_overrides.neutral_gray).toBe(0);
    expect(selected.adjustments.repairs).toEqual(target.adjustments.repairs);
    expect(selected.adjustments.mask_corrections).toEqual(target.adjustments.mask_corrections);
    expect(selected.face_edits).toEqual(target.face_edits);
    expect(selected.adjustments.framing.rotation).toBe(90);
    expect(previouslyUntouched.adjustments).toEqual({
      ...baseline.adjustments, color: { ...baseline.adjustments.color, exposure: 0.7 },
    });
    expect(previouslyUntouched.strength_overrides.shadow_lift).toBe(0.5);

    const editedAfterSync = structuredClone(selected);
    editedAfterSync.adjustments.color.exposure = 0.35;
    editedAfterSync.adjustments.color.contrast = -0.45;
    const withLaterChanges = { ...histories, second: appendHistory(histories.second, editedAfterSync, "Later edits", now) };
    const undo = undoPhotoSync(withLaterChanges, batch!, now);
    expect(undo.reverted).toBe(2);
    const restored = undo.histories.second.entries[undo.histories.second.index].recipe;
    expect(restored.adjustments.color.exposure).toBe(0.35);
    expect(restored.adjustments.color.contrast).toBe(-0.45);
    expect(restored.strength_overrides.warmth_shift).toBe(target.strength_overrides.warmth_shift);
    expect(restored.strength_overrides.body_skin_tone).toBe(0);
    expect(restored.adjustments.repairs).toEqual(target.adjustments.repairs);
    expect(undo.histories.third.entries[undo.histories.third.index].recipe).toEqual(baseline);
  });

  it("delivers the exact manual selection, including an explicitly chosen photo with a reject flag", () => {
    const photos = paths.map((path) => ({ path, filename: path, is_raw: false }));
    const saved = makeRecipe(0.7);
    const histories = { second: createHistory(saved, now) };
    const culling = {
      first: { rating: 5 as const, flag: "keep" as const, updated_at: now },
      second: { rating: 0 as const, flag: "reject" as const, updated_at: now },
    };
    const plan = buildDeliveryPlan(photos, culling, histories, makeRecipe(),
      "selected", new Set(["second", "third", "not-in-project"]));
    expect(plan.items.map((item) => item.input_path)).toEqual(["second", "third"]);
    expect(plan.items[0].recipe.adjustments.color.exposure).toBe(0.7);
    expect(plan.items[0].flag).toBe("reject");
    expect(plan.savedRecipes).toBe(1);
    expect(plan.defaultRecipes).toBe(1);
  });

  it("syncs specialized portrait retouch sliders (shine, eye bag, nasolabial, neutral gray) under portrait", () => {
    const baseline = makeRecipe();
    const source = makeRecipe();
    source.strength_overrides.shine_removal = 0.55;
    source.strength_overrides.eye_bag_removal = 0.45;
    source.strength_overrides.nasolabial_fold = 0.4;
    source.strength_overrides.neutral_gray = 0.3;
    const original = { first: createHistory(source, now), second: createHistory(baseline, now) };
    const { histories } = syncPhotoHistories(original, {
      sourcePath: "first",
      sourceRecipe: source,
      targets: ["second"],
      fields: ["portrait"],
      defaultRecipe: baseline,
    }, now);
    const synced = histories.second.entries[histories.second.index].recipe.strength_overrides;
    expect(synced.shine_removal).toBe(0.55);
    expect(synced.eye_bag_removal).toBe(0.45);
    expect(synced.nasolabial_fold).toBe(0.4);
    expect(synced.neutral_gray).toBe(0.3);
  });

  it("syncs commercial 5-category presets, color_match, and facial details selectively", () => {
    const baseline = makeRecipe();
    const source = makeRecipe(0.35);
    source.preset = "commercial_portrait";
    source.strength_overrides.skin_whitening = 0.6;
    source.strength_overrides.jaw_slim = 0.25;
    source.strength_overrides.allow_face_reshape = true;
    source.adjustments.facial_details.flyaway_removal = { enabled: true, strength: 0.55 };
    source.color_match = {
      reference_path: "D:/refs/film.jpg",
      strength: 0.8,
      histogram_match: false,
      protect_skin: true,
      region_match: false,
      method: "reinhard",
    };

    const original = { first: createHistory(source, now), second: createHistory(baseline, now) };
    const { histories } = syncPhotoHistories(original, {
      sourcePath: "first",
      sourceRecipe: source,
      targets: ["second"],
      fields: ["presetBase", "skinAndWhitening", "wrinklesAndDetails", "colorAndRegions"],
      defaultRecipe: baseline,
    }, now);

    const synced = histories.second.entries[histories.second.index].recipe;
    expect(synced.preset).toBe("commercial_portrait");
    expect(synced.strength_overrides.skin_whitening).toBe(0.6);
    expect(synced.adjustments.facial_details.flyaway_removal).toEqual({ enabled: true, strength: 0.55 });
    expect(synced.color_match?.reference_path).toBe("D:/refs/film.jpg");
    expect(synced.strength_overrides.jaw_slim).toBe(0);
    expect(synced.strength_overrides.allow_face_reshape).toBe(false);
  });

  it("reconciles child-safe reshape and strength limits when syncing presetBase without reshape", () => {
    const childSafeSource = makeRecipe(0.2);
    childSafeSource.preset = "child_safe";
    childSafeSource.strength_overrides.skin_smoothing = 0.08;
    childSafeSource.strength_overrides.skin_whitening = 0.0;

    const adultTarget = makeRecipe(-0.1);
    adultTarget.preset = "commercial_portrait";
    adultTarget.strength_overrides.allow_liquify = true;
    adultTarget.strength_overrides.allow_face_reshape = true;
    adultTarget.strength_overrides.allow_body_reshape = true;
    adultTarget.strength_overrides.skin_smoothing = 0.65;
    adultTarget.strength_overrides.fine_wrinkle_removal = 0.9;
    adultTarget.strength_overrides.smile_line_sculpt = 0.84;
    adultTarget.strength_overrides.skin_whitening = 0.74;
    adultTarget.strength_overrides.jaw_slim = 0.46;
    adultTarget.face_edits = [{
      face_index: 0,
      overrides: {
        skin_smoothing: 0.7,
        fine_wrinkle_removal: 0.85,
        smile_line_sculpt: 0.6,
        skin_whitening: 0.8,
        jaw_slim: 0.35,
      },
    }];

    const original = { first: createHistory(childSafeSource, now), second: createHistory(adultTarget, now) };
    const { histories, batch } = syncPhotoHistories(original, {
      sourcePath: "first",
      sourceRecipe: childSafeSource,
      targets: ["second"],
      fields: ["presetBase"],
      defaultRecipe: makeRecipe(),
    }, now);

    const synced = histories.second.entries[histories.second.index].recipe;
    expect(synced.preset).toBe("child_safe");
    expect(synced.strength_overrides.allow_liquify).toBe(false);
    expect(synced.strength_overrides.allow_face_reshape).toBe(false);
    expect(synced.strength_overrides.allow_body_reshape).toBe(false);
    expect(synced.strength_overrides.skin_smoothing).toBe(0.35);
    expect(synced.strength_overrides.fine_wrinkle_removal).toBe(0.45);
    expect(synced.strength_overrides.smile_line_sculpt).toBe(0.45);
    expect(synced.strength_overrides.skin_whitening).toBe(0.25);
    expect(synced.strength_overrides.jaw_slim).toBe(0);
    expect(synced.face_edits[0].overrides).toEqual({
      skin_smoothing: 0.35,
      fine_wrinkle_removal: 0.45,
      smile_line_sculpt: 0.45,
      skin_whitening: 0.25,
      jaw_slim: 0,
    });
    expect(synced.adjustments.color.exposure).toBe(-0.1);

    const undo = undoPhotoSync(histories, batch!, now);
    const reverted = undo.histories.second.entries[undo.histories.second.index].recipe;
    expect(reverted.preset).toBe("commercial_portrait");
    expect(reverted.strength_overrides.allow_face_reshape).toBe(true);
    expect(reverted.strength_overrides.skin_whitening).toBe(0.74);
    expect(reverted.strength_overrides.jaw_slim).toBe(0.46);

    // Syncing excessive adult skin/reshape controls onto an already child-safe photo also clamps safely.
    const fromAdult = syncRecipeFields(childSafeSource, adultTarget, ["skinAndWhitening", "wrinklesAndDetails", "reshape"]);
    expect(fromAdult.preset).toBe("child_safe");
    expect(fromAdult.strength_overrides.allow_face_reshape).toBe(false);
    expect(fromAdult.strength_overrides.allow_body_reshape).toBe(false);
    expect(fromAdult.strength_overrides.allow_liquify).toBe(false);
    expect(fromAdult.strength_overrides.skin_smoothing).toBe(0.35);
    expect(fromAdult.strength_overrides.fine_wrinkle_removal).toBe(0.45);
    expect(fromAdult.strength_overrides.smile_line_sculpt).toBe(0.45);
    expect(fromAdult.strength_overrides.skin_whitening).toBe(0.25);

    // After syncing child-safe presetBase onto an adult photo, make an unrelated edit
    // (exposure) AND modify one face override manually, then selectively undo batch sync:
    // untouched clamped fields (allow_face_reshape, skin_whitening, smile_line_sculpt,
    // untouched face_edits overrides) must be restored while the later manual edit stays intact.
    const postSyncEdit = structuredClone(synced);
    postSyncEdit.adjustments.color.exposure = 0.65;
    postSyncEdit.face_edits[0].overrides.skin_smoothing = 0.12;
    const withPostEdit = {
      ...histories,
      second: appendHistory(histories.second, postSyncEdit, "Later edits", now),
    };
    const selectiveUndo = undoPhotoSync(withPostEdit, batch!, now);
    const selectivelyRestored = selectiveUndo.histories.second.entries[selectiveUndo.histories.second.index].recipe;
    expect(selectivelyRestored.preset).toBe("commercial_portrait");
    expect(selectivelyRestored.adjustments.color.exposure).toBe(0.65);
    expect(selectivelyRestored.strength_overrides.allow_liquify).toBe(true);
    expect(selectivelyRestored.strength_overrides.allow_face_reshape).toBe(true);
    expect(selectivelyRestored.strength_overrides.allow_body_reshape).toBe(true);
    expect(selectivelyRestored.strength_overrides.skin_smoothing).toBe(0.65);
    expect(selectivelyRestored.strength_overrides.fine_wrinkle_removal).toBe(0.9);
    expect(selectivelyRestored.strength_overrides.smile_line_sculpt).toBe(0.84);
    expect(selectivelyRestored.strength_overrides.skin_whitening).toBe(0.74);
    expect(selectivelyRestored.strength_overrides.jaw_slim).toBe(0.46);
    expect(selectivelyRestored.face_edits[0].overrides).toEqual({
      skin_smoothing: 0.12,
      fine_wrinkle_removal: 0.85,
      smile_line_sculpt: 0.6,
      skin_whitening: 0.8,
      jaw_slim: 0.35,
    });

    // Regular portrait presets (e.g. natural_portrait) do not clamp whitening to 0.25.
    const regularTarget = makeRecipe(0);
    regularTarget.preset = "natural_portrait";
    const syncedRegular = syncRecipeFields(regularTarget, adultTarget, ["skinAndWhitening"]);
    expect(syncedRegular.strength_overrides.skin_whitening).toBe(0.74);
  });

  it("limits identity matches to selected fields, merges existing work and preserves subsequent edits", () => {
    const source = makeRecipe(0.4);
    const target = makeRecipe(-0.3);
    source.face_edits = [
      { face_index: 0, overrides: { skin_whitening: 0.3, blemish_removal: 0, jaw_slim: 0.6 } },
    ];
    target.face_edits = [
      { face_index: 0, overrides: { skin_smoothing: 0.35 } },
      { face_index: 1, overrides: { eye_bag_removal: 0.6, blemish_removal: 0.5, jaw_slim: 0.2 } },
    ];
    const person = (face_index: number, person_id: string) => ({
      face_index, person_id, person_label: person_id, similarity: 1, l_med: 70, ita_deg: 55, box: null,
    });
    const first = [person(0, "A")];
    const second = [person(0, "B"), person(1, "A")];
    const opts = { matchFaceByIdentity: true, sourceFaceIdentities: first, targetFaceIdentities: second };
    const color = syncRecipeFields(target, source, ["colorAndRegions"], undefined, opts);
    expect(color.adjustments.color.exposure).toBe(0.4);
    expect(color.face_edits).toEqual(target.face_edits);
    expect(syncRecipeFields(target, source, ["wrinklesAndDetails"], undefined, opts)).toBe(target);
    const onlyFaces = syncRecipeFields(target, source, [], undefined, opts);
    expect(onlyFaces.face_edits[1].overrides).toEqual({
      eye_bag_removal: 0.6, blemish_removal: 0, skin_whitening: 0.3, jaw_slim: 0.6,
    });
    expect(onlyFaces.adjustments.color.exposure).toBe(-0.3);
    const { histories, batch } = syncPhotoHistories(
      { first: createHistory(source, now), second: createHistory(target, now) },
      { sourcePath: "first", sourceRecipe: source, targets: ["second"], fields: ["skinAndWhitening"],
        defaultRecipe: makeRecipe(), matchFaceByIdentity: true, identityByPath: { first, second } },
      now,
    );
    const active = histories.second.entries[histories.second.index].recipe;
    expect(active.face_edits).toEqual([
      target.face_edits[0],
      { face_index: 1, overrides: { eye_bag_removal: 0.6, jaw_slim: 0.2, skin_whitening: 0.3, blemish_removal: 0 } },
    ]);
    expect(syncRecipeFields(active, source, ["skinAndWhitening"], undefined, opts)).toBe(active);
    const later = structuredClone(active);
    later.face_edits[1].overrides.skin_whitening = 0.21;
    const undone = undoPhotoSync({
      ...histories, second: appendHistory(histories.second, later, "manual", now),
    }, JSON.parse(JSON.stringify(batch)), now);
    const restored = undone.histories.second;
    expect(restored.entries[restored.index].recipe.face_edits[1].overrides).toEqual({
      ...target.face_edits[1].overrides, skin_whitening: 0.21,
    });
    expect(histories.first.entries[0].recipe).toEqual(source);
    expect(histories.second.entries[0].recipe).toEqual(target);
  });

  it("keeps unmatched photos out of the sync history after reopening and undoing an identity-only sync", () => {
    const source = makeRecipe();
    source.face_edits = [{ face_index: 0, overrides: { skin_whitening: 0.3 } }];
    const a = { face_index: 0, person_id: "A", person_label: "A", similarity: 1, l_med: 70, ita_deg: 55, box: null };
    const { histories, batch } = syncPhotoHistories({ first: createHistory(source, now) }, {
      sourcePath: "first", sourceRecipe: source, targets: ["second", "third", "fourth"],
      fields: [], defaultRecipe: makeRecipe(), matchFaceByIdentity: true,
      identityByPath: { first: [a], second: [a], third: [], fourth: [{ ...a, person_id: "B" }] },
    }, now);
    const reopened = parseWorkspace(JSON.parse(JSON.stringify({
      version: 1, active_recipe: source, histories, last_sync: batch,
    })))!;
    const photos = paths.map((path) => ({ path, filename: path, is_raw: false }));
    const edited = buildDeliveryPlan(photos, {}, reopened.histories, makeRecipe(), "edited");
    expect(edited.items.map((item) => item.input_path)).toEqual(["second"]);
    expect(edited.items[0].recipe.face_edits).toEqual(source.face_edits);
    expect(reopened.last_sync?.entries.map((entry) => entry.path)).toEqual(["second"]);
    expect(reopened.histories.third).toBeUndefined();
    expect(reopened.histories.fourth).toBeUndefined();
    const undo = undoPhotoSync(reopened.histories, reopened.last_sync!, now);
    expect(undo.reverted).toBe(1);
    expect(buildDeliveryPlan(photos, {}, undo.histories, makeRecipe(), "edited").items).toEqual([]);
  });

  it("does not apply face edits to absent or ambiguous identities", () => {
    const source = makeRecipe();
    const target = makeRecipe();
    source.face_edits = [{ face_index: 0, overrides: { skin_whitening: 0.3 } }];
    const a = { face_index: 0, person_id: "A" };
    const b = { face_index: 1, person_id: "B" };
    for (const [src, dst] of [
      [[a], [b]], [[a], [a, { ...a, face_index: 1 }]],
      [[a, { ...a, face_index: 1 }], [a]], [[a], [a, { ...b, face_index: 0 }]],
    ]) {
      expect(syncRecipeFields(target, source, [], undefined, {
        matchFaceByIdentity: true, sourceFaceIdentities: src, targetFaceIdentities: dst,
      })).toBe(target);
    }
  });

  it("remaps per-face edits by person_id when photo subjects swap left-right positions and undoes cleanly", () => {
    const baseline = makeRecipe();
    const source = makeRecipe(0.2);
    source.preset = "commercial_portrait";
    source.strength_overrides.underarm_cleanup = 0.52;
    source.strength_overrides.clothing_dewrinkle = 0.38;
    source.adjustments.facial_details.outer_flyaway_removal = { enabled: true, strength: 0.62 };
    source.face_edits = [
      { face_index: 0, overrides: { skin_whitening: 0.8, jaw_slim: 0.4 } },
      { face_index: 1, overrides: { skin_whitening: 0.25 } },
    ];
    const target = makeRecipe(-0.1);
    target.preset = "commercial_portrait";

    const original = { first: createHistory(source, now), second: createHistory(target, now) };
    const { histories, batch } = syncPhotoHistories(original, {
      sourcePath: "first",
      sourceRecipe: source,
      targets: ["second"],
      fields: ["wrinklesAndDetails", "skinAndWhitening", "reshape"],
      defaultRecipe: baseline,
      matchFaceByIdentity: true,
      identityByPath: {
        first: [
          { face_index: 0, person_id: "person_a", person_label: "人物 A", similarity: 1, l_med: 72, ita_deg: 55, box: null },
          { face_index: 1, person_id: "person_b", person_label: "人物 B", similarity: 1, l_med: 64, ita_deg: 38, box: null },
        ],
        second: [
          // Swapped: person_b is now left (0), person_a is now right (1)
          { face_index: 0, person_id: "person_b", person_label: "人物 B", similarity: 0.94, l_med: 63, ita_deg: 37, box: null },
          { face_index: 1, person_id: "person_a", person_label: "人物 A", similarity: 0.95, l_med: 71, ita_deg: 54, box: null },
        ],
      },
    }, now);

    const synced = histories.second.entries[histories.second.index].recipe;
    expect(synced.strength_overrides.underarm_cleanup).toBe(0.52);
    expect(synced.strength_overrides.clothing_dewrinkle).toBe(0.38);
    expect(synced.adjustments.facial_details.outer_flyaway_removal).toEqual({ enabled: true, strength: 0.62 });
    expect(synced.face_edits).toEqual([
      { face_index: 0, overrides: { skin_whitening: 0.25 } },
      { face_index: 1, overrides: { skin_whitening: 0.8, jaw_slim: 0.4 } },
    ]);

    const undo = undoPhotoSync(histories, batch!, now);
    expect(undo.reverted).toBe(1);
    expect(undo.histories.second.entries[undo.histories.second.index].recipe.face_edits).toEqual([]);
  });

  it("syncs adjustments.ai_skin in skinAndWhitening/skin/portrait, clears under child_safe, and restores on selective undo", () => {
    const source = makeRecipe(0.1);
    source.preset = "commercial_portrait";
    source.adjustments.ai_skin = 55;

    const target = makeRecipe(0);
    target.preset = "commercial_portrait";

    // skinAndWhitening (including Ctrl+Shift+C/V full category paste) syncs ai_skin
    const syncedSkinGroup = syncRecipeFields(target, source, ["skinAndWhitening"]);
    expect(syncedSkinGroup.adjustments.ai_skin).toBe(55);

    const syncedLegacySkin = syncRecipeFields(target, source, ["skin"]);
    expect(syncedLegacySkin.adjustments.ai_skin).toBe(55);

    const syncedPortrait = syncRecipeFields(target, source, ["portrait"]);
    expect(syncedPortrait.adjustments.ai_skin).toBe(55);

    // Syncing a source without ai_skin clears target's existing ai_skin
    const clearedSource = makeRecipe(0);
    clearedSource.preset = "commercial_portrait";
    const cleared = syncRecipeFields(syncedSkinGroup, clearedSource, ["skinAndWhitening"]);
    expect(cleared.adjustments.ai_skin).toBeUndefined();

    // Syncing onto or switching to child_safe clears ai_skin and selective undo restores it
    const childSource = makeRecipe(0);
    childSource.preset = "child_safe";
    const adultBefore = makeRecipe(0);
    adultBefore.preset = "commercial_portrait";
    adultBefore.adjustments.ai_skin = 65;

    const syncedFromAdultToChild = syncRecipeFields(childSource, adultBefore, ["skinAndWhitening"]);
    expect(syncedFromAdultToChild.adjustments.ai_skin).toBeUndefined();

    const original = { first: createHistory(childSource, now), second: createHistory(adultBefore, now) };
    const { histories, batch } = syncPhotoHistories(original, {
      sourcePath: "first",
      sourceRecipe: childSource,
      targets: ["second"],
      fields: ["presetBase"],
      defaultRecipe: makeRecipe(),
    }, now);
    const appliedChild = histories.second.entries[histories.second.index].recipe;
    expect(appliedChild.preset).toBe("child_safe");
    expect(appliedChild.adjustments.ai_skin).toBeUndefined();

    // Subsequent unrelated manual edit still allows selective undo to restore ai_skin
    const laterEdit = structuredClone(appliedChild);
    laterEdit.adjustments.color.exposure = 0.4;
    const withLater = {
      ...histories,
      second: appendHistory(histories.second, laterEdit, "Exposure tweak", now),
    };
    const undone = undoPhotoSync(withLater, batch!, now);
    const restored = undone.histories.second.entries[undone.histories.second.index].recipe;
    expect(restored.preset).toBe("commercial_portrait");
    expect(restored.adjustments.color.exposure).toBe(0.4);
    expect(restored.adjustments.ai_skin).toBe(65);
  });
});

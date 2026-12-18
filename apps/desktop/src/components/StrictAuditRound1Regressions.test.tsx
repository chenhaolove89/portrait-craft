import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import { CollapsibleDetails } from "./workbench/CollapsibleDetails";
import { computeCategoryDirtyMap } from "./workbench/InspectorCategoryRail";
import { LocalGradientOverlay } from "./LocalGradientOverlay";
import { buildDefaultCapturesDir } from "./TetherPanel";
import { buildEffectiveCullView, EMPTY_MANUAL_OVERRIDES } from "../services/culling";
import { FALLBACK_PRESETS } from "../services/fallbackPresets";
import {
  applyPresetV2ToRecipe,
  createEmptyPresetStack,
  detectChangedScopes,
  materializeSlotIntoRecipe,
  parsePresetV2Json,
  reconcileManualEdit,
} from "../services/presetStack";
import { parseRecipeSyncBatch, syncRecipeFields, undoSelectiveRecipeSync } from "../services/recipeSync";
import { defaultBackdropSettings, defaultRelightSettings, defaultRestoreSettings, fromPreset } from "../services/recipes";
import { reviewClientId } from "../services/reviewDrafts";
import { resolvePointerDynamics } from "../services/tabletBrush";
import { isValidExternalHttpsUrl } from "../services/updater";
import { createVirtualCopy, deleteVirtualCopy, type VirtualCopiesStore } from "../services/virtualCopies";
import { parseWorkspace, storeWorkspace, type PersistedWorkspace } from "../services/workspace";
import { parseXmpPresetToRecipe } from "../services/xmpPresetImporter";
import type { BurstGroup, EditPreview, LocalAdjustment, PhotoCullAnalysis, PresetV2 } from "../types/api";

describe("Strict Audit Round 1 regression tests", () => {
  it("caps virtual copies at 12 without dropping the 12th copy and generates unique names after deletion", () => {
    const recipe = fromPreset(FALLBACK_PRESETS[0]);
    let store: VirtualCopiesStore = {};
    const photo = "/photos/IMG_0001.JPG";
    for (let i = 0; i < 15; i += 1) {
      const res = createVirtualCopy(store, photo, recipe);
      store = res.store;
    }
    expect(store[photo].copies).toHaveLength(12);
    const twelfthId = store[photo].copies[11].id;
    const extra = createVirtualCopy(store, photo, recipe);
    expect(extra.store[photo].copies).toHaveLength(12);
    expect(extra.store[photo].copies[11].id).toBe(twelfthId);

    const middleId = extra.store[photo].copies[2].id;
    const afterDelete = deleteVirtualCopy(extra.store, photo, middleId);
    expect(afterDelete.store[photo].copies).toHaveLength(11);
    const createdAgain = createVirtualCopy(afterDelete.store, photo, recipe);
    const names = createdAgain.store[photo].copies.map((c) => c.name);
    expect(new Set(names).size).toBe(names.length);
  });

  it("validates untrusted .pcpreset JSON strictly and reconciles facial details, lut_bundle, and restore deltas", () => {
    expect(() => parsePresetV2Json('{"schema":"portrait-craft.preset","version":2,"name":"Bad","scopes":["bad.scope"],"payload":{}}')).toThrow();
    expect(() => parsePresetV2Json('{"schema":"portrait-craft.preset","version":2,"name":"Bad","scopes":["scene.lut"],"payload":null}')).toThrow();
    expect(() => parsePresetV2Json('{"schema":"portrait-craft.preset","version":2,"name":"Bad","kind":"invalid","scopes":["scene.lut"],"payload":{}}')).toThrow();

    const parsed = parsePresetV2Json(JSON.stringify({
      schema: "portrait-craft.preset",
      version: 2,
      name: "  测试预设  ",
      scopes: ["scene.lut", "unknown.scope"],
      payload: { strengths: {}, adjustments: {} },
    }));
    expect(parsed.name).toBe("测试预设");
    expect(parsed.scopes).toEqual(["scene.lut"]);
    expect(parsed.kind).toBe("scene");

    // 1) Unchecking a facial detail with positive strength must keep explicit enabled=false delta
    const baseRecipe = fromPreset(FALLBACK_PRESETS[0]);
    const portraitPreset: PresetV2 = {
      ...parsed,
      id: "test:portrait:fd",
      kind: "portrait",
      scopes: ["portrait.wrinkle_detail"],
      payload: {
        strengths: {},
        adjustments: {
          facial_details: {
            flyaway_removal: { enabled: true, strength: 0.6 },
            outer_flyaway_removal: { enabled: false, strength: 0 },
            teeth_whitening: { enabled: false, strength: 0 },
            catchlight: { enabled: false, strength: 0 },
            catchlight_style: "natural",
          },
        },
      },
    };
    const appliedPortrait = applyPresetV2ToRecipe(baseRecipe, createEmptyPresetStack(), portraitPreset, {});
    const uncheckedRecipe = structuredClone(appliedPortrait.recipe);
    uncheckedRecipe.adjustments.facial_details.flyaway_removal.enabled = false;
    const reconciledPortrait = reconcileManualEdit(appliedPortrait.recipe, uncheckedRecipe, appliedPortrait.stack);
    expect(reconciledPortrait.portrait?.manualDelta["a.facial_details.flyaway_removal.enabled"]).toBe(false);
    const rematerialized = materializeSlotIntoRecipe(baseRecipe, reconciledPortrait.portrait!);
    expect(rematerialized.adjustments.facial_details.flyaway_removal.enabled).toBe(false);

    // 2) lut_bundle baseline fallback and restore detail/face_restore reconciliation
    const lutId = "a".repeat(64);
    const scenePreset: PresetV2 = {
      ...parsed,
      id: "test:scene:lut_res",
      kind: "scene",
      scopes: ["scene.lut", "scene.detail_effects"],
      payload: {
        strengths: {},
        adjustments: {
          restore: { ...defaultRestoreSettings(), mode: "denoise", strength: 40, detail_preserve: 70, face_restore_enabled: false },
        },
        lut_bundle: { asset_id: lutId, name: "Film 1", strength: 0.8 },
      },
    };
    const appliedScene = applyPresetV2ToRecipe(baseRecipe, createEmptyPresetStack(), scenePreset, {});
    expect(appliedScene.recipe.adjustments.lut).toEqual({ asset_id: lutId, strength: 0.8 });

    const editedScene = structuredClone(appliedScene.recipe);
    editedScene.adjustments.lut = { asset_id: lutId, strength: 0.5 };
    editedScene.adjustments.restore = {
      ...editedScene.adjustments.restore!,
      detail_preserve: 90,
      face_restore_enabled: true,
      face_restore_strength: 65,
    };
    const reconciledScene = reconcileManualEdit(appliedScene.recipe, editedScene, appliedScene.stack);
    expect(reconciledScene.scene?.manualDelta["a.lut.asset_id"]).toBeUndefined();
    expect(reconciledScene.scene?.manualDelta["a.restore.face_restore_enabled"]).toBe(true);
    expect(reconciledScene.scene?.manualDelta["a.restore.detail_preserve"]).toBe(20);
    expect(detectChangedScopes(editedScene)).toContain("scene.detail_effects");
  });

  it("isolates root XMP preset fields from nested crs:Look/Mask blocks and decodes XML entities safely", () => {
    const xmp = `
      <x:xmpmeta xmlns:x="adobe:ns:meta/">
        <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
          <rdf:Description xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"
            crs:Exposure2012="+0.45"
            crs:Contrast2012="+12">
            <crs:Name><rdf:Alt><rdf:li xml:lang="x-default">Sun &amp;amp; Moon &#x26; Stars&#39;s</rdf:li></rdf:Alt></crs:Name>
            <crs:Look>
              <rdf:Description crs:Name="Adobe Color" crs:Exposure2012="-2.50" crs:Contrast2012="-90" />
            </crs:Look>
            <crs:MaskGroupBasedCorrections>
              <rdf:Seq><rdf:li crs:Exposure2012="+4.00" /></rdf:Seq>
            </crs:MaskGroupBasedCorrections>
          </rdf:Description>
        </rdf:RDF>
      </x:xmpmeta>
    `;
    const parsed = parseXmpPresetToRecipe(xmp, fromPreset(FALLBACK_PRESETS[0]), "demo.xmp");
    expect(parsed.recipe.adjustments.color.exposure).toBeCloseTo(0.45, 2);
    expect(parsed.recipe.adjustments.color.contrast).toBeCloseTo(0.12, 2);
    expect(parsed.name).toBe("Sun &amp; Moon & Stars's");
  });

  it("syncs catchlight_style, deletes optional blocks cleanly on undo, and accepts identity-only sync batches", () => {
    const src = fromPreset(FALLBACK_PRESETS[0]);
    src.adjustments.facial_details.catchlight_style = "ring";
    src.adjustments.relight = { ...defaultRelightSettings(), preset: "direct_flash", strength: 60, ambient_dim: 35 };

    const dst = fromPreset(FALLBACK_PRESETS[0]);
    delete dst.adjustments.relight;

    const synced = syncRecipeFields(dst, src, ["wrinklesAndDetails", "colorAndRegions"]);
    expect(synced.adjustments.facial_details.catchlight_style).toBe("ring");
    expect(synced.adjustments.relight?.preset).toBe("direct_flash");

    const undone = undoSelectiveRecipeSync(synced, dst, ["wrinklesAndDetails", "colorAndRegions"], synced);
    expect(undone.adjustments.facial_details.catchlight_style).toBe(dst.adjustments.facial_details.catchlight_style);
    expect("relight" in undone.adjustments).toBe(false);

    const parsedBatch = parseRecipeSyncBatch({
      sourcePath: "a.jpg",
      fields: [],
      matchFaceByIdentity: true,
      entries: [{ path: "b.jpg", beforeId: "e1", afterId: "e2" }],
    });
    expect(parsedBatch).not.toBeNull();
    expect(parsedBatch?.matchFaceByIdentity).toBe(true);
    expect(parseRecipeSyncBatch({
      sourcePath: "a.jpg",
      fields: [],
      matchFaceByIdentity: false,
      entries: [{ path: "b.jpg", beforeId: "e1", afterId: "e2" }],
    })).toBeNull();
  });

  it("preserves backdrop.edge_extend and relight.ambient_dim when compacting workspace storage", () => {
    const recipe = fromPreset(FALLBACK_PRESETS[0]);
    recipe.adjustments.backdrop = { ...defaultBackdropSettings(), edge_extend: 0.45 };
    recipe.adjustments.relight = { ...defaultRelightSettings(), ambient_dim: 40 };

    const storageMap = new Map<string, string>();
    const origLocalStorage = globalThis.localStorage;
    Object.defineProperty(globalThis, "localStorage", {
      configurable: true,
      value: {
        getItem: (k: string) => storageMap.get(k) ?? null,
        setItem: (k: string, v: string) => { storageMap.set(k, v); },
        removeItem: (k: string) => { storageMap.delete(k); },
      },
    });
    try {
      const ws: PersistedWorkspace = {
        version: 1,
        input_dir: "/photos",
        output_dir: "/out",
        compute_mode: "local",
        preview_path: "/photos/a.jpg",
        active_recipe: recipe,
        histories: {
          "/photos/a.jpg": {
            index: 0,
            initial_edited: true,
            updated_at: new Date().toISOString(),
            entries: [{ id: "e1", label: "edit", created_at: new Date().toISOString(), recipe }],
          },
        },
      };
      const res = storeWorkspace(ws);
      expect(res.characters).toBeGreaterThan(0);
      const saved = parseWorkspace(JSON.parse(storageMap.get("portrait-craft.workspace.v1") || "null"));
      const restored = saved?.histories["/photos/a.jpg"]?.entries[0]?.recipe;
      expect(restored?.adjustments.backdrop?.edge_extend).toBeCloseTo(0.45, 3);
      expect(restored?.adjustments.relight?.ambient_dim).toBe(40);
    } finally {
      Object.defineProperty(globalThis, "localStorage", { configurable: true, value: origLocalStorage });
    }
  });

  it("allows & in HTTPS query params while blocking dangerous schemes and path ampersands", () => {
    expect(isValidExternalHttpsUrl("https://github.com/chenhaolove89/portrait-craft/issues/new?title=bug&body=hello")).toBe(true);
    expect(isValidExternalHttpsUrl("https://github.com/org/repo&evil")).toBe(false);
    expect(isValidExternalHttpsUrl("javascript:alert(1)")).toBe(false);
    expect(isValidExternalHttpsUrl("http://example.com/a?x=1&y=2")).toBe(false);
  });

  it("generates a valid reviewClientId even when crypto.randomUUID is absent", () => {
    const fakeStorage = {
      map: new Map<string, string>(),
      getItem(k: string) { return this.map.get(k) ?? null; },
      setItem(k: string, v: string) { this.map.set(k, v); },
      removeItem(k: string) { this.map.delete(k); },
      clear() { this.map.clear(); },
      key() { return null; },
      length: 0,
    } as Storage;
    const origCrypto = globalThis.crypto;
    Object.defineProperty(globalThis, "crypto", {
      configurable: true,
      value: { getRandomValues: origCrypto.getRandomValues.bind(origCrypto) },
    });
    try {
      const id = reviewClientId("tok-abc", fakeStorage);
      expect(id).toMatch(/^[A-Za-z0-9_-]{16,64}$/);
      expect(reviewClientId("tok-abc", fakeStorage)).toBe(id);
    } finally {
      Object.defineProperty(globalThis, "crypto", { configurable: true, value: origCrypto });
    }
  });

  it("recomputes burst group best_path away from a dismissed photo", () => {
    const images = [
      { path: "/a.jpg", filename: "a.jpg" },
      { path: "/b.jpg", filename: "b.jpg" },
    ];
    const groups: BurstGroup[] = [{
      group_id: "g1",
      label: "连拍组 1",
      photo_paths: ["/a.jpg", "/b.jpg"],
      best_path: "/a.jpg",
      backup_paths: ["/b.jpg"],
      reject_paths: [],
      reason: "清晰度最优",
      avg_score: 0.91,
      is_burst: true,
    }];
    const makeAnalysis = (path: string, overall: number): PhotoCullAnalysis => ({
      path,
      filename: path.slice(1),
      is_raw: false,
      width: 4000,
      height: 3000,
      captured_at: null,
      overall_score: overall,
      eye_open_score: 0.9,
      focus_score: 0.9,
      expression_score: 0.85,
      exposure_composition_score: 0.85,
      face_count: 1,
      closed_eye_faces: [],
      blurry_eye_faces: [],
      awkward_mouth_faces: [],
      has_closed_eye: false,
      has_blurry_eye: false,
      has_awkward_mouth: false,
      burst_group_id: "g1",
      burst_rank: path === "/a.jpg" ? 1 : 2,
      burst_role: path === "/a.jpg" ? "recommended_best" : "backup",
      recommended_flag: path === "/a.jpg" ? "keep" : "none",
      recommended_rating: path === "/a.jpg" ? 4 : 3,
      recommendation_reason: "清晰",
      tags: [],
      faces: [],
      cached: false,
      duration_ms: 12,
    });
    const view = buildEffectiveCullView(
      images,
      groups,
      { "/a.jpg": makeAnalysis("/a.jpg", 0.95), "/b.jpg": makeAnalysis("/b.jpg", 0.88) },
      { ...EMPTY_MANUAL_OVERRIDES, dismissedAiPaths: { "/a.jpg": true } },
    );
    expect(view.groups[0].best_path).toBe("/b.jpg");
    expect(view.aiByPath["/b.jpg"].burst_role).toBe("recommended_best");
    expect(view.aiByPath["/a.jpg"].burst_role).not.toBe("recommended_best");
  });

  it("builds OS-aware default tether capture paths and preserves stylus pressure on pen lift", () => {
    expect(buildDefaultCapturesDir("D:\\Exports\\Client\\")).toBe("D:\\Exports\\Client\\captures");
    expect(buildDefaultCapturesDir("/Users/studio/Exports/")).toBe("/Users/studio/Exports/captures");
    expect(buildDefaultCapturesDir("   ")).toBe("");

    const penMove = resolvePointerDynamics({ pointerType: "pen", pressure: 0.35 }, 0.85);
    const penUp = resolvePointerDynamics({ pointerType: "pen", pressure: 0 }, 0.85, penMove.effectivePressure);
    expect(penUp.isPen).toBe(true);
    expect(penUp.effectivePressure).toBeCloseTo(penMove.effectivePressure, 3);
    expect(penUp.effectivePressure).toBeLessThan(0.9);
  });

  it("renders LocalGradientOverlay with matrix transform when rotated and detects extended inspector dirty flags", () => {
    const preview: EditPreview = {
      before: "data:image/jpeg;base64,AA==",
      after: "data:image/jpeg;base64,AA==",
      histogram: [0],
      faces: 0,
      face_regions: [],
      bodies: 0,
      body_face_indices: [],
      source_size: [1000, 1000],
      clothing_coverage: null,
      clothing_mask: null,
    };
    const layer: LocalAdjustment = {
      id: "rad2",
      name: "旋转径向",
      visible: true,
      opacity: 1,
      mask_type: "radial_gradient",
      adjustments: { exposure: 0.4, contrast: 0, highlights: 0, shadows: 0, temperature: 0, tint: 0, saturation: 0 },
      strokes: [],
      radial_gradient: { center: [0.4, 0.5], radii: [0.3, 0.15], angle: 32, feather: 0.5 },
    };
    const rotatedHtml = renderToStaticMarkup(
      <LocalGradientOverlay
        preview={preview}
        framing={{ rotation: 90, flip_horizontal: false, aspect_ratio: "original" }}
        layer={layer}
        showMask
        suspended={false}
        onUpdateLayer={vi.fn()}
      />,
    );
    expect(rotatedHtml).toContain("gradientTransform=\"matrix(");
    expect(rotatedHtml).toContain("class=\"gradient-ellipse-outer\"");

    const openHtml = renderToStaticMarkup(
      <CollapsibleDetails autoOpen={true} summary="颜色分级"><div>内容</div></CollapsibleDetails>,
    );
    expect(openHtml).toContain("<details open=\"\">");
    const closedHtml = renderToStaticMarkup(
      <CollapsibleDetails autoOpen={false} summary="颜色分级"><div>内容</div></CollapsibleDetails>,
    );
    expect(closedHtml).not.toContain("<details open=");

    const defaults = fromPreset(FALLBACK_PRESETS[0]);
    const edited = structuredClone(defaults);
    edited.adjustments.mask_corrections = {
      skin: [{ mode: "paint", size: 0.05, feather: 0.5, flow: 1, points: [[0.5, 0.5]] }],
      hairline: [],
      protect: [],
    };
    edited.adjustments.framing.flip_horizontal = true;
    edited.adjustments.relight = { ...defaultRelightSettings(), preset: "direct_flash", strength: 45, ambient_dim: 35 };
    const dirty = computeCategoryDirtyMap(edited, defaults, {});
    expect(dirty.local).toBe(true);
    expect(dirty.crop).toBe(true);
    expect(dirty.color).toBe(true);
  });
});

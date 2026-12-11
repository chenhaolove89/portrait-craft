import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";
import backendModelsPy from "../../../../backend/src/portrait_craft/core/models.py?raw";
import { AIModelCenterDialog } from "../components/AIModelCenterDialog";
import { EditWorkbench } from "../components/EditWorkbench";
import { OpticalSlider } from "../components/OpticalSlider";
import { updateAccelerationConfig } from "./client";
import { FALLBACK_PRESETS } from "./fallbackPresets";
import {
  ALL_GEOMETRY_STRENGTH_FIELDS,
  BODY_GEOMETRY_FIELDS,
  CHILD_SAFE_MAX_BY_FIELD,
  FACE_GEOMETRY_FIELDS,
  normalizeRetouchStrengths,
} from "./parameterRegistry";
import { fromPreset } from "./recipes";
import { syncRecipeFields } from "./recipeSync";
import type { AccelerationStatus } from "../types/api";

const originalFetch = globalThis.fetch;

afterEach(() => {
  globalThis.fetch = originalFetch;
});

function extractPythonStringTuple(source: string, constantName: string): string[] {
  const match = new RegExp(`${constantName}[^=]*=\\s*\\(([\\s\\S]*?)\\)`).exec(source);
  if (!match) {
    throw new Error(`Could not locate Python tuple ${constantName} in backend models.py`);
  }
  return Array.from(match[1].matchAll(/"([a-z0-9_]+)"/g), (item) => item[1]);
}

function makeAcceleration(downloadMirror?: "auto" | "official" | "hf_mirror"): AccelerationStatus {
  const recModels: AccelerationStatus["hardware"]["active_profile"]["recommended_models"] = {
    matte: "birefnet-portrait-fp16",
    face_parsing: null,
    human_parsing: "schp-atr-18-int8",
    face_detector: "yunet-face-detector",
    demographics: "fairface-age-vit-fp16",
    scene_parsing: "upernet-convnext-tiny-ade20k",
    depth: "depth-anything-v3-mono-large-q4f16",
    inpaint: "lama-inpaint-large",
    relight: "metric3d-v2-vits-normal-fp16",
    restore: "scunet-psnr-denoise",
    face_restore: null,
    face_embed: null,
    body_pose: null,
    interactive_seg: "sam2-1-hiera-tiny",
    generative_retouch: null,
    generative_edit: null,
    generative_relight: null,
    neural_color_match: null,
    culling_iq: "siglip2-large-vision-fp16",
    vlm_agent: "qwen3-vl-8b-q4km",
  };
  const proMaxProfile = {
    tier: "pro_max" as const,
    tier_code: "T3" as const,
    label: "专业进阶 12GB 档",
    summary: "12GB 独显",
    vram_budget_mb: 9728,
    max_loaded_models: 3,
    keep_resident: false,
    tile_size: 768,
    recommended_models: recModels,
  };
  const makeSlot = (slot: keyof typeof recModels, fallback: string) => ({
    slot,
    target_model_id: recModels[slot],
    override_model_id: null,
    active_model_id: null,
    active_model_name: null,
    installed: false,
    loaded_in_vram: false,
    fallback_engine: fallback,
  });
  return {
    hardware: {
      os_name: "Windows",
      arch: "AMD64",
      cpu_count: 16,
      ram_total_mb: 32768,
      ram_available_mb: 22000,
      gpu: {
        name: "NVIDIA GeForce RTX 4070",
        vendor: "nvidia",
        vram_total_mb: 12288,
        vram_free_mb: 10000,
        discrete: true,
        compute_capability: "8.9",
        fp16_supported: true,
        bf16_supported: true,
        backend: "cuda",
      },
      ort_available: true,
      ort_version: "1.20.0",
      available_providers: ["CUDAExecutionProvider", "CPUExecutionProvider"],
      selected_provider: "CUDAExecutionProvider",
      recommended_tier: "pro_max",
      effective_tier: "pro_max",
      tier_override: "auto",
      ultra_memory_class: null,
      active_profile: proMaxProfile,
      profiles: {
        lite: { ...proMaxProfile, tier: "lite", tier_code: "T0", label: "轻量兼容档", vram_budget_mb: 512 },
        standard: { ...proMaxProfile, tier: "standard", tier_code: "T1", label: "均衡标准档", vram_budget_mb: 3276 },
        pro: { ...proMaxProfile, tier: "pro", tier_code: "T2", label: "专业 8GB 档", vram_budget_mb: 6144 },
        pro_max: proMaxProfile,
        ultra: { ...proMaxProfile, tier: "ultra", tier_code: "T4", label: "旗舰 16-24GB 档", vram_budget_mb: 14336, keep_resident: true, ultra_memory_class: "16gb" },
        cloud_studio: { ...proMaxProfile, tier: "cloud_studio", tier_code: "T5", label: "云端工作室 40-48GB", vram_budget_mb: 40000, keep_resident: true, is_cloud: true },
        cloud_flagship: { ...proMaxProfile, tier: "cloud_flagship", tier_code: "T6", label: "云端旗舰 80-96GB+", vram_budget_mb: 88000, keep_resident: true, is_cloud: true },
      },
    },
    runtime_config: {
      tier_override: "auto",
      slot_overrides: {},
      idle_unload_seconds: 180,
      commercial_only: true,
      ...(downloadMirror ? { download_mirror: downloadMirror } : {}),
    },
    models_dir: "C:\\Users\\Demo\\AppData\\Local\\PortraitCraft\\models",
    slots: {
      matte: makeSlot("matte", "v3-mediapipe-opencv"),
      face_parsing: makeSlot("face_parsing", "v3-mediapipe-opencv"),
      human_parsing: makeSlot("human_parsing", "v3-mediapipe-multiclass"),
      face_detector: makeSlot("face_detector", "v3-mediapipe-facemesh"),
      demographics: makeSlot("demographics", "v3-geometric-demographics"),
      scene_parsing: makeSlot("scene_parsing", "v4-depth-color-sky"),
      depth: makeSlot("depth", "v3-mediapipe-opencv"),
      inpaint: makeSlot("inpaint", "v3-mediapipe-opencv"),
      relight: makeSlot("relight", "v4-depth-physics-relight"),
      restore: makeSlot("restore", "v3-guided-denoise"),
      face_restore: makeSlot("face_restore", "v3-unsharp-preserve"),
      face_embed: makeSlot("face_embed", "v3-geometric-identity"),
      body_pose: makeSlot("body_pose", "v3-mediapipe-pose-full"),
      interactive_seg: makeSlot("interactive_seg", "v3-edge-guided-brush"),
      generative_retouch: makeSlot("generative_retouch", "v3-multiband-skin-sculpt"),
      generative_edit: makeSlot("generative_edit", "v3-local-adjustments"),
      generative_relight: makeSlot("generative_relight", "v4-depth-physics-relight"),
      neural_color_match: makeSlot("neural_color_match", "v3-3d-lut-color-match"),
      culling_iq: makeSlot("culling_iq", "v3-sharpness-blink-heuristic"),
      vlm_agent: makeSlot("vlm_agent", "v3-rule-based-diagnostics"),
    },
    pool: {
      vram_budget_mb: 5632,
      used_vram_mb: 0,
      loaded_count: 0,
      max_loaded_models: 3,
      keep_resident: false,
      idle_unload_seconds: 180,
      evictions: 0,
      oom_events: 0,
      last_fallback_reason: null,
      loaded_models: [],
    },
    map_cache: {
      entries: 0,
      max_entries: 64,
      disk_bytes: 0,
      max_disk_bytes: 536870912,
      cache_dir: "C:\\Users\\Demo\\AppData\\Local\\PortraitCraft\\cache",
    },
  };
}

describe("Phase 2 frontend architecture guardrails", () => {
  it("aligns parameterRegistry geometry fields 1:1 with backend models.py and enforces safe defaults & child-safe bounds", () => {
    const backendFaceGeometry = extractPythonStringTuple(backendModelsPy, "FACE_GEOMETRY_FIELDS");
    const backendBodyGeometry = extractPythonStringTuple(backendModelsPy, "BODY_GEOMETRY_FIELDS");

    expect([...FACE_GEOMETRY_FIELDS]).toEqual(backendFaceGeometry);
    expect([...BODY_GEOMETRY_FIELDS]).toEqual(backendBodyGeometry);
    expect([...ALL_GEOMETRY_STRENGTH_FIELDS]).toEqual([...backendFaceGeometry, ...backendBodyGeometry]);

    // Empty object normalization must yield finite numbers, valid enums, and explicit booleans.
    const normalized = normalizeRetouchStrengths({});
    for (const [key, value] of Object.entries(normalized)) {
      expect(value, `strength field ${key} must not be undefined`).not.toBeUndefined();
      if (typeof value === "number") {
        expect(Number.isFinite(value), `strength field ${key} must be finite`).toBe(true);
      }
    }
    expect(normalized.lipstick_shade).toBe("bean_paste");
    expect(normalized.lipstick_finish).toBe("satin");
    expect(normalized.blush_shade).toBe("peach");
    expect(normalized.allow_face_reshape).toBe(false);
    expect(normalized.allow_body_reshape).toBe(false);

    // Child-safe cap must align between EditWorkbench UI slider max and syncRecipeFields clamping.
    const childPreset = FALLBACK_PRESETS.find((p) => p.name === "child_safe")!;
    const commercialPreset = FALLBACK_PRESETS.find((p) => p.name === "commercial_portrait")!;
    const childRecipe = fromPreset(childPreset);
    const commercialRecipe = fromPreset(commercialPreset);

    const syncedToChild = syncRecipeFields(
      childRecipe,
      commercialRecipe,
      ["skinAndWhitening", "wrinklesAndDetails", "reshape"],
    );
    expect(syncedToChild.strength_overrides.skin_smoothing).toBeLessThanOrEqual(CHILD_SAFE_MAX_BY_FIELD.skin_smoothing!);
    expect(syncedToChild.strength_overrides.skin_whitening).toBeLessThanOrEqual(CHILD_SAFE_MAX_BY_FIELD.skin_whitening!);
    expect(syncedToChild.strength_overrides.fine_wrinkle_removal).toBeLessThanOrEqual(CHILD_SAFE_MAX_BY_FIELD.fine_wrinkle_removal!);
    expect(syncedToChild.strength_overrides.smile_line_sculpt).toBeLessThanOrEqual(CHILD_SAFE_MAX_BY_FIELD.smile_line_sculpt!);

    const childWorkbenchHtml = renderToStaticMarkup(
      <EditWorkbench
        recipe={childRecipe}
        presetDefaults={childRecipe}
        presets={FALLBACK_PRESETS}
        onSelectPreset={vi.fn()}
        onChange={vi.fn()}
        onReset={vi.fn()}
        historyEntries={[]}
        historyIndex={0}
        onHistorySelect={vi.fn()}
        presetLibraryControls={null}
        colorMatchControls={null}
        faceRegions={[]}
        bodyFaceIndices={[]}
        bodyToneAvailable={true}
        selectedFace={null}
        geometryAvailable={false}
        onSelectFace={vi.fn()}
        localEditorState={{
          layerId: null,
          toolActive: false,
          showMask: true,
          brush: { mode: "paint", size: 0.08, feather: 0.5, flow: 0.7 },
        }}
        onLocalEditorState={vi.fn()}
        onLocalSettings={vi.fn()}
        manualRepair={{
          state: {
            tool: null,
            brush: { mode: "paint", size: 0.02, feather: 0.4, flow: 1 },
            cloneSource: null,
            showMask: true,
            healEngine: "auto",
          },
          onState: vi.fn(),
          onUndo: vi.fn(),
          onClear: vi.fn(),
        }}
        previewReady={true}
        clothingCoverage={null}
        clothingMaskAvailable={false}
        showClothingMask={false}
        onShowClothingMask={vi.fn()}
        syncAvailableCount={0}
        onOpenSync={vi.fn()}
        onGoDelivery={vi.fn()}
      />,
    );
    expect(childWorkbenchHtml).toContain(`max="${CHILD_SAFE_MAX_BY_FIELD.skin_smoothing}"`);
    expect(childWorkbenchHtml).toContain(`max="${CHILD_SAFE_MAX_BY_FIELD.skin_whitening}"`);
    expect(childWorkbenchHtml).toContain(`max="${CHILD_SAFE_MAX_BY_FIELD.fine_wrinkle_removal}"`);
    expect(childWorkbenchHtml).toContain("护童 ≤25");

    // All 7 regular portrait presets must keep child_safe=false and full 0–100 slider range (max="1").
    const regularNames = [
      "cool_glow_portrait",
      "vivid_portrait",
      "natural_portrait",
      "natural_family",
      "backlit_warm",
      "studio_portrait",
      "commercial_portrait",
    ];
    for (const presetName of regularNames) {
      const preset = FALLBACK_PRESETS.find((p) => p.name === presetName);
      expect(preset, `FALLBACK_PRESETS must include ${presetName}`).toBeDefined();
      expect(preset!.child_safe, `${presetName} must not lock sliders with child_safe`).toBe(false);
    }
    const coolPreset = FALLBACK_PRESETS.find((p) => p.name === "cool_glow_portrait")!;
    const coolRecipe = fromPreset(coolPreset);
    const coolHtml = renderToStaticMarkup(
      <EditWorkbench
        recipe={coolRecipe}
        presetDefaults={coolRecipe}
        presets={FALLBACK_PRESETS}
        onSelectPreset={vi.fn()}
        onChange={vi.fn()}
        onReset={vi.fn()}
        historyEntries={[]}
        historyIndex={0}
        onHistorySelect={vi.fn()}
        presetLibraryControls={null}
        colorMatchControls={null}
        faceRegions={[]}
        bodyFaceIndices={[]}
        bodyToneAvailable={true}
        selectedFace={null}
        geometryAvailable={!coolPreset.child_safe}
        onSelectFace={vi.fn()}
        localEditorState={{
          layerId: null,
          toolActive: false,
          showMask: true,
          brush: { mode: "paint", size: 0.08, feather: 0.5, flow: 0.7 },
        }}
        onLocalEditorState={vi.fn()}
        onLocalSettings={vi.fn()}
        manualRepair={{
          state: {
            tool: null,
            brush: { mode: "paint", size: 0.02, feather: 0.4, flow: 1 },
            cloneSource: null,
            showMask: true,
            healEngine: "auto",
          },
          onState: vi.fn(),
          onUndo: vi.fn(),
          onClear: vi.fn(),
        }}
        previewReady={true}
        clothingCoverage={null}
        clothingMaskAvailable={false}
        showClothingMask={false}
        onShowClothingMask={vi.fn()}
        syncAvailableCount={0}
        onOpenSync={vi.fn()}
        onGoDelivery={vi.fn()}
      />,
    );
    expect(coolHtml).toMatch(/aria-label="皮肤美白"[^>]*max="1"/);
    expect(coolHtml).toMatch(/aria-label="水润磨皮"[^>]*max="1"/);
    expect(coolHtml).toMatch(/aria-label="祛眼周细纹"[^>]*max="1"/);
    expect(coolHtml).not.toContain("护童 ≤25");

    // Precision fractional percentage sliders must preserve decimal resolution instead of rounding to integers.
    const fineSliderHtml = renderToStaticMarkup(
      <OpticalSlider
        label="拆分半径"
        min={0.002}
        max={0.025}
        step={0.0005}
        scale={100}
        suffix="%"
        defaultValue={0.008}
        value={0.008}
        onChange={vi.fn()}
      />,
    );
    expect(fineSliderHtml).toContain(">0.80%</output>");
    expect(fineSliderHtml).toContain('aria-valuetext="0.80%"');
  });

  it("renders AI Model Center mirror selector UI and sends download_mirror via updateAccelerationConfig", async () => {
    const accel = makeAcceleration("hf_mirror");
    const html = renderToStaticMarkup(
      <AIModelCenterDialog
        open={true}
        onClose={vi.fn()}
        acceleration={accel}
      />,
    );
    expect(html).toContain('aria-label="模型下载源切换"');
    expect(html).toContain("智能回退");
    expect(html).toContain("国内镜像优先");
    expect(html).toContain("HuggingFace 官方");
    expect(html).toContain("hf-mirror.com");
    expect(html).toMatch(/class="ai-tier-pill selected"[^>]*aria-pressed="true"[^>]*>[^]*?国内镜像优先/);

    const calls: Array<{ url: string; method?: string; body?: string }> = [];
    globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
      calls.push({
        url: String(input),
        method: init?.method,
        body: typeof init?.body === "string" ? init.body : undefined,
      });
      return new Response(JSON.stringify(accel), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    }) as typeof fetch;

    const updated = await updateAccelerationConfig({ download_mirror: "hf_mirror" });
    expect(updated.runtime_config.download_mirror).toBe("hf_mirror");
    expect(calls).toHaveLength(1);
    expect(calls[0].url).toContain("/api/system/acceleration");
    expect(calls[0].method).toBe("POST");
    expect(JSON.parse(calls[0].body ?? "{}")).toEqual({ download_mirror: "hf_mirror" });
  });
});

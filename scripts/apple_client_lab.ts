// Compile the actual desktop client for a disposable WKWebView on a Mac runner.
import {
  __setNativeSessionBindingForTests,
  analyzeCulling,
  fetchAIModels,
  fetchAccelerationStatus,
  fetchHealth,
  getNativeSessionInfo,
  previewEdits,
  updateAccelerationConfig,
} from "../apps/desktop/src/services/client";
import {
  countAppliedAccelerationSlots,
  resolveRecommendedPackStats,
} from "../apps/desktop/src/services/aiModelStatus";
import { FALLBACK_PRESETS } from "../apps/desktop/src/services/fallbackPresets";
import { fromPreset } from "../apps/desktop/src/services/recipes";
import { usesMacPreviewTransport } from "../apps/desktop/src/services/macPreviewTransport";

interface Trial {
  port: number;
  key: string;
  tier: "pro" | "ultra";
  inputs: string[];
}

function check(ok: unknown, message: string): asserts ok {
  if (!ok) throw new Error(message);
}

function elapsed(start: number) {
  return Math.round(performance.now() - start);
}

async function cull(inputs: string[]) {
  const start = performance.now();
  const steps: number[] = [];
  const result = await analyzeCulling({
    paths: inputs,
    asyncMode: true,
    onProgress: ({ completed, total }) => {
      check(total === inputs.length && completed >= (steps.at(-1) ?? 0) && completed <= total, "Culling progress");
      if (steps.at(-1) !== completed) steps.push(completed);
    },
  });
  check(result.summary.total_photos === inputs.length && result.photos.length === inputs.length, "Culling count");
  const photos = result.photos.map(photo => ({
    index: inputs.indexOf(photo.path), size: [photo.width, photo.height],
    score: photo.overall_score, faces: photo.face_count, cached: photo.cached,
    rating: photo.recommended_rating, flag: photo.recommended_flag,
    rank: photo.burst_rank, role: photo.burst_role,
  })).sort((a, b) => a.index - b.index);
  return { ms: elapsed(start), steps, photos, groups: result.groups.map(group => ({
    indices: group.photo_paths.map(path => inputs.indexOf(path)),
    best: inputs.indexOf(group.best_path),
  })) };
}

async function pool() {
  const { pool } = await fetchAccelerationStatus();
  check(!pool.oom_events && !pool.last_fallback_reason, "Unexpected model fallback");
  return Object.fromEntries(pool.loaded_models.map(m => [m.model_id, m.provider]));
}

export async function measure({ port, key, tier, inputs }: Trial) {
  const base = "http://127.0.0.1:" + port;
  check(location.protocol === "tauri:" && inputs.length === 3, "Desktop environment");
  __setNativeSessionBindingForTests(base, key);
  const native = getNativeSessionInfo();
  check(native.port === port && native.tokenProtected && native.baseUrl === base, "Loopback binding");
  const version = (await fetchHealth({ fast: true })).version;
  const config = await updateAccelerationConfig({
    tier_override: tier, execution_mode: "serial", model_preference: "quality",
  });
  const { acceleration, models } = await fetchAIModels();
  check(config.hardware.effective_tier === tier && acceleration.hardware.effective_tier === tier, "Tier");
  const pack = resolveRecommendedPackStats(models, tier);
  const installed = countAppliedAccelerationSlots(acceleration, models);
  const catalog = {
    files: pack.models.reduce((n, model) => n + 1 + (model.auxiliary_files ?? []).length, 0),
    bytes: pack.totalBytes, ready: pack.allInstalled, installed: pack.installedModels.length,
    recommended: Object.fromEntries(pack.models.map(m => [m.slot, m.id])),
    applied: installed, label: acceleration.hardware.active_profile.label,
  };
  const first = await cull(inputs);
  const afterCulling = await pool();
  const warmed = await cull(inputs);
  const preset = FALLBACK_PRESETS.find(p => p.name === "natural_family");
  check(preset, "Missing starter recipe");
  const recipe = fromPreset(preset);
  check(usesMacPreviewTransport(base + "/edit/preview?delivery=url", {method: "POST", body: "{}"}), "Transport");
  const views = [];
  for (const [index, exposure, initial] of [[0, 0, true], [0, 0.25, false], [1, 0, true], [0, 0.25, true]] as const) {
    const start = performance.now();
    const edits = recipe.adjustments;
    const preview = await previewEdits(inputs[index], {
      ...recipe, adjustments: { ...edits, color: { ...edits.color, exposure } },
    }, { includeSemanticMask: initial, delivery: "url", signal: new AbortController().signal });
    const frames = await Promise.all([preview.before, preview.after].map(async url => {
      check(url.startsWith(base + "/api/preview/frame/"), "Non-local frame");
      const img = new Image();
      img.src = url;
      await img.decode();
      return { route: url.slice(base.length), size: [img.naturalWidth, img.naturalHeight] };
    }));
    views.push({ index, exposure, frames, ms: elapsed(start), faces: preview.faces,
      source: preview.source_size, providers: await pool() });
  }
  return { catalog, first, afterCulling, warmed, views, version, tier };
}

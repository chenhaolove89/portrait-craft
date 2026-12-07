import { invoke, isTauri } from "@tauri-apps/api/core";
import type {
  AgentEvent,
  BatchJobStatus,
  ComputeMode,
  DeliveryItem,
  DeliveryVerification,
  EditPreview,
  FolderInspection,
  HealthReport,
  LutAsset,
  PresetConfig,
  PresetThumbnailsResponse,
  PreviewCropRect,
  SessionIdentitiesResponse,
  TetherSession,
  TetherUpdate,
  WorkbenchRecipe,
  PortraitMask,
} from "../types/api";
import type { SourceFingerprint } from "../types/collaboration";

const DEFAULT_API_BASE = "http://127.0.0.1:8765";
let nativeApiBase: string | undefined;

export interface NativeBackendStatus {
  auto_started: boolean;
  managed_running: boolean;
  reachable: boolean;
}

export async function waitForNativeBackendReady(options?: {
  timeoutMs?: number;
  pollIntervalMs?: number;
  checkStatus?: () => Promise<NativeBackendStatus | null>;
  checkHealth?: () => Promise<boolean>;
}): Promise<boolean> {
  const timeoutMs = options?.timeoutMs ?? 8000;
  const pollIntervalMs = options?.pollIntervalMs ?? 180;
  const checkStatus = options?.checkStatus ?? (async () => (
    isTauri() ? invoke<NativeBackendStatus>("get_backend_status").catch(() => null) : null
  ));
  const checkHealth = options?.checkHealth ?? (async () => {
    try {
      await fetchHealth();
      return true;
    } catch {
      return false;
    }
  });

  const deadline = Date.now() + timeoutMs;
  while (true) {
    const status = await checkStatus();
    if (!status) return false;
    if (status.reachable && await checkHealth()) return true;
    if (!status.auto_started && !status.managed_running && !status.reachable) return false;
    if (Date.now() >= deadline) return false;
    await new Promise((resolve) => setTimeout(resolve, pollIntervalMs));
  }
}

export async function initializeNativeBackend(): Promise<void> {
  if (!isTauri()) return;
  const configured = await invoke<string | null>("get_backend_url").catch(() => null);
  const url = configured?.trim();
  if (url && /^https?:\/\//i.test(url)) nativeApiBase = url;
  await waitForNativeBackendReady();
}

export function getApiBaseUrl(): string {
  const configured = import.meta.env.VITE_API_BASE_URL as string | undefined;
  return (nativeApiBase || configured || DEFAULT_API_BASE).replace(/\/$/, "");
}

function toWsBaseUrl(httpBase: string): string {
  if (httpBase.startsWith("https://")) {
    return `wss://${httpBase.slice("https://".length)}`;
  }
  if (httpBase.startsWith("http://")) {
    return `ws://${httpBase.slice("http://".length)}`;
  }
  return httpBase;
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${getApiBaseUrl()}${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers || {}),
    },
  });
  if (!response.ok) {
    let detail = `HTTP ${response.status}`;
    try {
      const payload = (await response.json()) as { detail?: string | Array<{ msg?: string }> };
      if (typeof payload.detail === "string" && payload.detail) {
        detail = payload.detail;
      } else if (Array.isArray(payload.detail)) {
        detail = payload.detail.map((entry) => entry.msg).filter(Boolean).join(" ") || detail;
      }
    } catch {
      // ignore non-JSON body
    }
    throw new Error(detail);
  }
  return (await response.json()) as T;
}

export function fetchHealth(): Promise<HealthReport> {
  return requestJson<HealthReport>("/health");
}

export function fetchPresets(): Promise<PresetConfig[]> {
  return requestJson<{ presets: PresetConfig[] }>("/presets").then((res) => res.presets);
}

export function fetchPresetThumbnails(
  inputPath: string,
  options?: { presets?: string[]; maxEdge?: number; signal?: AbortSignal },
): Promise<PresetThumbnailsResponse> {
  return requestJson<PresetThumbnailsResponse>("/presets/thumbnails", {
    method: "POST",
    signal: options?.signal,
    body: JSON.stringify({
      input_path: inputPath,
      presets: options?.presets,
      max_edge: options?.maxEdge ?? 180,
    }),
  });
}

export function inspectSessionIdentities(
  paths: string[],
  options?: { similarityThreshold?: number; signal?: AbortSignal },
): Promise<SessionIdentitiesResponse> {
  return requestJson<SessionIdentitiesResponse>("/session/identities", {
    method: "POST",
    signal: options?.signal,
    body: JSON.stringify({
      paths,
      similarity_threshold: options?.similarityThreshold ?? 0.72,
    }),
  });
}

export function inspectFolder(folder: string, recursive = false): Promise<FolderInspection> {
  return requestJson<FolderInspection>("/inspect", {
    method: "POST",
    body: JSON.stringify({ folder, recursive }),
  });
}

export function inspectPaths(paths: string[], recursive = false): Promise<FolderInspection> {
  return requestJson<FolderInspection>("/inspect/paths", {
    method: "POST",
    body: JSON.stringify({ paths, recursive }),
  });
}

export function submitBatchJob(params: WorkbenchRecipe & {
  input_dir: string;
  input_paths?: string[];
  output_dir: string;
  compute_mode: ComputeMode;
  recursive: boolean;
  session_tone_consistency?: boolean;
  session_tone_strength?: number;
}): Promise<BatchJobStatus> {
  return requestJson<BatchJobStatus>("/jobs", {
    method: "POST",
    body: JSON.stringify(params),
  });
}

export function submitDeliveryJob(params: {
  output_dir: string;
  items: DeliveryItem[];
  compute_mode: ComputeMode;
  session_tone_consistency?: boolean;
  session_tone_strength?: number;
  session_source_paths?: string[];
  session_whitening_strength?: number;
}): Promise<BatchJobStatus> {
  return requestJson<BatchJobStatus>("/deliveries", {
    method: "POST",
    body: JSON.stringify(params),
  });
}

export function verifyDelivery(jobId: string): Promise<DeliveryVerification> {
  return requestJson<DeliveryVerification>(`/deliveries/${encodeURIComponent(jobId)}/verify`);
}

export interface PreviewEditsOptions {
  portraitMask?: PortraitMask;
  cropRect?: PreviewCropRect;
  fullResolutionRoi?: boolean;
  signal?: AbortSignal;
}

export function previewEdits(
  inputPath: string,
  recipe: WorkbenchRecipe,
  options?: PortraitMask | PreviewEditsOptions,
): Promise<EditPreview> {
  const opts: PreviewEditsOptions =
    typeof options === "string" ? { portraitMask: options } : (options ?? {});
  return requestJson<EditPreview>("/edit/preview", {
    method: "POST",
    signal: opts.signal,
    body: JSON.stringify({
      ...recipe,
      input_path: inputPath,
      portrait_mask: opts.portraitMask,
      crop_rect: opts.cropRect,
      full_resolution_roi: opts.fullResolutionRoi ?? false,
    }),
  });
}

export function validateRecipe(value: unknown): Promise<WorkbenchRecipe> {
  return requestJson<WorkbenchRecipe>("/edit/recipe", {
    method: "POST",
    body: JSON.stringify(value),
  });
}

export function fingerprintImages(paths: string[]): Promise<SourceFingerprint[]> {
  return requestJson<SourceFingerprint[]>("/images/fingerprints", {
    method: "POST",
    body: JSON.stringify({ paths }),
  });
}

export function listLutAssets(): Promise<LutAsset[]> {
  return requestJson<LutAsset[]>("/assets/luts");
}

export function importLutAsset(content: string, name?: string): Promise<LutAsset> {
  return requestJson<LutAsset>("/assets/luts", {
    method: "POST",
    body: JSON.stringify({ content, name }),
  });
}

export function deleteLutAsset(assetId: string): Promise<{ deleted: boolean }> {
  return requestJson<{ deleted: boolean }>(`/assets/luts/${encodeURIComponent(assetId)}`, {
    method: "DELETE",
  });
}

export function listJobs(): Promise<BatchJobStatus[]> {
  return requestJson<BatchJobStatus[]>("/jobs");
}

export function openInPhotoCraft(
  path: string
): Promise<{ launched: boolean; message: string; target_path: string }> {
  return requestJson("/editor/open", {
    method: "POST",
    body: JSON.stringify({ path }),
  });
}

export function getPreviewUrl(filePath: string, maxEdge?: number): string {
  const size = maxEdge === undefined ? "" : `&max_edge=${maxEdge}`;
  return `${getApiBaseUrl()}/files/preview?path=${encodeURIComponent(filePath)}${size}`;
}

export function connectJobWebSocket(
  jobId: string,
  onUpdate: (job: BatchJobStatus) => void,
  onClose?: () => void
): WebSocket {
  const wsUrl = `${toWsBaseUrl(getApiBaseUrl())}/ws/jobs/${encodeURIComponent(jobId)}`;
  const ws = new WebSocket(wsUrl);
  ws.onmessage = (event) => {
    try {
      const data = JSON.parse(event.data as string) as BatchJobStatus & { error?: string };
      if (data && data.job_id) {
        onUpdate(data);
      }
    } catch {
      // ignore malformed frames
    }
  };
  ws.onclose = () => {
    onClose?.();
  };
  return ws;
}

export function startTetherSession(watchDir: string, sessionDir: string, recursive: boolean): Promise<TetherSession> {
  return requestJson<TetherSession>("/tether/sessions", {
    method: "POST",
    body: JSON.stringify({ watch_dir: watchDir, session_dir: sessionDir, recursive }),
  });
}

export function listTetherSessions(): Promise<TetherSession[]> {
  return requestJson<TetherSession[]>("/tether/sessions");
}

export function stopTetherSession(sessionId: string): Promise<TetherSession> {
  return requestJson<TetherSession>(`/tether/sessions/${encodeURIComponent(sessionId)}`, {
    method: "DELETE",
  });
}

export function connectTetherWebSocket(
  sessionId: string,
  onUpdate: (update: TetherUpdate) => void,
  onClose?: () => void,
): WebSocket {
  const ws = new WebSocket(`${toWsBaseUrl(getApiBaseUrl())}/ws/tether/${encodeURIComponent(sessionId)}`);
  ws.onmessage = (event) => {
    try {
      const data = JSON.parse(event.data as string) as TetherUpdate;
      if (data.session?.session_id) onUpdate(data);
    } catch {
      // Ignore malformed frames; a following session update can restore the view.
    }
  };
  ws.onclose = () => onClose?.();
  return ws;
}

export function connectAgentWebSocket(handlers: {
  onOpen?: () => void;
  onEvent: (event: AgentEvent) => void;
  onClose?: () => void;
  onError?: () => void;
}): WebSocket {
  const wsUrl = `${toWsBaseUrl(getApiBaseUrl())}/ws/agent`;
  const ws = new WebSocket(wsUrl);
  ws.onopen = () => handlers.onOpen?.();
  ws.onmessage = (msg) => {
    try {
      const parsed = JSON.parse(msg.data as string) as AgentEvent;
      handlers.onEvent(parsed);
    } catch {
      // ignore malformed frames
    }
  };
  ws.onerror = () => handlers.onError?.();
  ws.onclose = () => handlers.onClose?.();
  return ws;
}

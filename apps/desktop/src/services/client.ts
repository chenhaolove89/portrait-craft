import { locale } from "../i18n";
import { nativeMessage } from "../i18n/native";
import { tr } from "../i18n";
import { errorDetail } from "./errorDetail";
import { invoke, isTauri } from "@tauri-apps/api/core";
import type {
  AgentEvent,
  AutoPilotResponse,
  AutoUprightResponse,
  BatchJobStatus,
  ColorMatchSettings,
  CommunityCatalogResponse,
  CommunityFeedSubscription,
  CommunityInstallPreview,
  CommunityInstallResponse,
  CommunityPublishBundle,
  CommercialParamMap,
  CommercialSoftwareProfile,
  ComputeMode,
  CullAnalyzeJobStatus,
  CullAnalyzeReport,
  CullApplyResponse,
  CullingDecisionSnapshot,
  CullStrategy,
  DeliveryItem,
  DeliveryVerification,
  EditPreview,
  EditionInfoResponse,
  ExportColorMatchLutResponse,
  FolderInspection,
  FreqSepSoloView,
  HaldExtractResponse,
  HealthReport,
  IdPhotoAutoFrameResult,
  IdPhotoExportFormat,
  IdPhotoExportResult,
  IdPhotoSpecsCatalog,
  InteractiveMaskRequest,
  InteractiveMaskResponse,
  LensProfileMatch,
  LutAsset,
  LutDecomposeResponse,
  PairInferMode,
  PairInferResponse,
  PanelParseResponse,
  PhotoCullAnalysis,
  PhotoExifSummary,
  PresetBatchImportResponse,
  PresetConfig,
  PresetKind,
  PresetPackImportResponse,
  PresetThumbnailsResponse,
  PresetV2,
  PresetV2CreatePayload,
  PresetV2ListResponse,
  PresetV2UpdatePayload,
  LegacyMigrationResponse,
  PreviewCropRect,
  PreviewPrefetchResponse,
  SessionFaceIdentity,
  SessionIdentitiesResponse,
  SocialCardExportResponse,
  SourcePoint,
  TetherSession,
  TetherUpdate,
  FtpTetherStatus,
  WhiteBalanceSampleResponse,
  WorkbenchRecipe,
  PortraitMask,
  AccelerationStatus,
  CapabilitySlot,
  CloudComputeStatus,
  CloudComputeTestResult,
  CloudProviderKind,
  DownloadMirrorMode,
  DownloadProgress,
  ExecutionMode,
  HardwareTier,
  ModelsListResponse,
  ModelPreference,
  PersonalBeautyGRPOComparison,
  PersonalBeautyGRPOStatus,
  PersonalCatalogResponse,
  PersonalCloudPreviewResult,
  PersonalCloudStatus,
  PersonalCloudUnloadResult,
  PersonalDoctorReport,
  PersonalExportPsdRequest,
  PersonalExportPsdResult,
  CleanupBase,
  FaceEdit,
  CleanupSource,
  CleanupSelection,
  PersonalGenerativeRunRequest,
  PersonalGenerativeRunResult,
  PersonalSaveLayerRequest,
  PersonalSaveLayerResult,
  SdCppEngineStatus,
  PrecomputeResponse,
  TierMode,
  UnloadVramResponse,
  UpdateCheckResult,
  TelemetryConfigUpdate,
  TelemetryConnectionTestResponse,
  TelemetryStatusResponse,
  BurstEyeSwapRequest,
  BurstEyeSwapResponse,
} from "../types/api";
import type { SourceFingerprint } from "../types/collaboration";
import { sameSourceFace, uniqueFaces } from "./sessionFaces";
import {
  getBuildLockedCloudUrl,
  getLockedBackendMode,
  syncEditionPolicyFromBackend,
} from "./edition";
import type { BuildBackendMode } from "./edition";
import {
  clearRemoteAssetCache,
  inspectFolderLocallyForRemoteMode,
  isRemoteBackendMode,
  resolveRemoteAssetForPath,
} from "./remoteMediaBridge";
import { isNativeLocalMediaAvailable } from "./localMedia";
import { fetchEngineResponse } from "./macPreviewTransport";

export function defaultLocalPort(): number {
  return import.meta.env.MODE === "microsoft-store" ? 8766 : 8765;
}
const REMOTE_BACKEND_STORAGE_KEY = "portrait-craft.backend-connection.v1";

export type BackendConnectionMode = BuildBackendMode;

export interface BackendConnectionProfile {
  mode: BackendConnectionMode;
  baseUrl: string;
  token?: string;
}

let nativeApiBase: string | undefined;
let nativeSessionToken: string | undefined;
let remoteBackendProfile: BackendConnectionProfile | null = null;

function loadStoredRemoteBackendProfile(): BackendConnectionProfile | null {
  const lockedMode = getLockedBackendMode();
  if (lockedMode === "local_sidecar") {
    // Local builds never honor remote URL overrides from storage.
    return null;
  }
  try {
    if (typeof window === "undefined" || !window.localStorage) return null;
    const raw = window.localStorage.getItem(REMOTE_BACKEND_STORAGE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as Partial<BackendConnectionProfile>;
    const token = typeof parsed.token === "string" && parsed.token.trim() ? parsed.token.trim() : undefined;
    if (lockedMode === "cloud_saas") {
      const lockedCloudUrl = getBuildLockedCloudUrl();
      const baseUrl = lockedCloudUrl || (typeof parsed.baseUrl === "string" ? parsed.baseUrl.trim().replace(/\/$/, "") : "");
      if (baseUrl && /^https?:\/\//i.test(baseUrl)) {
        return { mode: "cloud_saas", baseUrl, token };
      }
      return null;
    }
    if (
      parsed.mode === "lan_server" &&
      typeof parsed.baseUrl === "string" &&
      /^https?:\/\//i.test(parsed.baseUrl.trim())
    ) {
      return {
        mode: "lan_server",
        baseUrl: parsed.baseUrl.trim().replace(/\/$/, ""),
        token,
      };
    }
  } catch {
    // ignore storage errors
  }
  return null;
}

export function getBackendConnectionProfile(): BackendConnectionProfile {
  const lockedMode = getLockedBackendMode();
  if (lockedMode === "local_sidecar") {
    return {
      mode: "local_sidecar",
      baseUrl: getApiBaseUrl(),
    };
  }
  if (remoteBackendProfile && remoteBackendProfile.mode === lockedMode) {
    return { ...remoteBackendProfile };
  }
  const stored = loadStoredRemoteBackendProfile();
  if (stored && stored.mode === lockedMode) {
    remoteBackendProfile = stored;
    return { ...stored };
  }
  if (lockedMode === "cloud_saas") {
    const lockedUrl = getBuildLockedCloudUrl();
    return {
      mode: "cloud_saas",
      baseUrl: lockedUrl,
    };
  }
  return {
    mode: "lan_server",
    baseUrl: getBuildLockedCloudUrl() || "http://192.168.1.50:8765",
  };
}

/**
 * Update endpoint/token within the build-locked backend topology.
 * Mode switching across topologies is intentionally disallowed at runtime.
 */
export function configureBackendConnection(
  profile: Omit<BackendConnectionProfile, "mode"> & { mode?: BackendConnectionMode } | null,
): void {
  clearRemoteAssetCache();
  const lockedMode = getLockedBackendMode();
  if (!profile || lockedMode === "local_sidecar") {
    remoteBackendProfile = null;
    try {
      if (typeof window !== "undefined" && window.localStorage) {
        window.localStorage.removeItem(REMOTE_BACKEND_STORAGE_KEY);
      }
    } catch {
      // ignore storage errors
    }
    return;
  }
  if (profile.mode && profile.mode !== lockedMode) {
    throw new Error(tr("client.thisBuildIsLockedToMode", { lockedMode }));
  }
  const effectiveUrl =
    lockedMode === "cloud_saas" && getBuildLockedCloudUrl()
      ? getBuildLockedCloudUrl()
      : profile.baseUrl.trim().replace(/\/$/, "");
  if (!/^https?:\/\//i.test(effectiveUrl)) {
    throw new Error(tr("client.remoteUrlMustBeginWithHttp"));
  }
  remoteBackendProfile = {
    mode: lockedMode,
    baseUrl: effectiveUrl,
    token: profile.token?.trim() || undefined,
  };
  try {
    if (typeof window !== "undefined" && window.localStorage) {
      window.localStorage.setItem(REMOTE_BACKEND_STORAGE_KEY, JSON.stringify(remoteBackendProfile));
    }
  } catch {
    // ignore storage errors
  }
}

export interface NativeBackendStatus {
  auto_started: boolean;
  managed_running: boolean;
  starting?: boolean;
  reachable: boolean;
  launch_mode?: string;
  port?: number;
  url?: string;
  session_token?: string | null;
  token_protected?: boolean;
  sidecar_found?: boolean;
  last_exit_code?: number | null;
  last_exit_signal?: number | null;
  log_path?: string | null;
  last_error?: string | null;
}

export function getNativeSessionInfo(): { baseUrl: string; port: number; tokenProtected: boolean } {
  const baseUrl = getApiBaseUrl();
  let port = defaultLocalPort();
  try {
    const parsed = new URL(baseUrl);
    if (parsed.port) port = Number(parsed.port) || defaultLocalPort();
  } catch {
    // fallback
  }
  return {
    baseUrl,
    port,
    tokenProtected: Boolean(nativeSessionToken),
  };
}

export function getSessionAuthHeaders(): Record<string, string> {
  const activeRemote = remoteBackendProfile ?? loadStoredRemoteBackendProfile();
  if (activeRemote?.token) {
    return {
      Authorization: `Bearer ${activeRemote.token}`,
      "X-Review-Admin-Token": activeRemote.token,
    };
  }
  return nativeSessionToken ? { "X-Review-Admin-Token": nativeSessionToken } : {};
}

export function appendSessionTokenQuery(url: string): string {
  const activeRemote = remoteBackendProfile ?? loadStoredRemoteBackendProfile();
  const token = activeRemote?.token || nativeSessionToken;
  if (!token) return url;
  const sep = url.includes("?") ? "&" : "?";
  return `${url}${sep}admin_token=${encodeURIComponent(token)}`;
}

/** Test-only / diagnostic hook to configure or reset native session token in unit tests. */
export function __setNativeSessionBindingForTests(baseUrl?: string, sessionToken?: string): void {
  nativeApiBase = baseUrl;
  nativeSessionToken = sessionToken;
  remoteBackendProfile = null;
}

function syncNativeBindingFromStatus(status: NativeBackendStatus | null): void {
  if (!status) return;
  if (status.url && /^https?:\/\//i.test(status.url)) {
    const trimmed = status.url.trim();
    const isDefaultLoopback = trimmed === `http://127.0.0.1:${status.port}`;
    if (!(status.launch_mode === "external" && nativeApiBase && nativeApiBase !== trimmed && isDefaultLoopback)) {
      nativeApiBase = trimmed;
    }
  }
  if (status.session_token && status.session_token.length >= 32) {
    nativeSessionToken = status.session_token;
  } else if (status.session_token === null && status.launch_mode === "external") {
    nativeSessionToken = undefined;
  }
}

export async function getNativeBackendStatus(): Promise<NativeBackendStatus | null> {
  if (!isTauri()) return null;
  const status = await invoke<NativeBackendStatus>("get_backend_status").catch(() => null);
  syncNativeBindingFromStatus(status);
  return status?.last_error ? { ...status, last_error: nativeMessage(status.last_error) } : status;
}

export async function restartNativeBackend(): Promise<NativeBackendStatus | null> {
  if (!isTauri()) return null;
  const status = await invoke<NativeBackendStatus>("restart_backend").catch(() => null);
  syncNativeBindingFromStatus(status);
  return status?.last_error ? { ...status, last_error: nativeMessage(status.last_error) } : status;
}

export const NATIVE_PORT_TIMEOUT_MS = 120_000;
const NATIVE_HEALTH_TIMEOUT_MS = 10_000;

export type NativeStartupFailure =
  | { kind: "exited"; status: NativeBackendStatus }
  | { kind: "status-unavailable" }
  | { kind: "port-timeout" }
  | { kind: "health-failed"; httpStatus?: number };

interface NativeStartupOptions {
  timeoutMs?: number;
  pollIntervalMs?: number;
  initialStatus?: NativeBackendStatus | null;
  checkStatus?: () => Promise<NativeBackendStatus | null>;
  checkHealth?: (signal: AbortSignal) => Promise<HealthReport | boolean>;
  onStatus?: (status: NativeBackendStatus) => void;
}

type HealthProbeResult =
  | { kind: "ready"; version: string | null }
  | { kind: "health-failed"; httpStatus?: number };

async function probeNativeHealth(
  status: NativeBackendStatus,
  signal: AbortSignal,
): Promise<HealthReport> {
  const base = getApiBaseUrl();
  if (status.managed_running && base === "http://127.0.0.1:" + status.port) {
    // The engine explicitly permits loopback health GETs. Keep this a simple
    // request so a webview need not preflight the JSON and admin token headers.
    const response = await fetchEngineResponse(base + "/health?fast=1", {
      signal,
      headers: { "Accept-Language": locale() },
      credentials: "omit",
      redirect: "error",
      cache: "no-store",
    });
    if (!response.ok) throw new ApiHttpError(response.status, response.statusText);
    return response.json();
  }
  return fetchHealth({ fast: true, signal });
}

export async function waitForNativeBackendStartup(
  options: NativeStartupOptions = {},
): Promise<HealthProbeResult | NativeStartupFailure> {
  const pollIntervalMs = options.pollIntervalMs ?? 180;
  const checkStatus = options.checkStatus ?? getNativeBackendStatus;
  let deadline = Date.now() + (options.timeoutMs ?? NATIVE_PORT_TIMEOUT_MS);
  const controller = new AbortController();
  let pending: Promise<HealthProbeResult> | undefined;
  let failure: NativeStartupFailure | undefined;
  let attempts = 0;
  let status = options.initialStatus ?? await checkStatus();
  try {
    while (true) {
      if (!status) return { kind: "status-unavailable" };
      syncNativeBindingFromStatus(status);
      options.onStatus?.(status);
      if (!status.managed_running && (status.last_exit_code != null || status.last_exit_signal != null
        || (!status.starting && !status.reachable))) {
        return { kind: "exited", status };
      }
      // Check the child once more after a failed request. Its exit may have
      // caused that failure, even if a different process now owns the port.
      if (failure) return failure;
      if (Date.now() >= deadline) {
        return attempts ? { kind: "health-failed" } : { kind: "port-timeout" };
      }
      if (!status.starting && status.reachable && !pending) {
        if (attempts++ === 0) deadline = Math.min(deadline, Date.now() + NATIVE_HEALTH_TIMEOUT_MS);
        const probe = options.checkHealth
          ? options.checkHealth(controller.signal)
          : probeNativeHealth(status, controller.signal);
        pending = probe.then((report): HealthProbeResult => {
          if (report === true) return { kind: "ready", version: null };
          if (!report || report.status !== "ok" || typeof report.version !== "string") {
            return { kind: "health-failed" };
          }
          return { kind: "ready", version: report.version };
        }).catch((error): HealthProbeResult => ({
          kind: "health-failed",
          httpStatus: error instanceof ApiHttpError ? error.status : undefined,
        }));
      }
      // Keep polling native process status even if WebKit hangs on a request.
      const tick = new Promise<null>((resolve) =>
        setTimeout(() => resolve(null), Math.min(pollIntervalMs, deadline - Date.now())),
      );
      const result = pending ? await Promise.race([pending, tick]) : await tick;
      if (result?.kind === "ready") return result;
      if (result) {
        pending = undefined;
        if (result.httpStatus || attempts >= 3) failure = result;
        else await tick;
      }
      status = await checkStatus();
    }
  } finally {
    controller.abort();
  }
}

export async function waitForNativeBackendReady(options?: NativeStartupOptions): Promise<boolean> {
  return (await waitForNativeBackendStartup(options)).kind === "ready";
}

export async function initializeNativeBackend(): Promise<void> {
  const remote = remoteBackendProfile ?? loadStoredRemoteBackendProfile();
  if (remote?.baseUrl) {
    void fetchEditionInfo();
    return;
  }
  if (!isTauri()) return;
  const configured = await invoke<string | null>("get_backend_url").catch(() => null);
  const url = configured?.trim();
  if (url && /^https?:\/\//i.test(url)) nativeApiBase = url;
  // Brief head start for already-warm dev engines; cold sidecar boot hands off quickly
  // to DesktopProjectShell's multi-stage EngineStartupSplash so the user sees live progress.
  const ready = await waitForNativeBackendReady({ timeoutMs: 250 });
  if (ready) {
    void fetchEditionInfo();
  }
}

export function getApiBaseUrl(): string {
  const lockedMode = getLockedBackendMode();
  if (lockedMode === "cloud_saas") {
    const lockedCloud = getBuildLockedCloudUrl();
    if (lockedCloud) return lockedCloud;
  }
  if (lockedMode !== "local_sidecar") {
    const activeRemote = remoteBackendProfile ?? loadStoredRemoteBackendProfile();
    if (activeRemote?.baseUrl) {
      return activeRemote.baseUrl.replace(/\/$/, "");
    }
  }
  const configured = import.meta.env.MODE === "microsoft-store" ? undefined : import.meta.env.VITE_API_BASE_URL;
  return (nativeApiBase || configured || `http://127.0.0.1:${defaultLocalPort()}`).replace(/\/$/, "");
}

export async function fetchEditionInfo(): Promise<EditionInfoResponse | null> {
  try {
    const info = await requestJson<EditionInfoResponse>("/api/edition");
    syncEditionPolicyFromBackend(info);
    return info;
  } catch {
    return null;
  }
}

export interface RemoteServerProbeResult {
  reachable: boolean;
  baseUrl: string;
  editionInfo: EditionInfoResponse | null;
  license: {
    enforced: boolean;
    valid: boolean;
    reason: string;
    customer?: string | null;
    edition?: string | null;
    max_concurrent_seats?: number | null;
    active_seats?: number;
    days_remaining?: number | null;
  } | null;
  nasMounts: Array<{ name: string; available: boolean; read_only: boolean }>;
  scheduler: {
    max_concurrent: number;
    active_count: number;
    queued_total: number;
    p0_preemptions: number;
  } | null;
  error?: string;
}

export async function probeBackendServer(
  baseUrl: string,
  token?: string,
): Promise<RemoteServerProbeResult> {
  const cleanBase = baseUrl.trim().replace(/\/$/, "");
  if (!/^https?:\/\//i.test(cleanBase)) {
    return {
      reachable: false,
      baseUrl: cleanBase,
      editionInfo: null,
      license: null,
      nasMounts: [],
      scheduler: null,
      error: tr("client.serverUrlMustBeginWithHttp"),
    };
  }
  const headers: Record<string, string> = {};
  const cleanToken = token?.trim();
  if (cleanToken) {
    headers.Authorization = `Bearer ${cleanToken}`;
    headers["X-Review-Admin-Token"] = cleanToken;
  }

  const fetchOptional = async <T,>(path: string): Promise<{ ok: boolean; status: number; data: T | null }> => {
    try {
      const resp = await fetch(`${cleanBase}${path}`, { headers });
      if (!resp.ok) return { ok: false, status: resp.status, data: null };
      return { ok: true, status: resp.status, data: (await resp.json()) as T };
    } catch {
      return { ok: false, status: 0, data: null };
    }
  };

  const ed = await fetchOptional<EditionInfoResponse>("/api/edition");
  if (!ed.ok || !ed.data) {
    return {
      reachable: false,
      baseUrl: cleanBase,
      editionInfo: null,
      license: null,
      nasMounts: [],
      scheduler: null,
      error:
        ed.status === 403
          ? tr("client.accessDeniedHttp403CheckThe")
          : ed.status > 0
            ? tr("client.cannotReadServerVersionHttp", { status: ed.status })
            : tr("client.cannotConnectCheckAddressPortAnd"),
    };
  }

  const [lic, mounts, sched] = await Promise.all([
    fetchOptional<RemoteServerProbeResult["license"]>("/api/license/status"),
    fetchOptional<{ mounts?: RemoteServerProbeResult["nasMounts"] }>("/api/assets/mounts"),
    fetchOptional<RemoteServerProbeResult["scheduler"]>("/api/system/scheduler"),
  ]);

  return {
    reachable: true,
    baseUrl: cleanBase,
    editionInfo: ed.data,
    license: lic.data,
    nasMounts: mounts.data?.mounts ?? [],
    scheduler: sched.data,
  };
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

export class ApiHttpError extends Error {
  status: number;
  constructor(status: number, message: string, readonly licenseReason?: string) {
    super(message);
    this.name = "ApiHttpError";
    this.status = status;
  }
}

function shouldSetDefaultJsonContentType(body: RequestInit["body"]): boolean {
  if (body === undefined || body === null) return true;
  if (typeof FormData !== "undefined" && body instanceof FormData) return false;
  if (typeof Blob !== "undefined" && body instanceof Blob) return false;
  if (typeof ArrayBuffer !== "undefined" && (body instanceof ArrayBuffer || ArrayBuffer.isView(body))) {
    return false;
  }
  if (typeof URLSearchParams !== "undefined" && body instanceof URLSearchParams) return false;
  return true;
}

function buildRequestHeaders(init?: RequestInit): Record<string, string> {
  const headers: Record<string, string> = { "Accept-Language": locale() };
  if (shouldSetDefaultJsonContentType(init?.body)) {
    headers["Content-Type"] = "application/json";
  }
  Object.assign(headers, getSessionAuthHeaders());
  if (init?.headers) {
    if (init.headers instanceof Headers) {
      init.headers.forEach((value, key) => {
        headers[key] = value;
      });
    } else if (Array.isArray(init.headers)) {
      for (const [key, value] of init.headers) {
        headers[key] = value;
      }
    } else {
      Object.assign(headers, init.headers);
    }
  }
  return headers;
}

async function requestResponse(path: string, init?: RequestInit): Promise<Response> {
  let response = await fetchEngineResponse(`${getApiBaseUrl()}${path}`, {
    ...init,
    headers: buildRequestHeaders(init),
  });
  // Cold-start self-healing: if an early request raced before native session token sync completed,
  // refresh native backend binding once and retry transparently.
  if (response.status === 403 && isTauri()) {
    const prevToken = nativeSessionToken;
    const prevBase = nativeApiBase;
    await getNativeBackendStatus();
    if (nativeSessionToken !== prevToken || nativeApiBase !== prevBase) {
      response = await fetchEngineResponse(`${getApiBaseUrl()}${path}`, {
        ...init,
        headers: buildRequestHeaders(init),
      });
    }
  }
  if (!response.ok) {
    let detail = `HTTP ${response.status}`;
    let licenseReason: string | undefined;
    try {
      const decoded = errorDetail(await response.json(), detail);
      detail = decoded.message;
      licenseReason = decoded.licenseReason;
    } catch {
      // ignore non-JSON body
    }
    throw new ApiHttpError(response.status, detail, licenseReason);
  }
  return response;
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await requestResponse(path, init);
  return (await response.json()) as T;
}

export function fetchHealth(options?: { fast?: boolean; signal?: AbortSignal }): Promise<HealthReport> {
  return requestJson<HealthReport>(options?.fast ? "/health?fast=1" : "/health", { signal: options?.signal });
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

export const MAX_SESSION_IDENTITY_PATHS = 500;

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

/**
 * Inspect cross-photo face identities for any selection size while respecting the API's
 * 500-path limit per request, mapping subsequent chunks cleanly back to sourcePath IDs.
 */
export async function inspectSessionIdentitiesForSync(
  sourcePath: string,
  targets: string[],
  options?: { similarityThreshold?: number; signal?: AbortSignal },
): Promise<Record<string, SessionFaceIdentity[]>> {
  const uniqueTargets = Array.from(new Set(targets)).filter((p) => p !== sourcePath);
  const chunkLimit = MAX_SESSION_IDENTITY_PATHS - 1;
  const byPath: Record<string, SessionFaceIdentity[]> = {};
  let canonicalByFaceIndex: Map<number, SessionFaceIdentity> | undefined;

  const chunks = uniqueTargets.length === 0
    ? [[]]
    : Array.from(
        { length: Math.ceil(uniqueTargets.length / chunkLimit) },
        (_, idx) => uniqueTargets.slice(idx * chunkLimit, (idx + 1) * chunkLimit),
      );

  for (const chunk of chunks) {
    const res = await inspectSessionIdentities([sourcePath, ...chunk], options);
    const chunkPhotoMap = new Map<string, SessionFaceIdentity[]>();
    for (const item of res.photos) {
      chunkPhotoMap.set(item.input_path ?? item.path, item.faces);
    }
    const sourceFaces = uniqueFaces(chunkPhotoMap.get(sourcePath) ?? []);
    if (!canonicalByFaceIndex) {
      canonicalByFaceIndex = new Map(sourceFaces.map((face) => [face.face_index, face]));
      byPath[sourcePath] = sourceFaces;
    }

    // If detections changed when re-reading the source, its left-to-right indices may have shifted.
    const canonical = canonicalByFaceIndex;
    const remapIds = new Map<string, Pick<SessionFaceIdentity, "person_id" | "person_label">>();
    const sameDetections = canonical.size === sourceFaces.length &&
      sourceFaces.every((face) => sameSourceFace(face, canonical.get(face.face_index)));
    if (sameDetections) {
      for (const face of sourceFaces) {
        const original = canonical.get(face.face_index);
        if (original) {
          remapIds.set(face.person_id, { person_id: original.person_id, person_label: original.person_label });
        }
      }
    }

    for (const targetPath of chunk) {
      const targetFaces = uniqueFaces(chunkPhotoMap.get(targetPath) ?? []);
      // A cluster ID is local to this request. IDs absent from its source photo
      // can collide with a different source person from an earlier chunk.
      byPath[targetPath] = targetFaces.flatMap((face) => {
        const mapped = remapIds.get(face.person_id);
        return mapped ? [{ ...face, ...mapped }] : [];
      });
    }
  }
  return byPath;
}

export async function inspectFolder(folder: string, recursive = false): Promise<FolderInspection> {
  if (isRemoteBackendMode() && isNativeLocalMediaAvailable()) {
    return inspectFolderLocallyForRemoteMode(folder, recursive);
  }
  return requestJson<FolderInspection>("/inspect", {
    method: "POST",
    body: JSON.stringify({ folder, recursive }),
  });
}

export function inspectPaths(
  paths: string[],
  recursive = false,
  allowMissing = false,
): Promise<FolderInspection> {
  return requestJson<FolderInspection>("/inspect/paths", {
    method: "POST",
    body: JSON.stringify({
      paths,
      recursive,
      ...(allowMissing ? { allow_missing: true } : {}),
    }),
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
  session_exposure_wb_sync?: boolean;
  session_exposure_wb_strength?: number;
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
  session_exposure_wb_sync?: boolean;
  session_exposure_wb_strength?: number;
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
  localMaskLayerId?: string;
  cropRect?: PreviewCropRect;
  fullResolutionRoi?: boolean;
  untrimmedFraming?: boolean;
  freqSepView?: FreqSepSoloView;
  includeSemanticMask?: boolean;
  includeClothingMask?: boolean;
  delivery?: "inline" | "url";
  signal?: AbortSignal;
}

function resolvePreviewMediaUrl(url: string | null | undefined): string | null | undefined {
  if (!url) return url;
  if (url.startsWith("data:") || url.startsWith("blob:") || url.startsWith("http://") || url.startsWith("https://")) {
    return url;
  }
  if (url.startsWith("/")) {
    return `${getApiBaseUrl()}${url}`;
  }
  return url;
}

export async function previewEdits(
  inputPath: string,
  recipe: WorkbenchRecipe,
  options?: PortraitMask | PreviewEditsOptions,
): Promise<EditPreview> {
  const opts: PreviewEditsOptions =
    typeof options === "string" ? { portraitMask: options } : (options ?? {});
  const params = new URLSearchParams();
  if (opts.includeSemanticMask === false) {
    params.set("include_semantic_mask", "false");
  }
  if (opts.includeClothingMask) params.set("include_clothing_mask", "true");
  if (opts.delivery === "url") {
    params.set("delivery", "url");
  }
  const qs = params.toString();
  const endpoint = qs ? `/edit/preview?${qs}` : "/edit/preview";
  const remoteAsset = await resolveRemoteAssetForPath(
    inputPath,
    opts.fullResolutionRoi ? "original" : "proxy_2k",
  );
  const res = await requestJson<EditPreview>(endpoint, {
    method: "POST",
    signal: opts.signal,
    body: JSON.stringify({
      ...recipe,
      input_path: remoteAsset ? "" : inputPath,
      ...(remoteAsset ? { asset: remoteAsset } : {}),
      portrait_mask: opts.portraitMask,
      local_mask_layer_id: opts.localMaskLayerId,
      crop_rect: opts.cropRect,
      full_resolution_roi: opts.fullResolutionRoi ?? false,
      untrimmed_framing: opts.untrimmedFraming ?? false,
      freq_sep_view: opts.freqSepView ?? "composite",
    }),
  });
  return {
    ...res,
    before: resolvePreviewMediaUrl(res.before) ?? res.before,
    after: resolvePreviewMediaUrl(res.after) ?? res.after,
    semantic_mask: resolvePreviewMediaUrl(res.semantic_mask) ?? null,
    clothing_mask: resolvePreviewMediaUrl(res.clothing_mask) ?? null,
    portrait_mask: resolvePreviewMediaUrl(res.portrait_mask) ?? null,
    local_mask: resolvePreviewMediaUrl(res.local_mask) ?? null,
    active_color_match_mask: resolvePreviewMediaUrl(res.active_color_match_mask) ?? null,
  };
}

export function fetchPreviewSemanticMask(
  inputPath: string,
  recipe: WorkbenchRecipe,
  maskKey: string,
  signal?: AbortSignal,
): Promise<{ semantic_mask: string | null }> {
  return requestJson("/edit/semantic-mask", {
    method: "POST",
    signal,
    body: JSON.stringify({ ...recipe, input_path: inputPath, semantic_mask_key: maskKey }),
  });
}

export function predictInteractiveMask(
  payload: InteractiveMaskRequest,
  signal?: AbortSignal,
): Promise<InteractiveMaskResponse> {
  return requestJson<InteractiveMaskResponse>("/api/preview/interactive-mask", {
    method: "POST",
    signal,
    body: JSON.stringify(payload),
  });
}

export function prefetchPreview(
  inputPath: string,
  options?: {
    preset?: string;
    warmStage1?: boolean;
    signal?: AbortSignal;
  },
): Promise<PreviewPrefetchResponse> {
  return requestJson<PreviewPrefetchResponse>("/api/preview/prefetch", {
    method: "POST",
    signal: options?.signal,
    body: JSON.stringify({
      input_path: inputPath,
      ...(options?.preset ? { preset: options.preset } : {}),
      warm_stage1: options?.warmStage1 ?? false,
    }),
  });
}

export async function sampleLocalColor(
  inputPath: string,
  recipe: WorkbenchRecipe,
  layerId: string,
  point: SourcePoint,
  fullResolutionRoi = false,
  signal?: AbortSignal,
): Promise<[number, number, number]> {
  const remoteAsset = await resolveRemoteAssetForPath(inputPath, fullResolutionRoi ? "original" : "proxy_2k");
  if (signal?.aborted) throw new DOMException("Aborted", "AbortError");
  const { target_rgb: rgb } = await requestJson<{ target_rgb: [number, number, number] }>(
    "/edit/sample-local-color",
    {
      method: "POST",
      signal,
      body: JSON.stringify({
        ...recipe,
        input_path: remoteAsset ? "" : inputPath,
        ...(remoteAsset ? { asset: remoteAsset } : {}),
        local_mask_layer_id: layerId,
        full_resolution_roi: fullResolutionRoi,
        point,
      }),
    },
  );
  if (!Array.isArray(rgb) || rgb.length !== 3 || !rgb.every((v) => Number.isFinite(v) && v >= 0 && v <= 1)) {
    throw new Error(tr("client.invalidSamplePickTheColorAgain"));
  }
  return rgb;
}

export function sampleWhiteBalance(
  inputPath: string,
  recipe: WorkbenchRecipe,
  point: SourcePoint,
  space: "source" | "framed" = "framed",
  signal?: AbortSignal,
): Promise<WhiteBalanceSampleResponse> {
  return requestJson<WhiteBalanceSampleResponse>("/edit/sample-white-balance", {
    method: "POST",
    signal,
    body: JSON.stringify({
      ...recipe,
      input_path: inputPath,
      point,
      space,
    }),
  });
}

export function analyzeAutoPilot(
  inputPath: string,
  signal?: AbortSignal,
  cleanupId?: string | null,
): Promise<AutoPilotResponse> {
  return requestJson<AutoPilotResponse>("/api/edit/autopilot", {
    method: "POST",
    signal,
    body: JSON.stringify({ input_path: inputPath, cleanup_id: cleanupId ?? undefined }),
  });
}

export function analyzeAutoUpright(
  inputPath: string,
  signal?: AbortSignal,
  cleanupId?: string | null,
): Promise<AutoUprightResponse> {
  return requestJson<AutoUprightResponse>("/api/edit/auto-upright", {
    method: "POST",
    signal,
    body: JSON.stringify({ input_path: inputPath, cleanup_id: cleanupId ?? undefined }),
  });
}

export function exportColorMatchLut(params: {
  color_match: ColorMatchSettings;
  source_recipe?: Pick<WorkbenchRecipe, "preset" | "strength_overrides" | "adjustments" | "face_edits">;
  input_path?: string | null;
  name?: string;
  save_to_library?: boolean;
}): Promise<ExportColorMatchLutResponse> {
  const source = params.input_path?.trim() ? params.source_recipe : undefined;
  return requestJson<ExportColorMatchLutResponse>("/api/color-match/export-lut", {
    method: "POST",
    body: JSON.stringify({
      color_match: params.color_match,
      input_path: params.input_path ?? null,
      source_recipe: source ? {
        preset: source.preset,
        strength_overrides: source.strength_overrides,
        adjustments: source.adjustments,
        face_edits: source.face_edits,
      } : undefined,
      name: params.name,
      save_to_library: params.save_to_library ?? true,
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

export function cancelJob(jobId: string): Promise<BatchJobStatus> {
  return requestJson<BatchJobStatus>(`/jobs/${encodeURIComponent(jobId)}/cancel`, {
    method: "POST",
  });
}

export function retryJob(jobId: string): Promise<BatchJobStatus> {
  return requestJson<BatchJobStatus>(`/jobs/${encodeURIComponent(jobId)}/retry`, {
    method: "POST",
  });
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
  return appendSessionTokenQuery(
    `${getApiBaseUrl()}/files/preview?path=${encodeURIComponent(filePath)}${size}`,
  );
}

export function getEyeCropUrl(
  filePath: string,
  box: readonly [number, number, number, number],
  maxEdge = 360,
): string {
  const [x, y, w, h] = box;
  return appendSessionTokenQuery(
    `${getApiBaseUrl()}/api/culling/eye-crop?path=${encodeURIComponent(filePath)}`
    + `&x=${x}&y=${y}&w=${w}&h=${h}&max_edge=${maxEdge}`,
  );
}

export interface AnalyzeCullingOptions {
  folder?: string;
  paths?: string[];
  recursive?: boolean;
  maxImages?: number;
  asyncMode?: boolean;
  onProgress?: (progress: { completed: number; total: number; currentFile: string | null }) => void;
  signal?: AbortSignal;
}

export async function analyzeCulling(options: AnalyzeCullingOptions): Promise<CullAnalyzeReport> {
  const useAsync = options.asyncMode ?? Boolean(options.onProgress);
  const res = await requestJson<CullAnalyzeReport | CullAnalyzeJobStatus>("/api/culling/analyze", {
    method: "POST",
    signal: options.signal,
    body: JSON.stringify({
      folder: options.folder,
      paths: options.paths,
      recursive: options.recursive ?? false,
      max_images: options.maxImages,
      async_mode: useAsync,
    }),
  });

  if ("photos" in res && "groups" in res) {
    return res;
  }

  let status = res;
  options.onProgress?.({
    completed: status.completed,
    total: status.total,
    currentFile: status.current_file,
  });

  while (status.status !== "completed") {
    if (status.status === "failed") {
      throw new Error(status.error || tr("client.aiCullingFailed"));
    }
    if (options.signal?.aborted) {
      throw new DOMException("Aborted", "AbortError");
    }
    await new Promise((resolve) => setTimeout(resolve, 140));
    status = await requestJson<CullAnalyzeJobStatus>(
      `/api/culling/jobs/${encodeURIComponent(status.job_id)}`,
      { signal: options.signal },
    );
    options.onProgress?.({
      completed: status.completed,
      total: status.total,
      currentFile: status.current_file,
    });
  }

  if (!status.report) {
    throw new Error(tr("client.noAiCullingResults"));
  }
  return status.report;
}

export const MAX_CULL_APPLY_BATCH = 2000;

export async function applyCullingStrategy(params: {
  analyses?: PhotoCullAnalysis[];
  folder?: string;
  paths?: string[];
  recursive?: boolean;
  strategy: CullStrategy;
  currentCulling?: Record<string, CullingDecisionSnapshot>;
  scoreThreshold?: number;
  overwriteManual?: boolean;
}): Promise<CullApplyResponse> {
  if (params.analyses && params.analyses.length > MAX_CULL_APPLY_BATCH) {
    const merged: CullApplyResponse = {
      strategy: params.strategy,
      updated: {},
      previous_snapshot: {},
      applied_count: 0,
      kept_count: 0,
      rejected_count: 0,
    };
    for (let offset = 0; offset < params.analyses.length; offset += MAX_CULL_APPLY_BATCH) {
      const batch = params.analyses.slice(offset, offset + MAX_CULL_APPLY_BATCH);
      const batchCulling: Record<string, CullingDecisionSnapshot> | undefined = params.currentCulling
        ? Object.fromEntries(
            batch
              .map((item) => [item.path, params.currentCulling?.[item.path]] as const)
              .filter((entry): entry is [string, CullingDecisionSnapshot] => Boolean(entry[1])),
          )
        : undefined;
      const partial = await applyCullingStrategy({
        ...params,
        analyses: batch,
        currentCulling: batchCulling,
      });
      Object.assign(merged.updated, partial.updated);
      Object.assign(merged.previous_snapshot, partial.previous_snapshot);
      merged.applied_count += partial.applied_count;
      merged.kept_count += partial.kept_count;
      merged.rejected_count += partial.rejected_count;
    }
    return merged;
  }

  return requestJson<CullApplyResponse>("/api/culling/apply", {
    method: "POST",
    body: JSON.stringify({
      analyses: params.analyses,
      folder: params.folder,
      paths: params.paths,
      recursive: params.recursive ?? false,
      strategy: params.strategy,
      current_culling: params.currentCulling,
      score_threshold: params.scoreThreshold ?? 75,
      overwrite_manual: params.overwriteManual ?? false,
    }),
  });
}

export interface JobSocketHandle {
  close: () => void;
}

const TERMINAL_JOB_STATES = new Set(["completed", "partial_failed", "failed", "cancelled"]);

export function connectJobWebSocket(
  jobId: string,
  onUpdate: (job: BatchJobStatus) => void,
  onClose?: () => void
): JobSocketHandle {
  let closedByCaller = false;
  let reachedTerminal = false;
  let reconnectAttempts = 0;
  let reconnectTimer: ReturnType<typeof setTimeout> | null = null;
  let activeWs: WebSocket | null = null;
  const maxReconnects = 5;

  const openSocket = () => {
    if (closedByCaller || reachedTerminal) return;
    const wsUrl = appendSessionTokenQuery(
      `${toWsBaseUrl(getApiBaseUrl())}/ws/jobs/${encodeURIComponent(jobId)}`,
    );
    const ws = new WebSocket(wsUrl);
    activeWs = ws;
    ws.onmessage = (event) => {
      if (closedByCaller) return;
      try {
        const data = JSON.parse(event.data as string) as BatchJobStatus & { error?: string };
        if (data && data.job_id) {
          reconnectAttempts = 0;
          if (TERMINAL_JOB_STATES.has(data.status)) {
            reachedTerminal = true;
          }
          onUpdate(data);
        } else if (data && typeof data.error === "string" && data.error) {
          reachedTerminal = true;
          ws.close();
        }
      } catch {
        // ignore malformed frames
      }
    };
    ws.onclose = () => {
      if (closedByCaller) return;
      if (reachedTerminal) {
        onClose?.();
        return;
      }
      if (reconnectAttempts < maxReconnects) {
        reconnectAttempts += 1;
        const delayMs = Math.min(8000, 600 * (2 ** (reconnectAttempts - 1)));
        reconnectTimer = setTimeout(() => {
          reconnectTimer = null;
          if (closedByCaller || reachedTerminal) return;
          if (isTauri()) {
            void getNativeBackendStatus().finally(() => {
              if (!closedByCaller && !reachedTerminal) {
                openSocket();
              }
            });
          } else {
            openSocket();
          }
        }, delayMs);
        return;
      }
      listJobs()
        .then((jobs) => {
          if (closedByCaller) return;
          const found = jobs.find((item) => item.job_id === jobId);
          if (found) onUpdate(found);
        })
        .catch(() => {})
        .finally(() => {
          if (!closedByCaller) onClose?.();
        });
    };
  };

  openSocket();

  return {
    close: () => {
      closedByCaller = true;
      if (reconnectTimer !== null) {
        clearTimeout(reconnectTimer);
        reconnectTimer = null;
      }
      activeWs?.close();
    },
  };
}

export interface TetherStartOptions {
  autoGrade?: boolean;
  autoAdvance?: boolean;
  livePreset?: string | null;
  liveRecipe?: Pick<WorkbenchRecipe, "preset" | "strength_overrides" | "adjustments" | "face_edits"> | null;
}

export function startTetherSession(
  watchDir: string,
  sessionDir: string,
  recursive: boolean,
  options?: TetherStartOptions,
): Promise<TetherSession> {
  return requestJson<TetherSession>("/tether/sessions", {
    method: "POST",
    body: JSON.stringify({
      watch_dir: watchDir,
      session_dir: sessionDir,
      recursive,
      auto_grade: options?.autoGrade ?? false,
      auto_advance: options?.autoAdvance ?? true,
      ...(options?.livePreset ? { live_preset: options.livePreset } : {}),
      ...(options?.liveRecipe ? { live_recipe: options.liveRecipe } : {}),
    }),
  });
}

export function updateTetherSessionSettings(
  sessionId: string,
  options: TetherStartOptions,
): Promise<TetherSession> {
  return requestJson<TetherSession>(`/tether/sessions/${encodeURIComponent(sessionId)}/settings`, {
    method: "PATCH",
    body: JSON.stringify({
      ...(options.autoGrade !== undefined ? { auto_grade: options.autoGrade } : {}),
      ...(options.autoAdvance !== undefined ? { auto_advance: options.autoAdvance } : {}),
      ...(options.livePreset !== undefined ? { live_preset: options.livePreset } : {}),
      ...(options.liveRecipe !== undefined ? { live_recipe: options.liveRecipe } : {}),
    }),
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

export function getFtpTetherStatus(): Promise<FtpTetherStatus> {
  return requestJson<FtpTetherStatus>("/tether/ftp/status");
}

export function startFtpTether(params?: {
  targetDir?: string;
  projectId?: string | null;
  port?: number;
  username?: string;
  password?: string;
}): Promise<FtpTetherStatus> {
  return requestJson<FtpTetherStatus>("/tether/ftp/start", {
    method: "POST",
    body: JSON.stringify({
      ...(params?.targetDir ? { target_dir: params.targetDir } : {}),
      ...(params?.projectId ? { project_id: params.projectId } : {}),
      ...(params?.port !== undefined ? { port: params.port } : {}),
      ...(params?.username ? { username: params.username } : {}),
      ...(params?.password ? { password: params.password } : {}),
    }),
  });
}

export function stopFtpTether(): Promise<FtpTetherStatus> {
  return requestJson<FtpTetherStatus>("/tether/ftp/stop", {
    method: "POST",
  });
}

export function connectTetherWebSocket(
  sessionId: string,
  onUpdate: (update: TetherUpdate) => void,
  onClose?: () => void,
): WebSocket {
  const ws = new WebSocket(
    appendSessionTokenQuery(
      `${toWsBaseUrl(getApiBaseUrl())}/ws/tether/${encodeURIComponent(sessionId)}`,
    ),
  );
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
  const wsUrl = appendSessionTokenQuery(`${toWsBaseUrl(getApiBaseUrl())}/ws/agent`);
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

export function fetchAccelerationStatus(): Promise<AccelerationStatus> {
  return requestJson<AccelerationStatus>("/api/system/acceleration");
}

export function checkAppUpdate(force = false): Promise<UpdateCheckResult> {
  const query = force ? "?force=true" : "";
  return requestJson<UpdateCheckResult>(`/api/system/update-check${query}`);
}

export function updateAccelerationConfig(payload: {
  tier_override?: TierMode;
  model_preference?: ModelPreference;
  execution_mode?: ExecutionMode;
  slot_overrides?: Partial<Record<CapabilitySlot, string | null>>;
  clear_slot_overrides?: boolean;
  download_mirror?: DownloadMirrorMode;
  commercial_only?: boolean;
}): Promise<AccelerationStatus> {
  return requestJson<AccelerationStatus>("/api/system/acceleration", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function unloadVramModels(modelId?: string): Promise<UnloadVramResponse> {
  return requestJson<UnloadVramResponse>("/api/system/acceleration/unload", {
    method: "POST",
    body: JSON.stringify(modelId ? { model_id: modelId } : {}),
  });
}

export function fetchCloudComputeConfig(): Promise<CloudComputeStatus> {
  return requestJson<CloudComputeStatus>("/api/system/cloud-compute");
}

export function updateCloudComputeConfig(payload: {
  enabled?: boolean;
  provider_kind?: CloudProviderKind;
  base_url?: string;
  token?: string;
  clear_token?: boolean;
  timeout_seconds?: number;
  fallback_to_local?: boolean;
}): Promise<CloudComputeStatus> {
  return requestJson<CloudComputeStatus>("/api/system/cloud-compute", {
    method: "PUT",
    body: JSON.stringify(payload),
  });
}

export function testCloudComputeConnection(payload?: {
  base_url?: string;
  token?: string;
  timeout_seconds?: number;
}): Promise<CloudComputeTestResult> {
  return requestJson<CloudComputeTestResult>("/api/system/cloud-compute/test", {
    method: "POST",
    body: JSON.stringify(payload ?? {}),
  });
}

export function fetchAIModels(): Promise<ModelsListResponse> {
  return requestJson<ModelsListResponse>("/api/models");
}

export function configurePersonalBeautyGRPO(bundlePath: string): Promise<PersonalBeautyGRPOStatus> {
  return requestJson("/api/models/personal/beautygrpo", {
    method: "PUT",
    body: JSON.stringify({ bundle_path: bundlePath }),
  });
}

export function comparePersonalBeautyGRPO(
  inputPath: string,
  { preset, strength_overrides, adjustments, face_edits }: WorkbenchRecipe,
): Promise<PersonalBeautyGRPOComparison> {
  return requestJson("/api/models/personal/beautygrpo/compare", {
    method: "POST",
    body: JSON.stringify({
      input_path: inputPath,
      adult_confirmed: true,
      preset,
      strength_overrides,
      adjustments,
      face_edits,
    }),
  });
}

export function fetchPersonalCatalog(params?: {
  commercialOnly?: boolean;
  cloudTier?: HardwareTier;
}): Promise<PersonalCatalogResponse> {
  const qs = new URLSearchParams();
  if (params?.commercialOnly) qs.set("commercial_only", "true");
  if (params?.cloudTier) qs.set("cloud_tier", params.cloudTier);
  const suffix = qs.toString() ? `?${qs.toString()}` : "";
  return requestJson<PersonalCatalogResponse>(`/api/models/personal/catalog${suffix}`);
}

export function fetchPersonalSdCppStatus(): Promise<SdCppEngineStatus> {
  return requestJson<SdCppEngineStatus>("/api/models/personal/sdcpp");
}

export function configurePersonalSdCpp(
  runtimeDir: string,
  weightsDir?: string,
): Promise<SdCppEngineStatus> {
  return requestJson<SdCppEngineStatus>("/api/models/personal/sdcpp", {
    method: "PUT",
    body: JSON.stringify({
      runtime_dir: runtimeDir,
      ...(weightsDir ? { weights_dir: weightsDir } : {}),
    }),
  });
}

export function comparePersonalSdCppRecipe(
  recipeId: string,
  inputPath: string,
  { preset, strength_overrides, adjustments, face_edits }: WorkbenchRecipe,
  options?: { prompt?: string; size?: number; steps?: number; seed?: number },
): Promise<PersonalBeautyGRPOComparison> {
  return requestJson<PersonalBeautyGRPOComparison>(
    `/api/models/personal/sdcpp/${encodeURIComponent(recipeId)}/compare`,
    {
      method: "POST",
      body: JSON.stringify({
        input_path: inputPath,
        adult_confirmed: true,
        preset,
        strength_overrides,
        adjustments,
        face_edits,
        ...options,
      }),
    },
  );
}

export function fetchPersonalCloudStatus(probe = true): Promise<PersonalCloudStatus> {
  return requestJson<PersonalCloudStatus>(`/api/models/personal/cloud?probe=${probe ? "true" : "false"}`);
}

export function configurePersonalCloud(
  baseUrl: string,
  token?: string,
): Promise<PersonalCloudStatus> {
  return requestJson<PersonalCloudStatus>("/api/models/personal/cloud", {
    method: "PUT",
    body: JSON.stringify({
      base_url: baseUrl,
      ...(token !== undefined ? { token } : {}),
    }),
  });
}

export function unloadPersonalCloudModels(
  modelId?: string,
): Promise<PersonalCloudUnloadResult> {
  return requestJson<PersonalCloudUnloadResult>("/api/models/personal/cloud/unload", {
    method: "POST",
    body: JSON.stringify(modelId ? { model_id: modelId } : {}),
  });
}

export function previewPersonalCloudSlot(
  slot: string,
  inputPath: string,
  options?: {
    modelId?: string;
    prompt?: string;
    strength?: number;
    steps?: number;
    seed?: number;
  },
): Promise<PersonalCloudPreviewResult> {
  return requestJson<PersonalCloudPreviewResult>(
    `/api/models/personal/cloud/slots/${encodeURIComponent(slot)}/preview`,
    {
      method: "POST",
      body: JSON.stringify({
        input_path: inputPath,
        ...(options?.modelId ? { model_id: options.modelId } : {}),
        ...(options?.prompt ? { prompt: options.prompt } : {}),
        ...(options?.strength !== undefined ? { strength: options.strength } : {}),
        ...(options?.steps !== undefined ? { steps: options.steps } : {}),
        ...(options?.seed !== undefined ? { seed: options.seed } : {}),
      }),
    },
  );
}

export function runPersonalGenerativeEdit(
  payload: PersonalGenerativeRunRequest,
  options?: { signal?: AbortSignal },
): Promise<PersonalGenerativeRunResult> {
  return requestJson<PersonalGenerativeRunResult>("/api/models/personal/generative/run", {
    method: "POST",
    body: JSON.stringify(payload),
    ...(options?.signal ? { signal: options.signal } : {}),
  });
}

export function selectCleanupRegion(
  source: CleanupSource, sha: string, point?: SourcePoint, signal?: AbortSignal,
): Promise<CleanupSelection> {
  return requestJson("/api/models/personal/generative/select", {
    method: "POST", body: JSON.stringify({ ...source, source_sha256: sha, point }), signal,
  });
}

export function loadCleanupBase(source: CleanupSource, signal?: AbortSignal): Promise<CleanupBase> {
  return requestJson("/api/models/personal/generative/base", {
    method: "POST", body: JSON.stringify(source), signal,
  });
}

export function applyCleanup(source: CleanupSource, resultId: string, signal?: AbortSignal): Promise<{ cleanup_id: string }> {
  return requestJson("/api/models/personal/generative/apply", {
    method: "POST", body: JSON.stringify({ ...source, result_id: resultId }), signal,
  });
}

export async function remapCleanupFaces(
  source: CleanupSource, nextId: string | null, edits: FaceEdit[], signal: AbortSignal,
): Promise<FaceEdit[]> {
  if (!edits.length) return [];
  const indices = await requestJson<number[]>("/api/models/personal/generative/remap-faces", {
    method: "POST", signal,
    body: JSON.stringify({ ...source, next_cleanup_id: nextId, face_indices: edits.map((e) => e.face_index) }),
  });
  if (indices.length !== edits.length || indices.some((idx) => !Number.isInteger(idx) || idx < 0)) {
    throw new Error(tr("client.couldNotVerifyPerPersonAssignments"));
  }
  return edits.map((edit, i) => ({ ...edit, face_index: indices[i] }));
}

export async function downloadPersonalGenerativePng(sourcePath: string, resultId: string): Promise<Blob> {
  const response = await requestResponse("/api/models/personal/generative/download-png", {
    method: "POST",
    body: JSON.stringify({ source_path: sourcePath, result_id: resultId }),
  });
  return response.blob();
}

export function savePersonalGenerativeLayer(
  payload: PersonalSaveLayerRequest,
): Promise<PersonalSaveLayerResult> {
  return requestJson<PersonalSaveLayerResult>("/api/models/personal/generative/save-layer", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function exportPersonalGenerativePsd(
  payload: PersonalExportPsdRequest,
): Promise<PersonalExportPsdResult> {
  return requestJson<PersonalExportPsdResult>("/api/models/personal/generative/export-psd", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function fetchPersonalDoctor(options?: {
  verifySha256?: boolean;
  probeCloud?: boolean;
}): Promise<PersonalDoctorReport> {
  const qs = new URLSearchParams();
  if (options?.verifySha256) qs.set("verify_sha256", "true");
  if (options?.probeCloud) qs.set("probe_cloud", "true");
  const suffix = qs.toString() ? `?${qs.toString()}` : "";
  return requestJson<PersonalDoctorReport>(`/api/models/personal/doctor${suffix}`);
}

export interface FoundationModelsStatus {
  all_installed: boolean;
  target_dir: string;
  total_size_bytes: number;
  models: Array<{
    id: string;
    filename: string;
    name: string;
    installed: boolean;
    local_path: string | null;
  }>;
  results?: Array<{
    id: string;
    filename: string;
    status: "already_installed" | "downloaded";
    local_path: string;
    sha256: string;
  }>;
}

export function fetchFoundationModels(): Promise<FoundationModelsStatus> {
  return requestJson<FoundationModelsStatus>("/api/models/foundation");
}

export function installFoundationModels(force = false): Promise<FoundationModelsStatus> {
  const query = force ? "?force=true" : "";
  return requestJson<FoundationModelsStatus>(`/api/models/install-foundation${query}`, {
    method: "POST",
  });
}

export function downloadAIModel(modelId: string, force = false): Promise<DownloadProgress> {
  return requestJson<DownloadProgress>("/api/models/download", {
    method: "POST",
    body: JSON.stringify({ model_id: modelId, force }),
  });
}

export function installRecommendedPack(
  tier?: HardwareTier,
  commercialOnly?: boolean,
  options?: { includeHeavyGenerative?: boolean },
): Promise<{ tasks: DownloadProgress[] }> {
  const body: Record<string, unknown> = {};
  if (tier) body.tier = tier;
  if (commercialOnly !== undefined) body.commercial_only = commercialOnly;
  if (options?.includeHeavyGenerative !== undefined) {
    body.include_heavy_generative = options.includeHeavyGenerative;
  }
  return requestJson<{ tasks: DownloadProgress[] }>("/api/models/install-recommended", {
    method: "POST",
    body: JSON.stringify(body),
  });
}

export function cancelAIModelDownloads(
  modelId?: string,
): Promise<{ cancelled: string[]; tasks: DownloadProgress[] }> {
  const body: Record<string, unknown> = {};
  if (modelId) body.model_id = modelId;
  return requestJson<{ cancelled: string[]; tasks: DownloadProgress[] }>("/api/models/cancel", {
    method: "POST",
    body: JSON.stringify(body),
  });
}

export function verifyAIModel(modelId: string): Promise<{
  model_id: string;
  installed: boolean;
  verified: boolean;
  expected_sha256?: string;
  actual_sha256?: string;
  size_bytes?: number;
  reason?: string;
}> {
  return requestJson(`/api/models/${encodeURIComponent(modelId)}/verify`, {
    method: "POST",
  });
}

export function deleteAIModel(modelId: string): Promise<{ model_id: string; deleted: boolean }> {
  return requestJson<{ model_id: string; deleted: boolean }>(
    `/api/models/${encodeURIComponent(modelId)}`,
    { method: "DELETE" },
  );
}

export async function precomputeEditMaps(inputPath: string): Promise<PrecomputeResponse> {
  const remoteAsset = await resolveRemoteAssetForPath(inputPath, "proxy_2k");
  return requestJson<PrecomputeResponse>("/api/edit/precompute", {
    method: "POST",
    body: JSON.stringify(
      remoteAsset ? { input_path: "", asset: remoteAsset } : { input_path: inputPath },
    ),
  });
}

export function fetchAutoLensProfile(
  inputPath: string,
  signal?: AbortSignal,
): Promise<{ exif: PhotoExifSummary; profile: LensProfileMatch }> {
  return requestJson<{ exif: PhotoExifSummary; profile: LensProfileMatch }>(
    "/api/edit/lens-profile",
    {
      method: "POST",
      signal,
      body: JSON.stringify({ input_path: inputPath }),
    },
  );
}

export function fetchIdPhotoSpecs(): Promise<IdPhotoSpecsCatalog> {
  return requestJson<IdPhotoSpecsCatalog>("/api/id-photo/specs");
}

export function autoFrameIdPhoto(
  payload: {
    input_path: string;
    spec_id: string;
    auto_straighten?: boolean;
    backdrop_color?: string | null;
  },
  signal?: AbortSignal,
): Promise<IdPhotoAutoFrameResult> {
  return requestJson<IdPhotoAutoFrameResult>("/api/id-photo/auto-frame", {
    method: "POST",
    signal,
    body: JSON.stringify({
      input_path: payload.input_path,
      spec_id: payload.spec_id,
      auto_straighten: payload.auto_straighten ?? true,
      ...(payload.backdrop_color ? { backdrop_color: payload.backdrop_color } : {}),
    }),
  });
}

export function exportIdPhotoSheet(payload: {
  input_path: string;
  output_dir: string;
  recipe: WorkbenchRecipe;
  spec_id: string;
  sheet_id: string;
  cut_guides?: boolean;
  export_format?: IdPhotoExportFormat;
}): Promise<IdPhotoExportResult> {
  const { recipe } = payload;
  return requestJson<IdPhotoExportResult>("/api/id-photo/export-sheet", {
    method: "POST",
    body: JSON.stringify({
      input_path: payload.input_path,
      output_dir: payload.output_dir,
      spec_id: payload.spec_id,
      sheet_id: payload.sheet_id,
      cut_guides: payload.cut_guides ?? true,
      export_format: payload.export_format ?? "jpg",
      preset: recipe.preset,
      strength_overrides: recipe.strength_overrides,
      adjustments: recipe.adjustments,
      face_edits: recipe.face_edits,
      color_match: recipe.color_match ?? null,
    }),
  });
}

export function exportSocialCard(payload: {
  input_path: string;
  recipe: WorkbenchRecipe;
  mode: "art_frame" | "before_after";
  output_dir?: string | null;
  preview_only?: boolean;
  preview_max_edge?: number;
}): Promise<SocialCardExportResponse> {
  const { recipe } = payload;
  return requestJson<SocialCardExportResponse>("/api/export/social-card", {
    method: "POST",
    body: JSON.stringify({
      ...recipe,
      input_path: payload.input_path,
      mode: payload.mode,
      output_dir: payload.output_dir ?? null,
      preview_only: payload.preview_only ?? true,
      preview_max_edge: payload.preview_max_edge ?? 1200,
    }),
  });
}

export function fetchPresetsV2(params?: {
  kind?: PresetKind;
  category?: string;
  source?: string;
  tag?: string;
  include_builtin?: boolean;
}): Promise<PresetV2ListResponse> {
  const search = new URLSearchParams();
  if (params?.kind) search.set("kind", params.kind);
  if (params?.category) search.set("category", params.category);
  if (params?.source) search.set("source", params.source);
  if (params?.tag) search.set("tag", params.tag);
  if (params?.include_builtin !== undefined) {
    search.set("include_builtin", String(params.include_builtin));
  }
  const qs = search.toString();
  return requestJson<PresetV2ListResponse>(`/api/presets/v2${qs ? `?${qs}` : ""}`);
}

export function createPresetV2(payload: PresetV2CreatePayload): Promise<PresetV2> {
  return requestJson<PresetV2>("/api/presets/v2", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function updatePresetV2(presetId: string, payload: PresetV2UpdatePayload): Promise<PresetV2> {
  const encoded = presetId.split("/").map(encodeURIComponent).join("/");
  return requestJson<PresetV2>(`/api/presets/v2/${encoded}`, {
    method: "PUT",
    body: JSON.stringify(payload),
  });
}

export function deletePresetV2(presetId: string): Promise<{ deleted: boolean; id: string }> {
  const encoded = presetId.split("/").map(encodeURIComponent).join("/");
  return requestJson<{ deleted: boolean; id: string }>(`/api/presets/v2/${encoded}`, {
    method: "DELETE",
  });
}

export function rescanPresetsV2(): Promise<PresetV2ListResponse> {
  return requestJson<PresetV2ListResponse>("/api/presets/v2/rescan", {
    method: "POST",
  });
}

export function migrateLegacyPresetsV2(entries: Array<{
  id?: string;
  name: string;
  category?: string;
  favorite?: boolean;
  thumbnail?: string;
  created_at?: string;
  updated_at?: string;
  recipe: unknown;
}>): Promise<LegacyMigrationResponse> {
  return requestJson<LegacyMigrationResponse>("/api/presets/v2/migrate-legacy", {
    method: "POST",
    body: JSON.stringify({ entries }),
  });
}

export async function exportPresetPackV2(
  presetIds: string[],
  packName = "portrait-craft-pack",
): Promise<Blob> {
  const response = await requestResponse("/api/presets/v2/export-pack", {
    method: "POST",
    body: JSON.stringify({ preset_ids: presetIds, pack_name: packName }),
  });
  return response.blob();
}

export async function importPresetPackV2(zipData: ArrayBuffer | Blob): Promise<PresetPackImportResponse> {
  return requestJson<PresetPackImportResponse>("/api/presets/v2/import-pack", {
    method: "POST",
    headers: { "Content-Type": "application/zip" },
    body: zipData,
  });
}

export async function importCommercialPresetsV2(files: File[]): Promise<PresetBatchImportResponse> {
  const form = new FormData();
  for (const file of files) {
    const relativeName =
      ((file as File & { webkitRelativePath?: string }).webkitRelativePath || "").trim() || file.name;
    form.append("files", file, relativeName);
  }
  return requestJson<PresetBatchImportResponse>("/api/presets/v2/import", {
    method: "POST",
    body: form,
  });
}

export function fetchSupportedImportFormats(): Promise<{
  extensions: string[];
  max_batch_files: number;
  ecosystems: Array<{ id: string; label: string; extensions: string[] }>;
}> {
  return requestJson("/api/presets/v2/import/formats");
}

export function encodePresetShareCodeV2(payload: {
  preset_id?: string;
  preset?: PresetV2CreatePayload;
}): Promise<CommunityPublishBundle> {
  return requestJson<CommunityPublishBundle>("/api/presets/v2/share-code/encode", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function previewCommunityInstallV2(payload: {
  code?: string;
  url?: string;
  deep_link?: string;
  expected_sha256?: string;
}): Promise<CommunityInstallPreview> {
  return requestJson<CommunityInstallPreview>("/api/presets/v2/share-code/decode", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function confirmCommunityInstallV2(payload: {
  code?: string;
  url?: string;
  deep_link?: string;
  expected_sha256?: string;
}): Promise<CommunityInstallResponse> {
  return requestJson<CommunityInstallResponse>("/api/presets/v2/community/install", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function fetchCommunityCatalogV2(refresh = false): Promise<CommunityCatalogResponse> {
  return requestJson<CommunityCatalogResponse>(
    `/api/presets/v2/community/catalog${refresh ? "?refresh=true" : ""}`,
  );
}

export function listCommunityFeedsV2(): Promise<{ count: number; feeds: CommunityFeedSubscription[] }> {
  return requestJson("/api/presets/v2/community/feeds");
}

export function subscribeCommunityFeedV2(
  url: string,
  name?: string,
): Promise<{ feed: CommunityFeedSubscription; entries_count: number }> {
  return requestJson("/api/presets/v2/community/feeds", {
    method: "POST",
    body: JSON.stringify({ url, ...(name ? { name } : {}) }),
  });
}

export function unsubscribeCommunityFeedV2(feedId: string): Promise<{ deleted: boolean; id: string }> {
  return requestJson(`/api/presets/v2/community/feeds/${encodeURIComponent(feedId)}`, {
    method: "DELETE",
  });
}

export function fetchPresetV2Thumbnails(
  inputPath: string,
  presetIds: string[],
  maxEdge = 160,
): Promise<PresetThumbnailsResponse> {
  return requestJson<PresetThumbnailsResponse>("/api/presets/v2/thumbnails", {
    method: "POST",
    body: JSON.stringify({
      input_path: inputPath,
      preset_ids: presetIds,
      max_edge: maxEdge,
    }),
  });
}

export function getHaldClutDownloadUrl(level: 6 | 8 = 6, markers = true): string {
  return appendSessionTokenQuery(
    `${getApiBaseUrl()}/api/presets/v2/migration/hald-clut?level=${level}&markers=${markers ? "true" : "false"}`,
  );
}

export async function downloadHaldClutBlob(level: 6 | 8 = 6, markers = true): Promise<Blob> {
  const response = await requestResponse(
    `/api/presets/v2/migration/hald-clut?level=${level}&markers=${markers ? "true" : "false"}`,
  );
  return response.blob();
}

export async function extractHaldClutPreset(params: {
  file: File;
  name?: string;
  targetSize?: number;
  decomposeWhitebox?: boolean;
  keepResidualLut?: boolean;
  save?: boolean;
}): Promise<HaldExtractResponse> {
  const form = new FormData();
  form.append("file", params.file, params.file.name || "graded-hald.png");
  if (params.name?.trim()) form.append("name", params.name.trim());
  form.append("target_size", String(params.targetSize ?? 33));
  form.append("decompose_whitebox", String(params.decomposeWhitebox ?? true));
  form.append("keep_residual_lut", String(params.keepResidualLut ?? true));
  form.append("save", String(params.save ?? true));

  return requestJson<HaldExtractResponse>("/api/presets/v2/migration/hald-clut/extract", {
    method: "POST",
    body: form,
  });
}

export function decomposeLutAsset(params: {
  assetId: string;
  name?: string;
  keepResidualLut?: boolean;
  save?: boolean;
}): Promise<LutDecomposeResponse> {
  return requestJson<LutDecomposeResponse>("/api/presets/v2/migration/decompose-lut", {
    method: "POST",
    body: JSON.stringify({
      asset_id: params.assetId,
      ...(params.name?.trim() ? { name: params.name.trim() } : {}),
      keep_residual_lut: params.keepResidualLut ?? true,
      save: params.save ?? true,
    }),
  });
}

export async function inferPresetsFromImagePair(params: {
  before: File;
  after: File;
  mode?: PairInferMode;
  childSafe?: boolean;
  namePrefix?: string;
  save?: boolean;
}): Promise<PairInferResponse> {
  const form = new FormData();
  form.append("before", params.before, params.before.name || "before.jpg");
  form.append("after", params.after, params.after.name || "after.jpg");
  form.append("mode", params.mode ?? "both");
  form.append("child_safe", String(params.childSafe ?? false));
  if (params.namePrefix?.trim()) form.append("name_prefix", params.namePrefix.trim());
  form.append("save", String(params.save ?? false));

  return requestJson<PairInferResponse>("/api/presets/v2/migration/pair-infer", {
    method: "POST",
    body: form,
  });
}

export async function parseCommercialPanel(params: {
  screenshot?: File | null;
  recipeText?: string;
  software?: CommercialSoftwareProfile;
  childSafe?: boolean;
  presetName?: string;
  save?: boolean;
}): Promise<PanelParseResponse> {
  const form = new FormData();
  if (params.screenshot) {
    form.append("screenshot", params.screenshot, params.screenshot.name || "panel.png");
  }
  form.append("recipe_text", params.recipeText ?? "");
  form.append("software", params.software ?? "pixcake");
  form.append("child_safe", String(params.childSafe ?? false));
  if (params.presetName?.trim()) form.append("preset_name", params.presetName.trim());
  form.append("save", String(params.save ?? false));

  return requestJson<PanelParseResponse>("/api/presets/v2/migration/panel-parse", {
    method: "POST",
    body: form,
  });
}

export function fetchCommercialParamMap(): Promise<CommercialParamMap> {
  return requestJson<CommercialParamMap>("/api/presets/v2/migration/param-map");
}

export function fetchTelemetrySettings(): Promise<TelemetryStatusResponse> {
  return requestJson<TelemetryStatusResponse>("/api/settings/telemetry");
}

export function updateTelemetrySettings(patch: TelemetryConfigUpdate): Promise<TelemetryStatusResponse> {
  return requestJson<TelemetryStatusResponse>("/api/settings/telemetry", {
    method: "PUT",
    body: JSON.stringify(patch),
  });
}

export function testTelemetryServer(payload: {
  endpoint_url?: string;
  api_key?: string;
}): Promise<TelemetryConnectionTestResponse> {
  return requestJson<TelemetryConnectionTestResponse>("/api/settings/telemetry/test", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function flushTelemetryQueue(): Promise<{
  uploaded: number;
  failed: number;
  error: string | null;
  deferred?: boolean;
  throttled?: boolean;
  retry_after_seconds?: number;
  dropped_oversized?: number;
  status: TelemetryStatusResponse;
}> {
  return requestJson("/api/settings/telemetry/flush", {
    method: "POST",
  });
}

export function clearTelemetryQueue(): Promise<TelemetryStatusResponse> {
  return requestJson<TelemetryStatusResponse>("/api/settings/telemetry/queue", {
    method: "DELETE",
  });
}

export function swapBurstOpenEyes(
  payload: BurstEyeSwapRequest,
  signal?: AbortSignal,
): Promise<BurstEyeSwapResponse> {
  return requestJson<BurstEyeSwapResponse>("/api/culling/swap-open-eyes", {
    method: "POST",
    body: JSON.stringify(payload),
    signal,
  });
}

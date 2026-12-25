import type { EditionInfoResponse, EditionKind, EditionPolicy } from "../types/api";

export type BuildBackendMode = "local_sidecar" | "lan_server" | "cloud_saas";

const BUILD_EDITION_RAW = String(import.meta.env.VITE_EDITION ?? "personal").trim().toLowerCase();
const BUILD_BACKEND_MODE_RAW = String(import.meta.env.VITE_BACKEND_MODE ?? "local_sidecar")
  .trim()
  .toLowerCase();
const BUILD_LOCKED_CLOUD_URL_RAW = String(import.meta.env.VITE_API_BASE_URL ?? "")
  .trim()
  .replace(/\/$/, "");

export const BUILD_EDITION: EditionKind =
  BUILD_EDITION_RAW === "commercial" ? "commercial" : "personal";

export const IS_COMMERCIAL_BUILD = BUILD_EDITION === "commercial";

/**
 * Compile-time locked backend topology chosen during packaging:
 * - `local_sidecar`: personal offline installer or standalone commercial offline build
 * - `lan_server`: commercial thin client built exclusively for studio LAN RTX 5090 servers
 * - `cloud_saas`: commercial thin client built exclusively for managed cloud SaaS endpoints
 */
export const BUILD_BACKEND_MODE: BuildBackendMode =
  BUILD_BACKEND_MODE_RAW === "lan_server" || BUILD_BACKEND_MODE_RAW === "cloud_saas"
    ? BUILD_BACKEND_MODE_RAW
    : "local_sidecar";

export const BUILD_LOCKED_CLOUD_URL: string = BUILD_LOCKED_CLOUD_URL_RAW;

let activeBackendModeOverride: BuildBackendMode | null = null;
let activeLockedCloudUrlOverride: string | null = null;

export function getLockedBackendMode(): BuildBackendMode {
  return activeBackendModeOverride ?? BUILD_BACKEND_MODE;
}

export function getBuildLockedCloudUrl(): string {
  return activeLockedCloudUrlOverride ?? BUILD_LOCKED_CLOUD_URL;
}

export function isRemoteOnlyBuild(): boolean {
  const mode = getLockedBackendMode();
  return mode === "lan_server" || mode === "cloud_saas";
}

export function showLanServerConfigUi(): boolean {
  return getLockedBackendMode() === "lan_server";
}

export function showCloudServerStatusUi(): boolean {
  return getLockedBackendMode() === "cloud_saas";
}

const COMMERCIAL_POLICY_DEFAULT: EditionPolicy = {
  edition: "commercial",
  locked_by_build: IS_COMMERCIAL_BUILD,
  server_mode: BUILD_BACKEND_MODE === "cloud_saas" ? "api" : BUILD_BACKEND_MODE === "lan_server" ? "all-in-one" : "local",
  commercial_only_locked: true,
  allow_personal_routes: false,
  allow_personal_manifests: false,
  allow_fivek_micro_models: false,
  allow_experimental_generative: false,
  require_commercial_cloud_worker: true,
  data_provenance_strict: true,
};

const PERSONAL_POLICY_DEFAULT: EditionPolicy = {
  edition: "personal",
  locked_by_build: false,
  server_mode: "local",
  commercial_only_locked: false,
  allow_personal_routes: true,
  allow_personal_manifests: true,
  allow_fivek_micro_models: true,
  allow_experimental_generative: true,
  require_commercial_cloud_worker: false,
  data_provenance_strict: false,
};

let runtimePolicy: EditionPolicy = IS_COMMERCIAL_BUILD
  ? COMMERCIAL_POLICY_DEFAULT
  : PERSONAL_POLICY_DEFAULT;

/**
 * Sync runtime edition capabilities from backend `/api/edition`.
 * Build-time commercial builds can never be downgraded to personal by a server response.
 */
export function syncEditionPolicyFromBackend(info: EditionInfoResponse | null | undefined): EditionPolicy {
  if (!info?.policy) {
    return runtimePolicy;
  }
  if (IS_COMMERCIAL_BUILD) {
    runtimePolicy = {
      ...COMMERCIAL_POLICY_DEFAULT,
      server_mode: info.policy.server_mode ?? runtimePolicy.server_mode,
      locked_by_build: true,
    };
    return runtimePolicy;
  }
  runtimePolicy = { ...info.policy };
  return runtimePolicy;
}

export function getActiveEditionPolicy(): EditionPolicy {
  return runtimePolicy;
}

export function isCommercialEditionActive(): boolean {
  return IS_COMMERCIAL_BUILD || runtimePolicy.edition === "commercial" || runtimePolicy.commercial_only_locked;
}

export function allowPersonalUiFeatures(): boolean {
  return !isCommercialEditionActive() && runtimePolicy.allow_personal_routes;
}

export function allowExperimentalGenerativeUi(): boolean {
  return !isCommercialEditionActive() && runtimePolicy.allow_experimental_generative;
}

/** Test-only helper to reset edition & build-locked backend mode between unit tests. */
export function __resetEditionPolicyForTests(
  policy?: EditionPolicy,
  options?: { backendMode?: BuildBackendMode | null; cloudUrl?: string | null },
): void {
  activeBackendModeOverride = options?.backendMode ?? null;
  activeLockedCloudUrlOverride = options?.cloudUrl ?? null;
  runtimePolicy = policy
    ? { ...policy }
    : IS_COMMERCIAL_BUILD
      ? COMMERCIAL_POLICY_DEFAULT
      : PERSONAL_POLICY_DEFAULT;
}

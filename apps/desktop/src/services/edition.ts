import type { EditionInfoResponse, EditionKind, EditionPolicy } from "../types/api";

export type BuildBackendMode = "local_sidecar" | "lan_server" | "cloud_saas";

export const BUILD_EDITION: EditionKind = "personal";

export const IS_COMMERCIAL_BUILD = false;

/**
 * Unified open-source desktop client runs against the local sidecar backend.
 */
export const BUILD_BACKEND_MODE: BuildBackendMode = "local_sidecar";

export const BUILD_LOCKED_CLOUD_URL = "";

export function getLockedBackendMode(): BuildBackendMode {
  return BUILD_BACKEND_MODE;
}

export function getBuildLockedCloudUrl(): string {
  return BUILD_LOCKED_CLOUD_URL;
}

export function isRemoteOnlyBuild(): boolean {
  return false;
}

export function showLanServerConfigUi(): boolean {
  return false;
}

export function showCloudServerStatusUi(): boolean {
  return false;
}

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

let runtimePolicy: EditionPolicy = { ...PERSONAL_POLICY_DEFAULT };

/**
 * Sync server_mode metadata from backend `/api/edition` while keeping the unified
 * open-source personal capability flags enabled.
 */
export function syncEditionPolicyFromBackend(info: EditionInfoResponse | null | undefined): EditionPolicy {
  runtimePolicy = {
    ...PERSONAL_POLICY_DEFAULT,
    server_mode: info?.policy?.server_mode ?? runtimePolicy.server_mode,
  };
  return runtimePolicy;
}

export function getActiveEditionPolicy(): EditionPolicy {
  return runtimePolicy;
}

export function isCommercialEditionActive(): boolean {
  return false;
}

export function allowPersonalUiFeatures(): boolean {
  return true;
}

export function allowExperimentalGenerativeUi(): boolean {
  return true;
}

/** Test-only helper kept signature-compatible; always resets to unified personal local mode. */
export function __resetEditionPolicyForTests(
  _policy?: EditionPolicy,
  _options?: { backendMode?: BuildBackendMode | null; cloudUrl?: string | null },
): void {
  runtimePolicy = { ...PERSONAL_POLICY_DEFAULT };
}

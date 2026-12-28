import { afterEach, describe, expect, it, vi } from "vitest";
import {
  __setNativeSessionBindingForTests,
  configureBackendConnection,
  getApiBaseUrl,
  getBackendConnectionProfile,
} from "./client";
import {
  __resetEditionPolicyForTests,
  allowExperimentalGenerativeUi,
  allowPersonalUiFeatures,
  BUILD_BACKEND_MODE,
  BUILD_EDITION,
  getActiveEditionPolicy,
  getBuildLockedCloudUrl,
  getLockedBackendMode,
  IS_COMMERCIAL_BUILD,
  isCommercialEditionActive,
  isRemoteOnlyBuild,
  showCloudServerStatusUi,
  showLanServerConfigUi,
  syncEditionPolicyFromBackend,
} from "./edition";

describe("unified open-source personal edition policy", () => {
  afterEach(() => {
    vi.unstubAllEnvs();
    __resetEditionPolicyForTests();
    configureBackendConnection(null);
    __setNativeSessionBindingForTests(undefined, undefined);
  });

  it("uses the Store sidecar even when the build environment specifies a dev server", () => {
    vi.stubEnv("MODE", "microsoft-store");
    vi.stubEnv("VITE_API_BASE_URL", "https://example.invalid");
    expect(getApiBaseUrl()).toBe("http://127.0.0.1:8766");
    __setNativeSessionBindingForTests("http://127.0.0.1:19235", undefined);
    expect(getApiBaseUrl()).toBe("http://127.0.0.1:19235");
  });

  it("fixes build and runtime flags to unified personal open-source local mode", () => {
    expect(BUILD_EDITION).toBe("personal");
    expect(IS_COMMERCIAL_BUILD).toBe(false);
    expect(BUILD_BACKEND_MODE).toBe("local_sidecar");
    expect(getLockedBackendMode()).toBe("local_sidecar");
    expect(getBuildLockedCloudUrl()).toBe("");
    expect(isCommercialEditionActive()).toBe(false);
    expect(isRemoteOnlyBuild()).toBe(false);
    expect(showLanServerConfigUi()).toBe(false);
    expect(showCloudServerStatusUi()).toBe(false);
    expect(allowPersonalUiFeatures()).toBe(true);
    expect(allowExperimentalGenerativeUi()).toBe(true);
    expect(getActiveEditionPolicy()).toMatchObject({
      edition: "personal",
      locked_by_build: false,
      commercial_only_locked: false,
      allow_personal_routes: true,
      allow_personal_manifests: true,
      allow_fivek_micro_models: true,
      allow_experimental_generative: true,
      require_commercial_cloud_worker: false,
      data_provenance_strict: false,
    });
  });

  it("never locks out personal or experimental UI flags even if a legacy backend reports commercial", () => {
    const synced = syncEditionPolicyFromBackend({
      edition: "commercial",
      locked_by_build: true,
      server_mode: "all-in-one",
      version: "0.4.1",
      policy: {
        edition: "commercial",
        locked_by_build: true,
        server_mode: "all-in-one",
        commercial_only_locked: true,
        allow_personal_routes: false,
        allow_personal_manifests: false,
        allow_fivek_micro_models: false,
        allow_experimental_generative: false,
        require_commercial_cloud_worker: true,
        data_provenance_strict: true,
      },
    });

    expect(synced.edition).toBe("personal");
    expect(synced.commercial_only_locked).toBe(false);
    expect(synced.server_mode).toBe("all-in-one");
    expect(isCommercialEditionActive()).toBe(false);
    expect(allowPersonalUiFeatures()).toBe(true);
    expect(allowExperimentalGenerativeUi()).toBe(true);
  });

  it("keeps local_sidecar connection on localhost and ignores legacy remote topology overrides", () => {
    __resetEditionPolicyForTests(undefined, {
      backendMode: "lan_server",
      cloudUrl: "https://api.portraitcraft.cloud",
    });

    expect(getLockedBackendMode()).toBe("local_sidecar");
    expect(isRemoteOnlyBuild()).toBe(false);
    expect(showLanServerConfigUi()).toBe(false);
    expect(showCloudServerStatusUi()).toBe(false);
    expect(getBuildLockedCloudUrl()).toBe("");

    configureBackendConnection({
      baseUrl: "http://192.168.1.50:8765",
      token: "ignored-in-local-build",
    });
    expect(getBackendConnectionProfile().mode).toBe("local_sidecar");
    expect(getApiBaseUrl()).toBe("http://127.0.0.1:8765");
  });
});

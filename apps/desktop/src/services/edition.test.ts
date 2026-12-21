import { afterEach, describe, expect, it } from "vitest";
import {
  __setNativeSessionBindingForTests,
  configureBackendConnection,
  getApiBaseUrl,
  getBackendConnectionProfile,
  getSessionAuthHeaders,
} from "./client";
import {
  __resetEditionPolicyForTests,
  allowExperimentalGenerativeUi,
  allowPersonalUiFeatures,
  getLockedBackendMode,
  isCommercialEditionActive,
  isRemoteOnlyBuild,
  syncEditionPolicyFromBackend,
} from "./edition";

describe("edition policy and build-locked backend topology", () => {
  afterEach(() => {
    __resetEditionPolicyForTests();
    configureBackendConnection(null);
    __setNativeSessionBindingForTests(undefined, undefined);
  });

  it("syncs commercial policy from backend and disables personal/experimental UI flags", () => {
    expect(isCommercialEditionActive()).toBe(false);
    expect(allowPersonalUiFeatures()).toBe(true);
    expect(allowExperimentalGenerativeUi()).toBe(true);

    syncEditionPolicyFromBackend({
      edition: "commercial",
      locked_by_build: false,
      server_mode: "all-in-one",
      version: "0.4.0",
      policy: {
        edition: "commercial",
        locked_by_build: false,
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

    expect(isCommercialEditionActive()).toBe(true);
    expect(allowPersonalUiFeatures()).toBe(false);
    expect(allowExperimentalGenerativeUi()).toBe(false);
  });

  it("locks local_sidecar builds strictly to localhost and rejects cross-mode switching", () => {
    expect(getLockedBackendMode()).toBe("local_sidecar");
    expect(isRemoteOnlyBuild()).toBe(false);

    // Local builds ignore remote connection attempts
    configureBackendConnection({
      baseUrl: "http://192.168.1.50:8765",
      token: "ignored-in-local-build",
    });
    expect(getBackendConnectionProfile().mode).toBe("local_sidecar");
    expect(getApiBaseUrl()).toBe("http://127.0.0.1:8765");
  });

  it("configures LAN 5090 builds cleanly while refusing switches to cloud_saas", () => {
    __resetEditionPolicyForTests(undefined, { backendMode: "lan_server" });
    expect(isRemoteOnlyBuild()).toBe(true);

    expect(() =>
      configureBackendConnection({
        mode: "cloud_saas",
        baseUrl: "https://evil.example.com",
      }),
    ).toThrow(/构建期锁定/);

    configureBackendConnection({
      baseUrl: "http://192.168.1.50:8765/",
      token: "studio-5090-secret-token",
    });

    expect(getBackendConnectionProfile()).toEqual({
      mode: "lan_server",
      baseUrl: "http://192.168.1.50:8765",
      token: "studio-5090-secret-token",
    });
    expect(getApiBaseUrl()).toBe("http://192.168.1.50:8765");
    expect(getSessionAuthHeaders()).toEqual({
      Authorization: "Bearer studio-5090-secret-token",
      "X-Review-Admin-Token": "studio-5090-secret-token",
    });
  });

  it("locks cloud_saas build URL when VITE_API_BASE_URL is baked in at build time", () => {
    __resetEditionPolicyForTests(undefined, {
      backendMode: "cloud_saas",
      cloudUrl: "https://api.portraitcraft.cloud",
    });

    configureBackendConnection({
      baseUrl: "https://tampered.example.com",
      token: "cloud-user-jwt-token",
    });

    expect(getApiBaseUrl()).toBe("https://api.portraitcraft.cloud");
    expect(getBackendConnectionProfile().baseUrl).toBe("https://api.portraitcraft.cloud");
    expect(getSessionAuthHeaders().Authorization).toBe("Bearer cloud-user-jwt-token");
  });
});

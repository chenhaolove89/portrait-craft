import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";
import { BackendServerCard } from "./BackendServerCard";
import {
  configureBackendConnection,
  getApiBaseUrl,
  probeBackendServer,
} from "../services/client";
import { __resetEditionPolicyForTests } from "../services/edition";

describe("BackendServerCard — hidden in unified personal open-source builds", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    __resetEditionPolicyForTests();
    configureBackendConnection(null);
  });

  it("renders nothing in unified personal open-source builds", () => {
    const html = renderToStaticMarkup(<BackendServerCard />);
    expect(html).toBe("");
  });

  it("stays hidden even when legacy remote-mode test overrides are passed", () => {
    __resetEditionPolicyForTests(undefined, { backendMode: "lan_server" });
    expect(renderToStaticMarkup(<BackendServerCard />)).toBe("");

    __resetEditionPolicyForTests(undefined, {
      backendMode: "cloud_saas",
      cloudUrl: "https://api.portraitcraft.cloud",
    });
    expect(renderToStaticMarkup(<BackendServerCard />)).toBe("");
  });

  it("keeps probeBackendServer operational while local_sidecar base URL remains localhost", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url.endsWith("/api/edition")) {
        return new Response(
          JSON.stringify({
            edition: "personal",
            locked_by_build: false,
            server_mode: "all-in-one",
            version: "0.4.1",
            policy: {
              edition: "personal",
              locked_by_build: false,
              server_mode: "all-in-one",
              commercial_only_locked: false,
              allow_personal_routes: true,
              allow_personal_manifests: true,
              allow_fivek_micro_models: true,
              allow_experimental_generative: true,
              require_commercial_cloud_worker: false,
              data_provenance_strict: false,
            },
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.endsWith("/api/license/status")) {
        return new Response(
          JSON.stringify({
            enforced: false,
            valid: true,
            reason: "license_not_enforced",
            active_seats: 0,
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.endsWith("/api/assets/mounts")) {
        return new Response(
          JSON.stringify({ mounts: [{ name: "studio_raw", available: true, read_only: true }] }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.endsWith("/api/system/scheduler")) {
        return new Response(
          JSON.stringify({ max_concurrent: 1, active_count: 0, queued_total: 0, p0_preemptions: 3 }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response("{}", { status: 404 });
    });

    const probe = await probeBackendServer("http://192.168.1.88:8765/", "s".repeat(32));
    expect(probe.reachable).toBe(true);
    expect(probe.editionInfo?.edition).toBe("personal");
    expect(probe.nasMounts).toEqual([{ name: "studio_raw", available: true, read_only: true }]);

    configureBackendConnection({
      baseUrl: probe.baseUrl,
      token: "s".repeat(32),
    });
    expect(getApiBaseUrl()).toBe("http://127.0.0.1:8765");
  });
});

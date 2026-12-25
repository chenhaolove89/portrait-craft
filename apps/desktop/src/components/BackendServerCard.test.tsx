import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";
import { BackendServerCard } from "./BackendServerCard";
import {
  configureBackendConnection,
  getApiBaseUrl,
  probeBackendServer,
} from "../services/client";
import { __resetEditionPolicyForTests } from "../services/edition";

describe("BackendServerCard — build-locked topology without runtime mode switching", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    __resetEditionPolicyForTests();
    configureBackendConnection(null);
  });

  it("renders nothing in local_sidecar builds (Personal & Standalone Commercial)", () => {
    __resetEditionPolicyForTests(undefined, { backendMode: "local_sidecar" });
    const html = renderToStaticMarkup(<BackendServerCard />);
    expect(html).toBe("");
  });

  it("renders LAN 5090 configuration ONLY without any mode switcher in lan_server builds", () => {
    __resetEditionPolicyForTests(undefined, { backendMode: "lan_server" });
    const html = renderToStaticMarkup(<BackendServerCard />);
    expect(html).toContain("影楼局域网商业服务器连接");
    expect(html).toContain("局域网服务器地址");
    expect(html).not.toContain("本机引擎");
    expect(html).not.toContain("云端商业服务器");
  });

  it("locks baked cloud URL as read-only in cloud_saas builds", () => {
    __resetEditionPolicyForTests(undefined, {
      backendMode: "cloud_saas",
      cloudUrl: "https://api.portraitcraft.cloud",
    });
    const html = renderToStaticMarkup(<BackendServerCard />);
    expect(html).toContain("云端商业算力集群连接");
    expect(html).toContain("https://api.portraitcraft.cloud");
    expect(html).not.toContain("局域网服务器地址");
    expect(html).not.toContain("本机引擎");
  });

  it("probes LAN 5090 commercial server edition, license, NAS mounts, and priority scheduler", async () => {
    __resetEditionPolicyForTests(undefined, { backendMode: "lan_server" });
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url.endsWith("/api/edition")) {
        return new Response(
          JSON.stringify({
            edition: "commercial",
            locked_by_build: true,
            server_mode: "all-in-one",
            version: "0.4.0",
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
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.endsWith("/api/license/status")) {
        return new Response(
          JSON.stringify({
            enforced: true,
            valid: true,
            reason: "ok",
            customer: "Flagship Studio 5090",
            max_concurrent_seats: 8,
            active_seats: 2,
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
    expect(probe.editionInfo?.edition).toBe("commercial");
    expect(probe.license?.customer).toBe("Flagship Studio 5090");
    expect(probe.nasMounts).toEqual([{ name: "studio_raw", available: true, read_only: true }]);

    configureBackendConnection({
      baseUrl: probe.baseUrl,
      token: "s".repeat(32),
    });
    expect(getApiBaseUrl()).toBe("http://192.168.1.88:8765");
  });
});

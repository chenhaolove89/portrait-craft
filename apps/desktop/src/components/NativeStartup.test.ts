import { afterEach, describe, expect, it, vi } from "vitest";
import { setLanguage } from "../i18n";
import {
  __setNativeSessionBindingForTests,
  getSessionAuthHeaders,
  waitForNativeBackendStartup,
  type NativeBackendStatus,
} from "../services/client";
import { formatNativeStartupFailure } from "./DesktopProjectShell";

const running: NativeBackendStatus = {
  auto_started: true,
  managed_running: true,
  reachable: false,
  port: 58411,
  url: "http://127.0.0.1:58411",
  log_path: "sidecar.log",
};
const listening = { ...running, reachable: true };

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
  __setNativeSessionBindingForTests();
  setLanguage("zh-CN");
});

describe("native desktop startup", () => {
  it("allows a live engine to take 91.95s, then reports a port timeout at 120s", async () => {
    vi.useFakeTimers();
    const checkHealth = vi.fn();
    const result = waitForNativeBackendStartup({
      checkStatus: async () => running,
      pollIntervalMs: 1000,
      checkHealth,
    });
    const completed = vi.fn();
    void result.then(completed);
    await vi.advanceTimersByTimeAsync(91_950);
    expect(completed).not.toHaveBeenCalled();
    await vi.advanceTimersByTimeAsync(28_050);
    const failure = await result;
    expect(failure.kind).toBe("port-timeout");
    expect(checkHealth).not.toHaveBeenCalled();
    if (failure.kind !== "ready") {
      expect(formatNativeStartupFailure(failure)).toMatchObject({
        failedAtStep: 1, error: expect.stringContaining("120"),
      });
    }
  });

  it("does one simple loopback GET without sending the private API token", async () => {
    const fetchMock = vi.fn().mockResolvedValue(Response.json({ status: "ok", version: "0.4.2" }));
    vi.stubGlobal("fetch", fetchMock);
    const token = "x".repeat(64);
    const result = await waitForNativeBackendStartup({
      initialStatus: { ...listening, session_token: token },
    });
    expect(result).toEqual({ kind: "ready", version: "0.4.2" });
    expect(fetchMock).toHaveBeenCalledTimes(1);
    const [url, request] = fetchMock.mock.calls[0];
    expect(url).toBe(listening.url + "/health?fast=1");
    expect(request.headers).toEqual({ "Accept-Language": "zh-CN" });
    expect(getSessionAuthHeaders()["X-Review-Admin-Token"]).toBe(token);
  });

  it("distinguishes HTTP errors from port timeouts without displaying proxy response bodies", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response("private diagnostic", { status: 502 })));
    const result = await waitForNativeBackendStartup({ checkStatus: async () => listening });
    expect(result).toEqual({ kind: "health-failed", httpStatus: 502 });
    if (result.kind === "ready") throw new Error("Expected failure");
    const failure = formatNativeStartupFailure(result);
    expect(failure.failedAtStep).toBe(2);
    expect(failure.error).toContain("/health");
    expect(failure.error).toContain("HTTP 502");
    expect(failure.error).not.toContain("private diagnostic");
  });

  it.each(["blocked", "invalid"])("classifies a %s health response after the port opens", async (reason) => {
    vi.stubGlobal("fetch", reason === "blocked"
      ? vi.fn().mockRejectedValue(new TypeError("Load failed"))
      : vi.fn().mockImplementation(async () => Response.json({ status: "error" })));
    const result = await waitForNativeBackendStartup({ checkStatus: async () => listening, pollIntervalMs: 1 });
    expect(result.kind).toBe("health-failed");
    if (result.kind !== "ready") expect(formatNativeStartupFailure(result).error).toContain("/health");
  });

  it("reports an exit code on the very first poll, even when the port was reused", async () => {
    const status = { ...listening, managed_running: false, last_exit_code: 23 };
    const checkStatus = vi.fn().mockResolvedValue(status);
    const checkHealth = vi.fn();
    const result = await waitForNativeBackendStartup({ checkStatus, checkHealth });
    expect(result).toEqual({ kind: "exited", status });
    expect(checkStatus).toHaveBeenCalledTimes(1);
    expect(checkHealth).not.toHaveBeenCalled();
    if (result.kind !== "ready") {
      expect(formatNativeStartupFailure(result)).toMatchObject({
        failedAtStep: 0, error: expect.stringContaining("23"),
      });
    }
  });

  it("cancels a hung health probe on the next process poll and keeps the signal and log", async () => {
    const exited = { ...running, managed_running: false, last_exit_signal: 15 };
    const checkStatus = vi.fn().mockResolvedValueOnce(listening).mockResolvedValue(exited);
    const checkHealth = vi.fn((_signal: AbortSignal) => new Promise<boolean>(() => {}));
    const result = await waitForNativeBackendStartup({ checkStatus, checkHealth, pollIntervalMs: 1 });
    expect(result).toEqual({ kind: "exited", status: exited });
    expect(checkStatus).toHaveBeenCalledTimes(2);
    expect(checkHealth.mock.calls[0][0].aborted).toBe(true);
    if (result.kind === "ready") throw new Error("Expected failure");
    for (const lang of ["en", "zh-CN", "ja"] as const) {
      setLanguage(lang);
      expect(formatNativeStartupFailure(result)).toMatchObject({
        failedAtStep: 0, error: expect.stringContaining("15"),
      });
    }
  });

  it("bounds a stalled health check independently of the port deadline", async () => {
    vi.useFakeTimers();
    const checkHealth = vi.fn((_signal: AbortSignal) => new Promise<boolean>(() => {}));
    const result = waitForNativeBackendStartup({ checkStatus: async () => listening, checkHealth });
    await vi.advanceTimersByTimeAsync(10_000);
    expect(await result).toEqual({ kind: "health-failed" });
    expect(checkHealth).toHaveBeenCalledTimes(1);
    expect(checkHealth.mock.calls[0][0].aborted).toBe(true);
  });
});

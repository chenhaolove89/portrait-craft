import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { fetchEngineResponse, usesMacPreviewTransport } from "./macPreviewTransport";

const url = "http://127.0.0.1:8765/edit/preview?delivery=url";
const init = {
  method: "POST",
  headers: { "Content-Type": "application/json", "X-Review-Admin-Token": "test-only" },
  body: JSON.stringify({ input_path: "样片.png" }),
};

class FakeRequest {
  static requests: FakeRequest[];
  status = 200;
  timeout = 0;
  responseText = '{"faces":1}';
  open = vi.fn();
  setRequestHeader = vi.fn();
  getResponseHeader = vi.fn(() => "application/json");
  send = vi.fn();
  onload = () => {};
  onerror = () => {};
  ontimeout = () => {};
  onabort = () => {};
  abort = vi.fn(() => this.onabort());

  constructor() {
    FakeRequest.requests.push(this);
  }
}

describe("Mac local preview delivery", () => {
  beforeEach(() => {
    FakeRequest.requests = [];
    vi.stubGlobal("location", { protocol: "tauri:" });
    vi.stubGlobal("navigator", { platform: "MacIntel" });
    vi.stubGlobal("XMLHttpRequest", FakeRequest);
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response("{}")));
  });

  afterEach(() => { vi.unstubAllGlobals(); });

  it.each([
    ["Win32", "tauri:", url],
    ["MacIntel", "http:", url],
    ["MacIntel", "tauri:", "https://api.example.com/edit/preview"],
    ["MacIntel", "tauri:", "http://127.0.0.1:8765/edit/preview-all"],
    ["MacIntel", "tauri:", "http://127.0.0.1:8765/health"],
  ])("keeps fetch for %s %s %s", async (platform, protocol, path) => {
    vi.stubGlobal("navigator", { platform });
    vi.stubGlobal("location", { protocol });
    await fetchEngineResponse(path, init);
    expect(fetch).toHaveBeenCalledWith(path, init);
    expect(FakeRequest.requests).toHaveLength(0);
  });

  it("scopes the change to preview JSON posts", () => {
    expect(usesMacPreviewTransport("http://localhost:8900/api/edit/preview", init)).toBe(true);
    expect(usesMacPreviewTransport(url, { ...init, method: "GET" })).toBe(false);
    expect(usesMacPreviewTransport(url, { ...init, body: new FormData() })).toBe(false);
  });

  it.each([200, 403, 422, 500])("delivers the response including HTTP %i without retrying", async status => {
    const controller = new AbortController();
    const pending = fetchEngineResponse(url, { ...init, signal: controller.signal });
    const [request] = FakeRequest.requests;
    expect(request.open).toHaveBeenCalledWith("POST", url, true);
    expect(request.timeout).toBe(1500000);
    expect(request.send).toHaveBeenCalledWith(init.body);
    expect(request.setRequestHeader).toHaveBeenCalledWith("content-type", "application/json");
    expect(request.setRequestHeader).toHaveBeenCalledWith("x-review-admin-token", "test-only");
    request.status = status;
    request.onload();
    const response = await pending;
    expect(response.status).toBe(status);
    expect(await response.json()).toEqual({ faces: 1 });
    controller.abort();
    expect(request.abort).not.toHaveBeenCalled();
    expect(fetch).not.toHaveBeenCalled();
  });

  it("cancels the pending preview once and skips a cancelled request", async () => {
    const controller = new AbortController();
    const pending = fetchEngineResponse(url, { ...init, signal: controller.signal });
    controller.abort();
    await expect(pending).rejects.toMatchObject({ name: "AbortError" });
    await expect(fetchEngineResponse(url, { ...init, signal: controller.signal })).rejects.toMatchObject({ name: "AbortError" });
    expect(FakeRequest.requests).toHaveLength(1);
    expect(FakeRequest.requests[0].abort).toHaveBeenCalledOnce();
  });

  it.each([["ontimeout", "TimeoutError"], ["onerror", "TypeError"]] as const)(
    "reports %s without submitting a second job", async (event, name) => {
      const pending = fetchEngineResponse(url, init);
      FakeRequest.requests[0][event]();
      await expect(pending).rejects.toMatchObject({ name });
      expect(FakeRequest.requests).toHaveLength(1);
      expect(fetch).not.toHaveBeenCalled();
    },
  );
});

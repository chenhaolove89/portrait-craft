import { afterEach, describe, expect, it, vi } from "vitest";
import {
  CollaborationClient,
  CollaborationRequestError,
  connectCollaborationSocket,
  initialCollaborationUrl,
  normalizeCollaborationUrl,
  readCollaborationSession,
  storeCollaborationSession,
} from "./collaboration";
import { makeRecipe } from "./testFixtures";
import type { ProjectEvent, SharedImageUpdate } from "../types/collaboration";

function storage() {
  const values = new Map<string, string>();
  return {
    getItem: (key: string) => values.get(key) ?? null,
    setItem: (key: string, value: string) => { values.set(key, value); },
    removeItem: (key: string) => { values.delete(key); },
  };
}

const update: SharedImageUpdate = {
  base_revision: 0, filename: "portrait.jpg", source_sha256: "a".repeat(64),
  source_size_bytes: 123, recipe: makeRecipe(0.6), rating: 4, flag: "keep", comment: "自然",
};

afterEach(() => vi.unstubAllGlobals());

describe("collaboration transport security", () => {
  it("only permits insecure HTTP on loopback and rejects credentials in URLs", () => {
    expect(normalizeCollaborationUrl(" http://127.0.0.1:8765/ ")).toBe("http://127.0.0.1:8765");
    expect(normalizeCollaborationUrl("https://craft.example.com/root/")).toBe("https://craft.example.com/root");
    expect(() => normalizeCollaborationUrl("http://craft.example.com")).toThrow("HTTPS");
    expect(() => normalizeCollaborationUrl("https://name:secret@craft.example.com")).toThrow("账号");
    expect(() => normalizeCollaborationUrl("https://craft.example.com/?token=secret")).toThrow("查询参数");
  });

  it("keeps login sessions tab-scoped and the server preference separate", () => {
    const tab = storage();
    const persistent = storage();
    vi.stubGlobal("sessionStorage", tab);
    vi.stubGlobal("localStorage", persistent);
    const session = {
      user: { user_id: "a".repeat(32), username: "owner", display_name: "摄影师", is_admin: true },
      token: "private-session-token-that-is-long", expires_at: "2099-01-01T00:00:00Z",
    };
    storeCollaborationSession(session, "http://127.0.0.1:8765");
    expect(readCollaborationSession()).toEqual({ ...session, server_url: "http://127.0.0.1:8765" });
    expect(initialCollaborationUrl()).toBe("http://127.0.0.1:8765");
    expect(persistent.getItem("portrait-craft.collaboration.server.v1")).toBe("http://127.0.0.1:8765");
    expect(persistent.getItem("portrait-craft.collaboration.session.v1")).toBeNull();
    storeCollaborationSession({ ...session, expires_at: "2020-01-01T00:00:00Z" }, "http://127.0.0.1:8765");
    expect(readCollaborationSession()).toBeNull();
  });

  it("sends bearer credentials in headers and retains a conflicting current image", async () => {
    const fetchMock = vi.fn().mockResolvedValue(new Response(JSON.stringify({
      detail: { message: "Conflict", current_image: { image_id: "b".repeat(32), revision: 3 } },
    }), { status: 409, headers: { "Content-Type": "application/json" } }));
    vi.stubGlobal("fetch", fetchMock);
    const client = new CollaborationClient("http://127.0.0.1:8765");
    const failure = await client.saveImage("secret-token", "project", "image", update)
      .catch((reason: unknown) => reason);
    expect(failure).toBeInstanceOf(CollaborationRequestError);
    expect(failure).toMatchObject({ status: 409, currentImage: { revision: 3 } });
    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit];
    expect(url).toBe("http://127.0.0.1:8765/collaboration/projects/project/images/image");
    expect(url).not.toContain("secret-token");
    expect(init.headers).toMatchObject({ Authorization: "Bearer secret-token" });
    expect(JSON.parse(String(init.body)).recipe.adjustments.color.exposure).toBe(0.6);
  });
  it("uploads original File bytes with a bearer header and no JSON content type", async () => {
    const receipt = {
      upload_id: "c".repeat(32), image_id: "d".repeat(32), filename: "外 景.jpg",
      source_sha256: "a".repeat(64), source_size_bytes: 4, original_available: false,
    };
    const fetchMock = vi.fn().mockResolvedValue(new Response(JSON.stringify(receipt), {
      status: 200, headers: { "Content-Type": "application/json" },
    }));
    vi.stubGlobal("fetch", fetchMock);
    const file = new File(["jpeg"], "外 景.jpg", { type: "image/jpeg" });
    const client = new CollaborationClient("http://127.0.0.1:8765");
    await expect(client.uploadOriginal("secret-token", "project id", receipt.image_id, file))
      .resolves.toEqual(receipt);
    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit];
    expect(url).toContain("/projects/project%20id/images/" + receipt.image_id + "/original?filename=");
    expect(url).toContain(encodeURIComponent("外 景.jpg"));
    expect(new URL(url).searchParams.get("match_existing")).toBe("true");
    expect(url).not.toContain("secret-token");
    expect(init.body).toBe(file);
    expect(init.headers).toEqual({ "Accept-Language": "zh-CN", Authorization: "Bearer secret-token" });
    expect(init.headers).not.toHaveProperty("Content-Type");
  });

  it("returns the authorized original response stream without putting tokens in its URL", async () => {
    const fetchMock = vi.fn().mockResolvedValue(new Response(Uint8Array.from([1, 2, 3]), {
      status: 200, headers: { ETag: '"a"' },
    }));
    vi.stubGlobal("fetch", fetchMock);
    const client = new CollaborationClient("http://127.0.0.1:8765");
    const response = await client.downloadOriginal("secret-token", "project", "image");
    expect(new Uint8Array(await response.arrayBuffer())).toEqual(Uint8Array.from([1, 2, 3]));
    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit];
    expect(url).toBe("http://127.0.0.1:8765/collaboration/projects/project/images/image/original");
    expect(url).not.toContain("secret-token");
    expect(init.headers).toMatchObject({ Authorization: "Bearer secret-token" });
  });
});

class FakeSocket {
  static instances: FakeSocket[] = [];
  readonly sent: string[] = [];
  onopen: (() => void) | null = null;
  onmessage: ((event: { data: string }) => void) | null = null;
  onclose: ((event: { code: number }) => void) | null = null;
  onerror: (() => void) | null = null;
  constructor(readonly url: string) { FakeSocket.instances.push(this); }
  send(value: string) { this.sent.push(value); }
  close() { /* The cleanup callback removes onclose before closing. */ }
}

describe("collaboration socket replay", () => {
  it("authenticates in the first frame and does not skip a truncated event page", () => {
    vi.stubGlobal("WebSocket", FakeSocket);
    const onEvent = vi.fn();
    const onResync = vi.fn();
    const onStatus = vi.fn();
    const disconnect = connectCollaborationSocket({
      baseUrl: "http://127.0.0.1:8765", projectId: "project id", token: "secret-token", after: 498,
      onEvent, onResync, onStatus, onFatal: vi.fn(),
    });
    const socket = FakeSocket.instances.at(-1)!;
    expect(socket.url).toBe("ws://127.0.0.1:8765/collaboration/ws/projects/project%20id");
    expect(socket.url).not.toContain("secret-token");
    socket.onopen?.();
    expect(JSON.parse(socket.sent[0])).toEqual({ type: "authenticate", token: "secret-token", after: 498 });
    const event = { revision: 500, event_type: "image.updated" } as ProjectEvent;
    socket.onmessage?.({ data: JSON.stringify({ type: "project.event", event }) });
    socket.onmessage?.({ data: JSON.stringify({ type: "ready", revision: 650, resync_required: true }) });
    expect(onEvent).toHaveBeenCalledWith(event);
    expect(onResync).toHaveBeenCalledWith(500);
    expect(onStatus).toHaveBeenLastCalledWith("online");
    disconnect();
  });
});

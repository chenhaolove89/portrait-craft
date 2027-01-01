import { afterEach, describe, expect, it, vi } from "vitest";
import { feedbackPageUrl } from "../shared/feedback";
import { feedbackError, publicIssueUrl } from "../src/data/feedback";
import { COPY, LANGUAGES } from "../src/i18n";
import worker from "../worker/src";

const origin = "https://chenhaolove89.github.io";
const env = {
  ALLOWED_ORIGINS: origin, GITHUB_OWNER: "example", GITHUB_REPO: "feedback", GITHUB_TOKEN: "mock",
};
const page = origin + "/portrait-craft/ja/";
const url = page + "?from=qr&preset=PC2-secret#download";
let sequence = 0;

function submit(body: string, options: { path?: string; origin?: string; ip?: string; token?: string } = {}) {
  const request = new Request("https://example.test" + (options.path ?? "/api/feedback"), {
    method: "POST",
    headers: { Origin: options.origin ?? origin, "CF-Connecting-IP": options.ip ?? String(++sequence) },
    body,
  });
  return worker.fetch(request, { ...env, GITHUB_TOKEN: options.token ?? "mock" }, { waitUntil: vi.fn() });
}

afterEach(() => vi.unstubAllGlobals());

describe("feedback privacy", () => {
  it("removes the entire query and fragment before sending and drops invalid sources", () => {
    expect(feedbackPageUrl(url)).toBe(page);
    expect(feedbackPageUrl("invalid?preset=PC1-secret")).toBe("");
    expect(feedbackPageUrl("file:///local/photo")).toBe("");
  });

  it.each(LANGUAGES)("keeps %s public issue links separate from private drafts", (lang) => {
    const t = COPY[lang].feedback;
    const link = new URL(publicIssueUrl(t, "feature", "mac", "v0.4.1"));
    expect(link.pathname).toBe("/chenhaolove89/portrait-craft/issues/new");
    expect(link.searchParams.get("title")).toContain(t.categories.feature);
    expect(link.searchParams.get("body")).toContain(t.platforms.mac);
    expect(feedbackError(t, "UNKNOWN")).toBe(t.failed);
    expect(feedbackError(t, "constructor")).toBe(t.failed);
  });

  it("sanitizes older clients again at the Worker and excludes contact from notifications", async () => {
    const mock = vi.fn().mockResolvedValue(Response.json({ number: 22, html_url: "https://example.test/ticket" }));
    vi.stubGlobal("fetch", mock);
    const request = new Request("https://example.test/api/feedback", {
      method: "POST", headers: { Origin: origin },
      body: JSON.stringify({ pageUrl: url, message: "A message", contact: "private@example.test", platform: "mac" }),
    });
    const result = await worker.fetch(request, { ...env, WECOM_WEBHOOK_URL: "https://example.test/notify" }, { waitUntil: vi.fn() });
    expect(await result.json()).toEqual({ ok: true, id: 22 });
    const [issue, webhook] = mock.mock.calls.map(([, options]) => options.body);
    expect(issue).toContain(page);
    expect(issue).toContain("private@example.test");
    expect(webhook).not.toContain("private@example.test");
    expect(issue + webhook).not.toMatch(/preset=|PC2-secret|#download|from=qr/);
  });
});

describe("feedback Worker codes", () => {
  const valid = JSON.stringify({ message: "Hello world" });
  it.each([
    ["NOT_FOUND", 404, valid, { path: "/missing" }],
    ["ORIGIN_DENIED", 403, valid, { origin: "https://example.test" }],
    ["INVALID_JSON", 400, "{", {}],
    ["INVALID_BODY", 400, "[]", {}],
    ["INVALID_FIELD", 400, '{"message":42}', {}],
    ["MESSAGE_TOO_SHORT", 400, "{}", {}],
    ["MESSAGE_TOO_LONG", 400, JSON.stringify({ message: "x".repeat(2001) }), {}],
    ["UNAVAILABLE", 503, valid, { token: "" }],
    ["TICKET_FAILED", 502, valid, {}],
  ] as const)("%s returns the legacy string and a translated message", async (code, status, body, options) => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response("", { status: 500 })));
    const result = await submit(body, options);
    expect(result.status).toBe(status);
    const payload = await result.json();
    expect(payload).toEqual({ ok: false, code, error: expect.any(String) });
    for (const lang of LANGUAGES) {
      const t = COPY[lang].feedback;
      expect(feedbackError(t, payload.code)).toBe(t.errors[code]);
    }
  });

  it("keeps the same code when the upstream connection fails", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new Error("offline")));
    expect(await (await submit(valid)).json()).toMatchObject({ code: "TICKET_FAILED" });
  });

  it("limits repeated attempts and reports RATE_LIMITED", async () => {
    const options = { ip: "192.0.2.9" };
    for (let i = 0; i < 3; i++) expect((await submit("{}", options)).status).toBe(400);
    const result = await submit("{}", options);
    expect(result.status).toBe(429);
    expect(await result.json()).toEqual({ ok: false, code: "RATE_LIMITED", error: expect.any(String) });
  });
});

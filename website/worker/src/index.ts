import { feedbackPageUrl, type FeedbackCode, type CategoryKey, type PlatformKey } from "../../shared/feedback";

export interface Env {
  GITHUB_OWNER: string;
  GITHUB_REPO: string;
  ALLOWED_ORIGINS: string;
  /** Encrypted secret: Fine-grained PAT with Issues: Read & Write on feedback repo */
  GITHUB_TOKEN: string;
  /** Optional encrypted secret: ServerChan SendKey for instant WeChat notifications */
  SERVERCHAN_SENDKEY?: string;
  /** Optional encrypted secret: WeCom group bot webhook URL */
  WECOM_WEBHOOK_URL?: string;
}

export interface FeedbackPayload {
  category?: string;
  platform?: string;
  message?: string;
  contact?: string;
  version?: string;
  pageUrl?: string;
  /** Hidden honeypot field: real humans never fill this */
  website?: string;
}

const CATEGORY_META: Record<CategoryKey, { label: string; ghLabel: string; prefix: string }> = {
  bug: { label: "Bug 报错", ghLabel: "bug", prefix: "[Bug]" },
  feature: { label: "功能建议", ghLabel: "enhancement", prefix: "[建议]" },
  raw: { label: "相机 RAW 适配", ghLabel: "camera-raw", prefix: "[RAW]" },
  tether: { label: "手机联机问题", ghLabel: "tethering", prefix: "[联机]" },
  other: { label: "其他咨询", ghLabel: "question", prefix: "[反馈]" },
};

const PLATFORM_LABELS: Record<PlatformKey, string> = {
  windows: "Windows 桌面端",
  mac: "Mac 桌面端",
  android: "Android 移动端",
  website: "官网 / 其他",
};

// Lightweight per-isolate rate limiter (max 3 submissions per IP per 60s)
const ipHits = new Map<string, number[]>();
const WINDOW_MS = 60_000;
const MAX_HITS = 3;

function isRateLimited(ip: string): boolean {
  const now = Date.now();
  const recent = (ipHits.get(ip) || []).filter((ts) => now - ts < WINDOW_MS);
  if (recent.length >= MAX_HITS) {
    ipHits.set(ip, recent);
    return true;
  }
  recent.push(now);
  ipHits.set(ip, recent);
  if (ipHits.size > 500) {
    for (const [k, list] of ipHits) {
      if (list.every((ts) => now - ts >= WINDOW_MS)) ipHits.delete(k);
    }
  }
  return false;
}

function resolveCorsOrigin(request: Request, env: Env): string | null {
  const origin = request.headers.get("Origin");
  if (!origin) return null;
  const allowed = (env.ALLOWED_ORIGINS || "")
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean);
  return allowed.includes(origin) ? origin : null;
}

function jsonResponse(body: unknown, status: number, corsOrigin: string | null): Response {
  const headers: Record<string, string> = {
    "Content-Type": "application/json; charset=utf-8",
    "Cache-Control": "no-store",
    Vary: "Origin",
  };
  if (corsOrigin) {
    headers["Access-Control-Allow-Origin"] = corsOrigin;
    headers["Access-Control-Allow-Methods"] = "POST, GET, OPTIONS";
    headers["Access-Control-Allow-Headers"] = "Content-Type";
    headers["Access-Control-Max-Age"] = "86400";
  }
  return new Response(JSON.stringify(body), { status, headers });
}

// Preserve the original error strings for clients deployed before the code field.
const FAILURES = {
  NOT_FOUND: [404, "Not Found"],
  ORIGIN_DENIED: [403, "Origin not allowed"],
  RATE_LIMITED: [429, "提交过于频繁，请 1 分钟后再试。"],
  INVALID_JSON: [400, "请求格式错误，需为 JSON。"],
  INVALID_BODY: [400, "请求体必须为 JSON 对象。"],
  INVALID_FIELD: [400, "字段格式无效，所有表单字段必须为文本字符串。"],
  MESSAGE_TOO_SHORT: [400, "请至少填写 5 个字的反馈内容。"],
  MESSAGE_TOO_LONG: [400, "反馈内容请控制在 2000 字以内。"],
  UNAVAILABLE: [503, "服务端尚未配置 GITHUB_TOKEN。"],
  TICKET_FAILED: [502, "反馈入库暂时失败，请稍后重试或前往 GitHub 提交。"],
} as const satisfies Record<FeedbackCode, readonly [number, string]>;

function failure(code: FeedbackCode, origin: string | null) {
  const [status, error] = FAILURES[code];
  return jsonResponse({ ok: false, code, error }, status, origin);
}

async function notifyWeChatChannels(
  env: Env,
  title: string,
  summary: string,
  issueUrl: string
): Promise<void> {
  const tasks: Promise<unknown>[] = [];

  if (env.SERVERCHAN_SENDKEY?.trim()) {
    const desp = `${summary}\n\n[在 GitHub 查看完整 Issue](${issueUrl})`;
    tasks.push(
      fetch(`https://sctapi.ftqq.com/${encodeURIComponent(env.SERVERCHAN_SENDKEY.trim())}.send`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ title: title.slice(0, 32), desp }),
      }).catch(() => {})
    );
  }

  if (env.WECOM_WEBHOOK_URL?.trim()) {
    tasks.push(
      fetch(env.WECOM_WEBHOOK_URL.trim(), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          msgtype: "markdown",
          markdown: { content: `### ${title}\n${summary}\n\n[查看 GitHub Issue](${issueUrl})` },
        }),
      }).catch(() => {})
    );
  }

  await Promise.allSettled(tasks);
}

export default {
  async fetch(request: Request, env: Env, ctx: ExecutionContext): Promise<Response> {
    const url = new URL(request.url);
    const corsOrigin = resolveCorsOrigin(request, env);

    if (request.method === "OPTIONS") {
      return new Response(null, {
        status: corsOrigin ? 204 : 403,
        headers: corsOrigin
          ? {
              "Access-Control-Allow-Origin": corsOrigin,
              "Access-Control-Allow-Methods": "POST, GET, OPTIONS",
              "Access-Control-Allow-Headers": "Content-Type",
              "Access-Control-Max-Age": "86400",
              Vary: "Origin",
            }
          : {},
      });
    }

    if (request.method === "GET" && (url.pathname === "/" || url.pathname === "/health")) {
      return jsonResponse(
        {
          ok: true,
          service: "portrait-craft-feedback",
          target: `${env.GITHUB_OWNER}/${env.GITHUB_REPO}`,
          configured: Boolean(env.GITHUB_TOKEN),
          wechatPush: Boolean(env.SERVERCHAN_SENDKEY || env.WECOM_WEBHOOK_URL),
        },
        200,
        corsOrigin
      );
    }

    if (request.method !== "POST" || (url.pathname !== "/" && url.pathname !== "/api/feedback")) {
      return failure("NOT_FOUND", corsOrigin);
    }

    // Reject cross-origin POSTs from unlisted domains
    if (request.headers.get("Origin") && !corsOrigin) {
      return failure("ORIGIN_DENIED", null);
    }

    const clientIp = request.headers.get("CF-Connecting-IP") || "unknown";
    if (isRateLimited(clientIp)) {
      return failure("RATE_LIMITED", corsOrigin);
    }

    let rawJson: unknown;
    try {
      rawJson = await request.json();
    } catch {
      return failure("INVALID_JSON", corsOrigin);
    }

    if (typeof rawJson !== "object" || rawJson === null || Array.isArray(rawJson)) {
      return failure("INVALID_BODY", corsOrigin);
    }
    const payload = rawJson as Record<string, unknown>;

    const readOptionalString = (key: string): { ok: true; value: string } | { ok: false } => {
      const val = payload[key];
      if (val === undefined || val === null) return { ok: true, value: "" };
      if (typeof val !== "string") return { ok: false };
      return { ok: true, value: val };
    };

    const websiteField = readOptionalString("website");
    const categoryField = readOptionalString("category");
    const platformField = readOptionalString("platform");
    const messageField = readOptionalString("message");
    const contactField = readOptionalString("contact");
    const versionField = readOptionalString("version");
    const pageUrlField = readOptionalString("pageUrl");

    if (
      !websiteField.ok ||
      !categoryField.ok ||
      !platformField.ok ||
      !messageField.ok ||
      !contactField.ok ||
      !versionField.ok ||
      !pageUrlField.ok
    ) {
      return failure("INVALID_FIELD", corsOrigin);
    }

    // Silent drop if honeypot triggered
    if (websiteField.value.trim().length > 0) {
      return jsonResponse({ ok: true, id: 0 }, 200, corsOrigin);
    }

    const categoryRaw = (categoryField.value || "other") as CategoryKey;
    const categoryKey: CategoryKey = Object.hasOwn(CATEGORY_META, categoryRaw) ? categoryRaw : "other";
    const meta = CATEGORY_META[categoryKey];

    const platformRaw = (platformField.value || "windows") as PlatformKey;
    const platformKey: PlatformKey = Object.hasOwn(PLATFORM_LABELS, platformRaw) ? platformRaw : "windows";

    const message = messageField.value.trim();
    if (message.length < 5) {
      return failure("MESSAGE_TOO_SHORT", corsOrigin);
    }
    if (message.length > 2000) {
      return failure("MESSAGE_TOO_LONG", corsOrigin);
    }

    const contact = contactField.value.trim().slice(0, 120);
    const version = versionField.value.trim().slice(0, 32);
    const pageUrl = feedbackPageUrl(pageUrlField.value).slice(0, 200);
    const ua = (request.headers.get("User-Agent") || "").slice(0, 180);

    const githubToken = (env.GITHUB_TOKEN || "").trim();
    if (!githubToken) {
      return failure("UNAVAILABLE", corsOrigin);
    }

    const firstLine = message.split(/\r?\n/)[0].replace(/\s+/g, " ").trim().slice(0, 46);
    const issueTitle = `${meta.prefix} ${firstLine}${message.length > 46 ? "…" : ""}`;

    const issueBody = [
      `### 反馈详情`,
      message,
      ``,
      `### 上下文信息`,
      `- **反馈类型**：${meta.label}`,
      `- **使用平台**：${PLATFORM_LABELS[platformKey]}`,
      version ? `- **软件版本**：\`${version}\`` : null,
      contact ? `- **用户联系方式（私密）**：${contact}` : `- **用户联系方式**：未留`,
      pageUrl ? `- **来源页面**：${pageUrl}` : null,
      ua ? `- **浏览器 UA**：\`${ua}\`` : null,
      `- **提交时间 (UTC)**：${new Date().toISOString()}`,
    ]
      .filter((line): line is string => line !== null)
      .join("\n");

    let created: { number: number; html_url: string };
    try {
      const ghRes = await fetch(
        `https://api.github.com/repos/${env.GITHUB_OWNER}/${env.GITHUB_REPO}/issues`,
        {
          method: "POST",
          headers: {
            Authorization: `Bearer ${githubToken}`,
            Accept: "application/vnd.github+json",
            "Content-Type": "application/json",
            "User-Agent": "Portrait-Craft-Feedback-Worker/1.0",
            "X-GitHub-Api-Version": "2022-11-28",
          },
          body: JSON.stringify({
            title: issueTitle,
            body: issueBody,
            labels: ["website-feedback", meta.ghLabel],
          }),
        }
      );
      if (!ghRes.ok) return failure("TICKET_FAILED", corsOrigin);
      created = await ghRes.json();
      if (!created?.number || !created.html_url) return failure("TICKET_FAILED", corsOrigin);
    } catch {
      return failure("TICKET_FAILED", corsOrigin);
    }

    // Never forward private user contact info to third-party WeChat/ServerChan webhook channels;
    // keep contact details strictly inside the private feedback repository issue.
    const pushSummary = [
      `**类型**：${meta.label}（${PLATFORM_LABELS[platformKey]}）`,
      `**内容**：${message.slice(0, 240)}`,
      contact ? `**联系**：用户已留私密联系方式（请前往仓库 Issue 查看）` : "",
    ]
      .filter(Boolean)
      .join("\n");

    ctx.waitUntil(notifyWeChatChannels(env, issueTitle, pushSummary, created.html_url));

    return jsonResponse(
      {
        ok: true,
        id: created.number,
      },
      201,
      corsOrigin
    );
  },
};

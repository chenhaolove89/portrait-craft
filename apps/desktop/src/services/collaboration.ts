import { getApiBaseUrl, getSessionAuthHeaders } from "./client";
import type {
  AccountInput,
  CollaborationConnection,
  CollaborationSession,
  CollaborationStatus,
  CollaborationUser,
  OriginalStorageStatus,
  OriginalUploadReceipt,
  ProjectEvent,
  ProjectEventPage,
  ProjectRole,
  SharedImageUpdate,
  SharedProjectDetail,
  SharedProjectSummary,
  StoredCollaborationSession,
} from "../types/collaboration";

const SESSION_KEY = "portrait-craft.collaboration.session.v1";
const SERVER_KEY = "portrait-craft.collaboration.server.v1";

export function normalizeCollaborationUrl(value: string): string {
  let url: URL;
  try {
    url = new URL(value.trim());
  } catch {
    throw new Error("请输入完整的协作服务地址，例如 https://craft.example.com。");
  }
  const local = ["localhost", "127.0.0.1", "::1", "[::1]"].includes(url.hostname);
  if (!["http:", "https:"].includes(url.protocol) || (url.protocol === "http:" && !local)) {
    throw new Error("非本机协作服务必须使用 HTTPS。");
  }
  if (url.username || url.password || url.search || url.hash) {
    throw new Error("协作服务地址不能包含账号、查询参数或片段。");
  }
  return url.toString().replace(/\/+$/, "");
}

export function initialCollaborationUrl(): string {
  const activeLocal = getApiBaseUrl();
  try {
    const saved = localStorage.getItem(SERVER_KEY);
    if (saved) {
      const normalized = normalizeCollaborationUrl(saved);
      // If stored URL was default loopback :8765 and Tauri negotiated a dynamic loopback port, follow activeLocal!
      if (
        (normalized === "http://127.0.0.1:8765" || normalized === "http://localhost:8765") &&
        activeLocal !== "http://127.0.0.1:8765" &&
        activeLocal !== "http://localhost:8765"
      ) {
        return activeLocal;
      }
      return normalized;
    }
  } catch {
    // The default local endpoint remains available when storage is blocked.
  }
  return activeLocal;
}

export function readCollaborationSession(): StoredCollaborationSession | null {
  try {
    const parsed = JSON.parse(sessionStorage.getItem(SESSION_KEY) || "null") as StoredCollaborationSession | null;
    if (!parsed?.token || !parsed.user || !parsed.server_url || Date.parse(parsed.expires_at) <= Date.now()) {
      sessionStorage.removeItem(SESSION_KEY);
      return null;
    }
    return parsed;
  } catch {
    return null;
  }
}

export function storeCollaborationSession(session: CollaborationSession, serverUrl: string): StoredCollaborationSession {
  const stored = { ...session, server_url: serverUrl };
  try {
    sessionStorage.setItem(SESSION_KEY, JSON.stringify(stored));
    localStorage.setItem(SERVER_KEY, serverUrl);
  } catch {
    // Keep the in-memory session usable even when browser storage is unavailable.
  }
  return stored;
}

export function clearCollaborationSession(): void {
  try {
    sessionStorage.removeItem(SESSION_KEY);
  } catch {
    // An in-memory logout still closes the active project socket.
  }
}

export class CollaborationRequestError extends Error {
  constructor(
    message: string,
    readonly status: number,
    readonly currentImage?: import("../types/collaboration").SharedImage,
  ) {
    super(message);
    this.name = "CollaborationRequestError";
  }
}

export class CollaborationClient {
  readonly baseUrl: string;

  constructor(serverUrl: string) {
    this.baseUrl = normalizeCollaborationUrl(serverUrl);
  }

  private async fetchResponse(path: string, token?: string, init?: RequestInit): Promise<Response> {
    try {
      return await fetch(`${this.baseUrl}${path}`, {
        ...init,
        headers: {
          ...(!(init?.body instanceof Blob) ? { "Content-Type": "application/json" } : {}),
          ...(token ? { Authorization: `Bearer ${token}` } : {}),
          ...init?.headers,
        },
      });
    } catch {
      throw new CollaborationRequestError("无法连接协作服务，请检查地址、HTTPS 和后端状态。", 0);
    }
  }

  private async ensureSuccess(response: Response): Promise<void> {
    if (response.ok) return;
    let message = `协作请求失败（${response.status}）`;
    let currentImage: import("../types/collaboration").SharedImage | undefined;
    try {
      const body = await response.json() as {
        detail?: string | Array<{ msg?: string }> | {
          message?: string;
          current_image?: import("../types/collaboration").SharedImage;
        };
      };
      if (typeof body.detail === "string") message = body.detail;
      else if (Array.isArray(body.detail)) message = body.detail.map((item) => item.msg).join("；");
      else if (body.detail?.message) {
        message = body.detail.message;
        currentImage = body.detail.current_image;
      }
    } catch {
      // Preserve the HTTP status for a non-JSON proxy error.
    }
    throw new CollaborationRequestError(message, response.status, currentImage);
  }

  private async request<T>(path: string, token?: string, init?: RequestInit): Promise<T> {
    const response = await this.fetchResponse(path, token, init);
    await this.ensureSuccess(response);
    if (response.status === 204) return undefined as T;
    return await response.json() as T;
  }

  status(): Promise<CollaborationStatus> {
    return this.request("/collaboration/status");
  }

  bootstrap(input: AccountInput): Promise<CollaborationSession> {
    let isLocalDesktopApi = false;
    try {
      isLocalDesktopApi = this.baseUrl === normalizeCollaborationUrl(getApiBaseUrl());
    } catch {
      isLocalDesktopApi = false;
    }
    return this.request("/collaboration/bootstrap", undefined, {
      method: "POST",
      body: JSON.stringify(input),
      ...(isLocalDesktopApi ? { headers: getSessionAuthHeaders() } : {}),
    });
  }

  login(username: string, password: string): Promise<CollaborationSession> {
    return this.request("/collaboration/session", undefined, {
      method: "POST", body: JSON.stringify({ username, password }),
    });
  }

  me(token: string): Promise<{ user: CollaborationUser; expires_at: string }> {
    return this.request("/collaboration/me", token);
  }

  logout(token: string): Promise<void> {
    return this.request("/collaboration/session", token, { method: "DELETE" });
  }

  createUser(token: string, input: AccountInput): Promise<CollaborationUser> {
    return this.request("/collaboration/users", token, { method: "POST", body: JSON.stringify(input) });
  }

  listProjects(token: string): Promise<SharedProjectSummary[]> {
    return this.request("/collaboration/projects", token);
  }

  createProject(token: string, name: string): Promise<SharedProjectDetail> {
    return this.request("/collaboration/projects", token, {
      method: "POST", body: JSON.stringify({ name }),
    });
  }

  project(token: string, projectId: string): Promise<SharedProjectDetail> {
    return this.request(`/collaboration/projects/${encodeURIComponent(projectId)}`, token);
  }

  addMember(token: string, projectId: string, username: string, role: ProjectRole): Promise<SharedProjectDetail> {
    return this.request(`/collaboration/projects/${encodeURIComponent(projectId)}/members`, token, {
      method: "POST", body: JSON.stringify({ username, role }),
    });
  }

  changeMember(token: string, projectId: string, userId: string, role: ProjectRole): Promise<SharedProjectDetail> {
    return this.request(
      `/collaboration/projects/${encodeURIComponent(projectId)}/members/${encodeURIComponent(userId)}`,
      token, { method: "PATCH", body: JSON.stringify({ role }) },
    );
  }

  removeMember(token: string, projectId: string, userId: string): Promise<SharedProjectDetail> {
    return this.request(
      `/collaboration/projects/${encodeURIComponent(projectId)}/members/${encodeURIComponent(userId)}`,
      token, { method: "DELETE" },
    );
  }

  originalStatus(): Promise<OriginalStorageStatus> {
    return this.request("/collaboration/originals/status");
  }

  uploadOriginal(
    token: string, projectId: string, imageId: string, file: File,
  ): Promise<OriginalUploadReceipt> {
    const filename = encodeURIComponent(file.name);
    return this.request(
      `/collaboration/projects/${encodeURIComponent(projectId)}/images/${encodeURIComponent(imageId)}/original?filename=${filename}&match_existing=true`,
      token, { method: "PUT", body: file },
    );
  }

  async downloadOriginal(token: string, projectId: string, imageId: string): Promise<Response> {
    const response = await this.fetchResponse(
      `/collaboration/projects/${encodeURIComponent(projectId)}/images/${encodeURIComponent(imageId)}/original`,
      token,
    );
    await this.ensureSuccess(response);
    return response;
  }

  saveImage(token: string, projectId: string, imageId: string, input: SharedImageUpdate): Promise<ProjectEvent> {
    return this.request(
      `/collaboration/projects/${encodeURIComponent(projectId)}/images/${encodeURIComponent(imageId)}`,
      token, { method: "PUT", body: JSON.stringify(input) },
    );
  }

  events(token: string, projectId: string, after: number, limit = 500): Promise<ProjectEventPage> {
    return this.request(
      `/collaboration/projects/${encodeURIComponent(projectId)}/events?after=${after}&limit=${limit}`,
      token,
    );
  }
}

export function connectCollaborationSocket(options: {
  baseUrl: string;
  projectId: string;
  token: string;
  after: number;
  onEvent: (event: ProjectEvent) => void;
  onResync: (after: number) => void;
  onStatus: (status: CollaborationConnection) => void;
  onFatal: (message: string) => void;
}): () => void {
  let stopped = false;
  let socket: WebSocket | null = null;
  let retry: ReturnType<typeof setTimeout> | null = null;
  let attempt = 0;
  let revision = options.after;
  const base = normalizeCollaborationUrl(options.baseUrl)
    .replace(/^https:/, "wss:").replace(/^http:/, "ws:");
  const connect = () => {
    if (stopped) return;
    options.onStatus(attempt ? "reconnecting" : "connecting");
    const ws = new WebSocket(`${base}/collaboration/ws/projects/${encodeURIComponent(options.projectId)}`);
    socket = ws;
    ws.onopen = () => {
      if (stopped || socket !== ws) return;
      ws.send(JSON.stringify({ type: "authenticate", token: options.token, after: revision }));
    };
    ws.onmessage = (message) => {
      if (stopped || socket !== ws) return;
      try {
        const data = JSON.parse(String(message.data)) as {
          type?: string;
          event?: ProjectEvent;
          revision?: number;
          resync_required?: boolean;
        };
        if (data.type === "project.event" && data.event) {
          revision = Math.max(revision, data.event.revision);
          options.onEvent(data.event);
        } else if (data.type === "ready") {
          // A truncated replay must resume at its last delivered event, not the
          // server's newer revision, or an entire page could be skipped.
          if (!data.resync_required) revision = Math.max(revision, data.revision ?? 0);
          attempt = 0;
          options.onStatus("online");
          if (data.resync_required) options.onResync(revision);
        }
      } catch {
        // Ignore malformed events; the next reconnect replays the durable stream.
      }
    };
    ws.onclose = (event) => {
      if (stopped || socket !== ws) return;
      if (event.code === 1008) {
        options.onStatus("offline");
        options.onFatal("协作登录已失效或项目权限已变化，请重新登录。");
        return;
      }
      attempt += 1;
      options.onStatus("reconnecting");
      retry = setTimeout(connect, Math.min(10_000, 500 * 2 ** Math.min(attempt, 5)));
    };
    ws.onerror = () => {
      if (stopped || socket !== ws) return;
      options.onStatus("reconnecting");
    };
  };
  connect();
  return () => {
    stopped = true;
    if (retry) {
      clearTimeout(retry);
      retry = null;
    }
    if (socket) {
      socket.onopen = null;
      socket.onmessage = null;
      socket.onerror = null;
      socket.onclose = null;
      socket.close();
      socket = null;
    }
  };
}

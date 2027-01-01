import { locale } from "../i18n";
import { tr } from "../i18n";
import { errorDetail } from "./errorDetail";
import { isTauri } from "@tauri-apps/api/core";
import {
  appendSessionTokenQuery,
  getApiBaseUrl,
  getNativeBackendStatus,
  getSessionAuthHeaders,
} from "./client";
import type {
  ProjectCreateRequest,
  ProjectImportRequest,
  ProjectImportResult,
  ProjectRelinkRequest,
  ProjectRelinkResult,
  ProjectRestoreResult,
  ProjectSnapshotCreated,
  ProjectStatus,
  ProjectSummary,
  ProjectUpdateRequest,
  ProjectVersionRequest,
  ProjectWorkspaceState,
  ProjectWorkspaceUpdateRequest,
} from "../types/project";

const HUB_PREFS_STORAGE_KEY = "portrait-craft.project-hub-prefs.v1";

export interface ProjectHubPreferences {
  lastProjectId: string | null;
  autoOpenLastProject: boolean;
  legacyWorkspaceMigrated: boolean;
  modelSetupPromptHandled: boolean;
}

export class ProjectRequestError extends Error {
  constructor(message: string, readonly status: number) {
    super(message);
    this.name = "ProjectRequestError";
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${getApiBaseUrl()}${path}`, {
      ...init,
      headers: {
        "Accept-Language": locale(),
        "Content-Type": "application/json",
        ...getSessionAuthHeaders(),
        ...init?.headers,
      },
    });
    if (response.status === 403 && isTauri()) {
      await getNativeBackendStatus();
      response = await fetch(`${getApiBaseUrl()}${path}`, {
        ...init,
        headers: {
          "Accept-Language": locale(),
          "Content-Type": "application/json",
          ...getSessionAuthHeaders(),
          ...init?.headers,
        },
      });
    }
  } catch {
    throw new ProjectRequestError(tr("projects.cannotConnectToTheProjectLibrary"), 0);
  }
  if (!response.ok) {
    let message = tr("projects.projectRequestFailed", { status: response.status });
    try {
      const decoded = errorDetail(await response.json(), message);
      message = decoded.message;
    } catch {
      // Preserve the HTTP status for non-JSON errors.
    }
    throw new ProjectRequestError(message, response.status);
  }
  return (await response.json()) as T;
}

export function listProjects(filters?: {
  status?: ProjectStatus | null;
  q?: string;
  includeArchived?: boolean;
}): Promise<ProjectSummary[]> {
  const params = new URLSearchParams();
  if (filters?.status) params.set("status", filters.status);
  if (filters?.q?.trim()) params.set("q", filters.q.trim());
  if (filters?.includeArchived === false) params.set("include_archived", "false");
  const query = params.toString();
  return request(query ? `/projects?${query}` : "/projects");
}

export function createProject(payload: ProjectCreateRequest): Promise<ProjectSummary> {
  return request("/projects", { method: "POST", body: JSON.stringify(payload) });
}

export function getProject(projectId: string): Promise<ProjectSummary> {
  return request(`/projects/${encodeURIComponent(projectId)}`);
}

export function updateProject(
  projectId: string,
  payload: ProjectUpdateRequest,
): Promise<ProjectSummary> {
  return request(`/projects/${encodeURIComponent(projectId)}`, {
    method: "PATCH",
    body: JSON.stringify(payload),
  });
}

export function deleteProject(
  projectId: string,
): Promise<{ deleted: boolean; project_id: string }> {
  return request(`/projects/${encodeURIComponent(projectId)}`, { method: "DELETE" });
}

export function getProjectCoverUrl(project: Pick<ProjectSummary, "project_id" | "has_cover_thumb" | "updated_at">): string | null {
  if (!project.has_cover_thumb) return null;
  const v = encodeURIComponent(project.updated_at || "");
  return appendSessionTokenQuery(
    `${getApiBaseUrl()}/projects/${encodeURIComponent(project.project_id)}/cover?v=${v}`,
  );
}

export function getProjectCoverUrls(
  project: Pick<ProjectSummary, "project_id" | "has_cover_thumb" | "cover_urls" | "updated_at">,
): string[] {
  const v = encodeURIComponent(project.updated_at || "");
  const base = getApiBaseUrl();
  if (Array.isArray(project.cover_urls) && project.cover_urls.length > 0) {
    return project.cover_urls.slice(0, 3).map((raw) => {
      const full = /^https?:\/\//i.test(raw) ? raw : `${base}${raw}`;
      return appendSessionTokenQuery(`${full}${full.includes("?") ? "&" : "?"}v=${v}`);
    });
  }
  const single = getProjectCoverUrl(project);
  return single ? [single] : [];
}

export function fetchProjectWorkspace(projectId: string): Promise<ProjectWorkspaceState> {
  return request(`/projects/${encodeURIComponent(projectId)}/workspace`);
}

export function saveProjectWorkspace(
  projectId: string,
  payload: ProjectWorkspaceUpdateRequest,
): Promise<ProjectWorkspaceState> {
  return request(`/projects/${encodeURIComponent(projectId)}/workspace`, {
    method: "PUT",
    body: JSON.stringify(payload),
  });
}

export function importProjectSources(
  projectId: string,
  payload: ProjectImportRequest,
): Promise<ProjectImportResult> {
  return request(`/projects/${encodeURIComponent(projectId)}/import`, {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function relinkProjectDirectory(
  projectId: string,
  payload: ProjectRelinkRequest,
): Promise<ProjectRelinkResult> {
  return request(`/projects/${encodeURIComponent(projectId)}/relink`, {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function createProjectSnapshot(payload: ProjectVersionRequest): Promise<ProjectSnapshotCreated> {
  return request("/projects/snapshots", { method: "POST", body: JSON.stringify(payload) });
}

export function prepareProjectRestore(projectId: string, versionId: string): Promise<ProjectRestoreResult> {
  return request(`/projects/${encodeURIComponent(projectId)}/versions/${encodeURIComponent(versionId)}/restore`, {
    method: "POST",
  });
}

export function formatDefaultProjectName(date = new Date(), existingNames: string[] = []): string {
  const yyyy = date.getFullYear();
  const mm = String(date.getMonth() + 1).padStart(2, "0");
  const dd = String(date.getDate()).padStart(2, "0");
  const base = tr("projects.clientProject", { yyyy, mm, dd });
  const used = new Set(existingNames.map((n) => n.trim()));
  if (!used.has(base)) return base;
  for (let i = 2; i < 100; i += 1) {
    const candidate = `${base} (${i})`;
    if (!used.has(candidate)) return candidate;
  }
  return `${base} (${Date.now() % 1000})`;
}

export function loadProjectHubPreferences(): ProjectHubPreferences {
  const defaults: ProjectHubPreferences = {
    lastProjectId: null,
    autoOpenLastProject: false,
    legacyWorkspaceMigrated: false,
    modelSetupPromptHandled: false,
  };
  try {
    if (typeof window === "undefined" || !window.localStorage) return defaults;
    const raw = window.localStorage.getItem(HUB_PREFS_STORAGE_KEY);
    if (!raw) return defaults;
    const parsed = JSON.parse(raw) as Partial<ProjectHubPreferences>;
    return {
      lastProjectId: typeof parsed.lastProjectId === "string" && parsed.lastProjectId ? parsed.lastProjectId : null,
      autoOpenLastProject: Boolean(parsed.autoOpenLastProject),
      legacyWorkspaceMigrated: Boolean(parsed.legacyWorkspaceMigrated),
      modelSetupPromptHandled: Boolean(parsed.modelSetupPromptHandled),
    };
  } catch {
    return defaults;
  }
}

export function saveProjectHubPreferences(patch: Partial<ProjectHubPreferences>): ProjectHubPreferences {
  const merged = { ...loadProjectHubPreferences(), ...patch };
  try {
    if (typeof window !== "undefined" && window.localStorage) {
      window.localStorage.setItem(HUB_PREFS_STORAGE_KEY, JSON.stringify(merged));
    }
  } catch {
    // Ignore restricted storage errors.
  }
  return merged;
}

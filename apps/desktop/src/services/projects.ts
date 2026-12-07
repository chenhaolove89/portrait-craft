import { getApiBaseUrl } from "./client";
import type {
  ProjectRestoreResult,
  ProjectSnapshotCreated,
  ProjectSummary,
  ProjectVersionRequest,
} from "../types/project";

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
      headers: { "Content-Type": "application/json", ...init?.headers },
    });
  } catch {
    throw new ProjectRequestError("无法连接项目版本库，请检查后端服务是否运行。", 0);
  }
  if (!response.ok) {
    let message = `项目版本请求失败（${response.status}）`;
    try {
      const body = await response.json() as { detail?: string | Array<{ msg?: string }> };
      if (typeof body.detail === "string") message = body.detail;
      if (Array.isArray(body.detail)) message = body.detail.map((item) => item.msg).join("；");
    } catch {
      // Preserve the HTTP status for non-JSON errors.
    }
    throw new ProjectRequestError(message, response.status);
  }
  return await response.json() as T;
}

export function listProjects(): Promise<ProjectSummary[]> {
  return request("/projects");
}

export function createProjectSnapshot(payload: ProjectVersionRequest): Promise<ProjectSnapshotCreated> {
  return request("/projects/snapshots", { method: "POST", body: JSON.stringify(payload) });
}

export function prepareProjectRestore(projectId: string, versionId: string): Promise<ProjectRestoreResult> {
  return request(`/projects/${encodeURIComponent(projectId)}/versions/${encodeURIComponent(versionId)}/restore`, {
    method: "POST",
  });
}

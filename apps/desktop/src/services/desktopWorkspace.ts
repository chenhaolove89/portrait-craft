import { invoke, isTauri } from "@tauri-apps/api/core";
import { loadWorkspace, parseWorkspace, storeWorkspace } from "./workspace";
import type { PersistedWorkspace } from "./workspace";

let pendingWorkspace: PersistedWorkspace | null = null;
let writing: Promise<void> | null = null;

async function flushWrites(): Promise<void> {
  try {
    while (pendingWorkspace) {
      const workspace = pendingWorkspace;
      pendingWorkspace = null;
      await invoke<void>("save_editor_workspace", { workspace });
    }
  } finally {
    writing = null;
  }
}

export async function openWorkbench(): Promise<{ workspace: PersistedWorkspace | null; error: string | null }> {
  if (!isTauri()) return { workspace: loadWorkspace(), error: null };
  try {
    const saved = await invoke<unknown>("load_editor_workspace");
    if (saved === null) return { workspace: loadWorkspace(), error: null };
    const workspace = parseWorkspace(saved);
    if (!workspace) throw new Error("工作台记录格式无法读取。");
    return { workspace, error: null };
  } catch (reason) {
    const message = reason instanceof Error ? reason.message : String(reason);
    return { workspace: null, error: `读取本机工作台记录失败，已暂停自动保存。 ${message}` };
  }
}

export async function saveWorkbench(workspace: PersistedWorkspace): Promise<{ trimmed: boolean }> {
  if (!isTauri()) return storeWorkspace(workspace);
  pendingWorkspace = workspace;
  writing ??= flushWrites();
  await writing;
  return { trimmed: false };
}

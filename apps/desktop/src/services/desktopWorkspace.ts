import { tr } from "../i18n";
import { invoke, isTauri } from "@tauri-apps/api/core";
import { loadWorkspace, parseWorkspace, storeWorkspace } from "./workspace";
import type { PersistedWorkspace } from "./workspace";
import { WorkspaceWriter } from "./workspaceWriter";

let draftTrimmed = false;
export const draftWriter = new WorkspaceWriter<PersistedWorkspace>(async (workspace) => {
  if (isTauri()) {
    await invoke<void>("save_editor_workspace", { workspace });
    draftTrimmed = false;
  } else {
    draftTrimmed = storeWorkspace(workspace).trimmed;
  }
});

export async function openWorkbench(): Promise<{ workspace: PersistedWorkspace | null; error: string | null }> {
  if (!isTauri()) return { workspace: loadWorkspace(), error: null };
  try {
    const saved = await invoke<unknown>("load_editor_workspace");
    if (saved === null) return { workspace: loadWorkspace(), error: null };
    const workspace = parseWorkspace(saved);
    if (!workspace) throw new Error(tr("desktopWorkspace.unreadableWorkspaceFormat"));
    return { workspace, error: null };
  } catch (reason) {
    const message = reason instanceof Error ? reason.message : String(reason);
    return { workspace: null, error: tr("desktopWorkspace.workspaceReadFailedAutosavePaused", { message }) };
  }
}

export async function saveWorkbench(workspace: PersistedWorkspace): Promise<{ trimmed: boolean }> {
  draftWriter.stage(workspace);
  await draftWriter.flush();
  return { trimmed: draftTrimmed };
}

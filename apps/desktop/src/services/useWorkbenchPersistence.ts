import { tr } from "../i18n";
/** Encapsulates either per-project backend workspace autosave or legacy standalone workbench save. */

import { useEffect, useRef } from "react";
import type { MutableRefObject } from "react";
import type { CullingState } from "./culling";
import type { ImportScope } from "./delivery";
import { saveWorkbench } from "./desktopWorkspace";
import { buildProjectWorkspaceUpdatePayload } from "./projectWorkspaceAdapter";
import type { RecipeSyncBatch } from "./recipeSync";
import type { ImageEditHistory } from "./workspace";
import type { ComputeMode, FolderInspection, WorkbenchRecipe } from "../types/api";
import type {
  ProjectSummary,
  ProjectWorkspacePhoto,
  ProjectWorkspaceUpdateRequest,
} from "../types/project";

export function useWorkbenchPersistence(params: {
  workspaceError: string | null;
  activeProject?: ProjectSummary | null;
  existingProjectPhotos?: Record<string, ProjectWorkspacePhoto>;
  onPersistProjectWorkspace?: (payload: ProjectWorkspaceUpdateRequest) => void;
  inputDir: string;
  outputDir: string;
  recursive: boolean;
  computeMode: ComputeMode;
  previewSource: string;
  importScope: ImportScope;
  importedPaths: string[];
  images: FolderInspection["images"] | undefined;
  recipe: WorkbenchRecipe;
  histories: Record<string, ImageEditHistory>;
  culling: CullingState;
  lastSync: RecipeSyncBatch | null;
  persistenceTrimShown: MutableRefObject<boolean>;
  persistenceErrorShown: MutableRefObject<boolean>;
  setEditorFeedback: (msg: string | null) => void;
}) {
  const {
    workspaceError,
    activeProject,
    existingProjectPhotos,
    onPersistProjectWorkspace,
    inputDir,
    outputDir,
    recursive,
    computeMode,
    previewSource,
    importScope,
    importedPaths,
    images,
    recipe,
    histories,
    culling,
    lastSync,
    persistenceTrimShown,
    persistenceErrorShown,
    setEditorFeedback,
  } = params;

  // Refresh metadata after a successful write without scheduling another identical save.
  const savedPhotos = useRef(existingProjectPhotos);
  useEffect(() => { savedPhotos.current = existingProjectPhotos; }, [existingProjectPhotos]);

  useEffect(() => {
    if (workspaceError) return;
    if (activeProject && onPersistProjectWorkspace) {
      onPersistProjectWorkspace(
        buildProjectWorkspaceUpdatePayload({
          inputDir,
          sourceDirs: activeProject.source_dirs,
          outputDir,
          computeMode,
          previewPath: previewSource,
          importScope,
          importedPaths,
          images: images ?? [],
          activeRecipe: recipe,
          histories,
          culling,
          lastSync,
          existingPhotos: savedPhotos.current,
        }),
      );
      return;
    }

    let active = true;
    void saveWorkbench({
      version: 1,
      input_dir: inputDir,
      output_dir: outputDir,
      ...(recursive ? { recursive: true } : {}),
      compute_mode: computeMode,
      preview_path: previewSource,
      import_scope: importScope,
      ...(importScope === "paths" && importedPaths.length ? { imported_paths: importedPaths } : {}),
      active_recipe: recipe,
      histories,
      last_sync: lastSync ?? undefined,
    })
      .then((saved) => {
        if (active && saved.trimmed && !persistenceTrimShown.current) {
          persistenceTrimShown.current = true;
          setEditorFeedback(tr("useWorkbenchPersistence.olderUndoEntriesTrimmedCurrentEdits"));
        }
      })
      .catch((error) => {
        if (active && !persistenceErrorShown.current) {
          persistenceErrorShown.current = true;
          setEditorFeedback(
            tr("useWorkbenchPersistence.couldNotSaveLocalEditHistory", { value: error instanceof Error ? error.message : String(error) }),
          );
        }
      });
    return () => {
      active = false;
    };
  }, [
    activeProject,
    computeMode,
    culling,
    histories,
    images,
    importScope,
    importedPaths,
    inputDir,
    lastSync,
    onPersistProjectWorkspace,
    outputDir,
    persistenceErrorShown,
    persistenceTrimShown,
    previewSource,
    recipe,
    recursive,
    setEditorFeedback,
    workspaceError,
  ]);
}

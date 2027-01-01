import { tr } from "../i18n";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { CullingState } from "./culling";
import type { ImageEditHistory } from "./workspace";
import type { WorkbenchRecipe } from "../types/api";
import type {
  AccountInput,
  CollaborationConnection,
  CollaborationSession,
  CollaborationStatus,
  OriginalStorageStatus,
  ProjectEvent,
  ProjectRole,
  SharedImage,
  SharedProjectDetail,
  SharedProjectSummary,
  SourceFingerprint,
  StoredCollaborationSession,
} from "../types/collaboration";
import {
  CollaborationClient,
  CollaborationRequestError,
  clearCollaborationSession,
  connectCollaborationSocket,
  initialCollaborationUrl,
  normalizeCollaborationUrl,
  readCollaborationSession,
  storeCollaborationSession,
} from "./collaboration";
import { fingerprintImages } from "./client";
import { saveOriginalFile } from "./originalTransfer";
import { createHistory } from "./useEditHistory";
import { recipeForNewPhoto } from "./workflowPipeline";
import {
  appendRemoteHistory,
  applyRemoteCulling,
  createSharedImageId,
  createSharedImageUpdate,
  localImageContent,
  matchSharedSources,
  planSharedImage,
  sameImageContent,
  sharedImageContent,
  type LocalImageContent,
  type SharedImageState,
} from "./collaborationSync";

const EMPTY_IMAGES: Record<string, SharedImageState> = {};

interface SharedWorkspaceOptions {
  imagePaths: string[];
  previewPath: string;
  fallbackRecipe: WorkbenchRecipe;
  histories: Record<string, ImageEditHistory>;
  culling: CullingState;
  replaceHistories: (update: (current: Record<string, ImageEditHistory>) => Record<string, ImageEditHistory>) => void;
  onCulling: (update: (current: CullingState) => CullingState) => void;
  onRemoteChange: (path: string) => void;
}

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : tr("useSharedWorkspace.collaborationFailedTryAgainLater");
}

function uniquePaths(paths: readonly string[]): string[] {
  return [...new Set(paths.map((path) => path.trim()).filter(Boolean))];
}

function basename(path: string): string {
  return path.split(/[\\/]/).pop()?.toLocaleLowerCase() ?? "";
}

export function useSharedWorkspace(options: SharedWorkspaceOptions) {
  const [initial] = useState(() => {
    const session = readCollaborationSession();
    return { session, serverUrl: session?.server_url ?? initialCollaborationUrl() };
  });
  const [serverUrl, setServerUrl] = useState(initial.serverUrl);
  const [session, setSession] = useState<StoredCollaborationSession | null>(initial.session);
  const [status, setStatus] = useState<CollaborationStatus | null>(null);
  const [originalStorage, setOriginalStorage] = useState<OriginalStorageStatus | null>(null);
  const [projects, setProjects] = useState<SharedProjectSummary[]>([]);
  const [project, setProject] = useState<SharedProjectDetail | null>(null);
  const [images, setImages] = useState<Record<string, SharedImageState>>(EMPTY_IMAGES);
  const [connection, setConnection] = useState<CollaborationConnection>("offline");
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const viewRef = useRef(options);
  viewRef.current = options;
  const sessionRef = useRef(session);
  sessionRef.current = session;
  const projectRef = useRef(project);
  projectRef.current = project;
  const imagesRef = useRef(images);
  imagesRef.current = images;
  const busyRef = useRef(false);
  const generationRef = useRef(0);
  const projectsSeqRef = useRef(0);

  const updateImages = useCallback((imageId: string, state: SharedImageState) => {
    const next = { ...imagesRef.current, [imageId]: state };
    imagesRef.current = next;
    setImages(next);
  }, []);

  const replaceImages = useCallback((next: Record<string, SharedImageState>) => {
    imagesRef.current = next;
    setImages(next);
  }, []);

  const updateProject = useCallback((next: SharedProjectDetail | null) => {
    projectRef.current = next;
    setProject(next);
  }, []);

  const clearWorkspace = useCallback(() => {
    generationRef.current += 1;
    setProjects([]);
    updateProject(null);
    replaceImages(EMPTY_IMAGES);
    setConnection("offline");
  }, [replaceImages, updateProject]);

  const localContent = useCallback((path: string, fallback = false): LocalImageContent | undefined => {
    const view = viewRef.current;
    const history = view.histories[path];
    const cull = view.culling[path];
    const hasLocalCulling = Boolean(
      cull &&
      ((cull.rating ?? 0) > 0 ||
        (cull.flag && cull.flag !== "none") ||
        (typeof cull.comment === "string" && cull.comment.trim().length > 0)),
    );
    const recipe =
      history?.entries[history.index]?.recipe ??
      (fallback || hasLocalCulling
        ? (path === view.previewPath ? view.fallbackRecipe : recipeForNewPhoto(view.fallbackRecipe))
        : undefined);
    return recipe ? localImageContent(recipe, view.culling, path) : undefined;
  }, []);

  const ensureLocalBaselineHistory = useCallback((path: string, image: SharedImage) => {
    if (!path || viewRef.current.histories[path]) return;
    const normalizedRecipe = sharedImageContent(image).recipe;
    const baseline = createHistory(normalizedRecipe, image.updated_at);
    viewRef.current = {
      ...viewRef.current,
      histories: { ...viewRef.current.histories, [path]: baseline },
    };
    viewRef.current.replaceHistories((current) =>
      current[path] ? current : { ...current, [path]: createHistory(normalizedRecipe, image.updated_at) },
    );
  }, []);

  const applyRemote = useCallback((path: string, image: SharedImage) => {
    const nextHistories = appendRemoteHistory(viewRef.current.histories, path, image);
    const nextCulling = applyRemoteCulling(viewRef.current.culling, path, image);
    viewRef.current = {
      ...viewRef.current,
      histories: nextHistories,
      culling: nextCulling,
    };
    viewRef.current.replaceHistories((current) => appendRemoteHistory(current, path, image));
    viewRef.current.onCulling((current) => applyRemoteCulling(current, path, image));
    // An existing rendered preview no longer represents the newly received recipe.
    viewRef.current.onRemoteChange(path);
  }, []);

  const receiveImage = useCallback((projectId: string, value: SharedImage, projectRevision?: number) => {
    if (projectRef.current?.project_id !== projectId) return;
    const current = imagesRef.current[value.image_id] ?? {};
    const local = current.localPath ? localContent(current.localPath) : undefined;
    const plan = planSharedImage(current, value, current.localPath, local);
    if (plan.apply && plan.state.localPath) applyRemote(plan.state.localPath, plan.state.server!);
    updateImages(value.image_id, plan.state);
    const active = projectRef.current;
    if (active?.project_id === projectId) {
      const others = active.images.filter((image) => image.image_id !== value.image_id);
      updateProject({
        ...active, revision: Math.max(active.revision, projectRevision ?? active.revision),
        images: [...others, plan.state.server ?? value],
      });
    }
  }, [applyRemote, localContent, updateImages, updateProject]);

  const updateProjectDetail = useCallback((detail: SharedProjectDetail) => {
    const active = projectRef.current;
    if (active?.project_id !== detail.project_id) return;
    updateProject({
      ...detail, revision: Math.max(active.revision, detail.revision), images: active.images,
    });
  }, [updateProject]);

  const reportError = useCallback((reason: unknown) => {
    setError(errorMessage(reason));
    if (reason instanceof CollaborationRequestError && reason.status === 401) {
      clearCollaborationSession();
      sessionRef.current = null;
      setSession(null);
      clearWorkspace();
    }
  }, [clearWorkspace]);

  const run = useCallback(async (operation: string, task: () => Promise<void>) => {
    if (busyRef.current) return;
    busyRef.current = true;
    setBusy(operation);
    setError(null);
    setNotice(null);
    const startToken = sessionRef.current?.token ?? null;
    const startGeneration = generationRef.current;
    try {
      await task();
    } catch (reason) {
      const stillCurrent =
        operation === "login"
          ? generationRef.current === startGeneration
          : (sessionRef.current?.token ?? null) === startToken;
      if (stillCurrent) {
        reportError(reason);
      }
    } finally {
      busyRef.current = false;
      setBusy(null);
    }
  }, [reportError]);

  const fingerprintPaths = useCallback(async (paths: readonly string[]): Promise<SourceFingerprint[]> => {
    const unique = uniquePaths(paths);
    const result: SourceFingerprint[] = [];
    for (let index = 0; index < unique.length; index += 1500) {
      result.push(...await fingerprintImages(unique.slice(index, index + 1500)));
    }
    return result;
  }, []);

  const matchSources = useCallback(async (generation?: number) => {
    const active = projectRef.current;
    const account = sessionRef.current;
    if (!active || !account) return;
    const sources = await fingerprintPaths([
      ...viewRef.current.imagePaths, viewRef.current.previewPath,
    ]);
    if (generation !== undefined && generation !== generationRef.current) return;
    if (projectRef.current?.project_id !== active.project_id || sessionRef.current?.token !== account.token) return;
    const serverImages = Object.values(imagesRef.current).flatMap((state) => state.server ? [state.server] : []);
    const paths = matchSharedSources(serverImages, sources);
    for (const image of serverImages) {
      const path = paths[image.image_id];
      const prev = imagesRef.current[image.image_id] ?? {};
      const latest = prev.server ?? image;
      const pathChanged = path !== prev.localPath;
      // Re-matching is authoritative: whenever a matched path changes or disappears,
      // drop the previous path's base so an intermediate missing-original match cannot
      // carry stale base onto a newly rebound local path.
      const current: SharedImageState = pathChanged
        ? { server: latest, pending: { image: latest, reason: "missing_original" } }
        : { ...prev, localPath: undefined };
      const plan = planSharedImage(current, latest, path, path ? localContent(path) : undefined);
      if (plan.apply && plan.state.localPath) applyRemote(plan.state.localPath, plan.state.server!);
      updateImages(image.image_id, plan.state);
    }
  }, [applyRemote, fingerprintPaths, localContent, updateImages]);

  const refreshDetail = useCallback(async (projectId: string) => {
    const account = sessionRef.current;
    if (!account) return;
    const generation = generationRef.current;
    try {
      const detail = await new CollaborationClient(account.server_url).project(account.token, projectId);
      if (
        generation !== generationRef.current ||
        sessionRef.current?.token !== account.token ||
        projectRef.current?.project_id !== projectId
      ) return;
      updateProjectDetail(detail);
    } catch (reason) {
      if (generation !== generationRef.current || sessionRef.current?.token !== account.token) return;
      reportError(reason);
    }
  }, [reportError, updateProjectDetail]);

  const receiveEvent = useCallback((projectId: string, event: ProjectEvent) => {
    if (projectRef.current?.project_id !== projectId) return;
    if (event.image) receiveImage(projectId, event.image, event.revision);
    else void refreshDetail(projectId);
  }, [receiveImage, refreshDetail]);

  const resync = useCallback(async (projectId: string, initialAfter: number) => {
    const account = sessionRef.current;
    if (!account) return;
    const generation = generationRef.current;
    let after = initialAfter;
    try {
      for (let pages = 0; pages < 20; pages += 1) {
        const page = await new CollaborationClient(account.server_url).events(account.token, projectId, after);
        if (
          generation !== generationRef.current ||
          projectRef.current?.project_id !== projectId ||
          sessionRef.current?.token !== account.token
        ) return;
        for (const event of page.events) receiveEvent(projectId, event);
        after = page.events.at(-1)?.revision ?? after;
        if (!page.has_more) break;
        if (!page.events.length) throw new Error(tr("useSharedWorkspace.collaborationEventPagingStalledReopenThe"));
      }
      if (
        !after &&
        generation === generationRef.current &&
        projectRef.current?.project_id === projectId &&
        sessionRef.current?.token === account.token
      ) {
        await refreshDetail(projectId);
      }
    } catch (reason) {
      if (generation !== generationRef.current || sessionRef.current?.token !== account.token) return;
      reportError(reason);
    }
  }, [receiveEvent, refreshDetail, reportError]);

  const activateProject = useCallback(async (detail: SharedProjectDetail, generation?: number) => {
    updateProject(detail);
    replaceImages(Object.fromEntries(detail.images.map((image) => [image.image_id, {
      server: image, pending: { image, reason: "missing_original" as const },
    }])));
    await matchSources(generation);
  }, [matchSources, replaceImages, updateProject]);

  const openProject = useCallback((projectId: string) => run("open", async () => {
    const account = sessionRef.current;
    if (!account) throw new Error(tr("useSharedWorkspace.signInToCollaborateFirst"));
    const generation = ++generationRef.current;
    updateProject(null);
    replaceImages(EMPTY_IMAGES);
    const detail = await new CollaborationClient(account.server_url).project(account.token, projectId);
    if (generation !== generationRef.current || sessionRef.current?.token !== account.token) return;
    await activateProject(detail, generation);
    if (
      generation !== generationRef.current ||
      sessionRef.current?.token !== account.token ||
      projectRef.current?.project_id !== detail.project_id
    ) return;
    const missing = detail.images.length;
    const matched = Object.values(imagesRef.current).filter((state) => state.localPath).length;
    setNotice(tr("useSharedWorkspace.openedMatchedLocalOriginals", { name: detail.name, matched, value: missing - matched > 0 ? tr("useSharedWorkspace.pending", { matched: missing - matched }) : "" }));
  }), [activateProject, replaceImages, run, updateProject]);

  const matchOriginals = useCallback(() => run("match", async () => {
    const account = sessionRef.current;
    const active = projectRef.current;
    if (!account || !active) return;
    const generation = generationRef.current;
    await matchSources(generation);
    if (
      generation !== generationRef.current ||
      sessionRef.current?.token !== account.token ||
      projectRef.current?.project_id !== active.project_id
    ) return;
    const matched = Object.values(imagesRef.current).filter((state) => state.localPath).length;
    const pending = Object.values(imagesRef.current).filter((state) => state.pending).length;
    setNotice(tr("useSharedWorkspace.matchedOriginalsBySha256Items", { matched, pending }));
  }), [matchSources, run]);

  const importImages = useCallback(() => run("import", async () => {
    const active = projectRef.current;
    const account = sessionRef.current;
    if (!active || !account) throw new Error(tr("useSharedWorkspace.openASharedProjectFirst"));
    if (active.role === "viewer") throw new Error(tr("useSharedWorkspace.viewersCannotImportOrEditShared"));
    const generation = generationRef.current;
    const sources = await fingerprintPaths([...viewRef.current.imagePaths, viewRef.current.previewPath]);
    if (generation !== generationRef.current || projectRef.current?.project_id !== active.project_id) return;
    let imported = 0;
    let skipped = 0;
    const importedHashes = new Set<string>();
    for (const source of sources) {
      if (generation !== generationRef.current || projectRef.current?.project_id !== active.project_id) return;
      const serverImages = Object.values(imagesRef.current).flatMap((state) => state.server ? [state.server] : []);
      if (serverImages.some((image) => image.source_sha256 === source.source_sha256) || importedHashes.has(source.source_sha256)) {
        skipped += 1;
        continue;
      }
      const local = localContent(source.source_path, true)!;
      const update = createSharedImageUpdate({ fingerprint: source, local });
      const event = await new CollaborationClient(account.server_url).saveImage(
        account.token, active.project_id, update.imageId, update,
      );
      if (generation !== generationRef.current || projectRef.current?.project_id !== active.project_id) return;
      if (!event.image) throw new Error(tr("useSharedWorkspace.theCollaborationServiceReturnedNoShared"));
      const existing = imagesRef.current[update.imageId] ?? {};
      const newestBase =
        existing.base && existing.base.revision > event.image.revision
          ? existing.base
          : event.image;
      const newestServer =
        existing.server && existing.server.revision > event.image.revision
          ? existing.server
          : event.image;
      const nextPending =
        newestServer.revision > newestBase.revision ? existing.pending : undefined;
      ensureLocalBaselineHistory(source.source_path, newestBase);
      updateImages(update.imageId, {
        ...existing,
        localPath: source.source_path,
        base: newestBase,
        server: newestServer,
        pending: nextPending,
      });
      const currentProject = projectRef.current;
      if (currentProject?.project_id === active.project_id) updateProject({
        ...currentProject,
        revision: Math.max(currentProject.revision, event.revision),
        images: [...currentProject.images.filter((image) => image.image_id !== update.imageId), newestServer],
      });
      importedHashes.add(source.source_sha256);
      imported += 1;
    }
    if (generation !== generationRef.current) return;
    await matchSources(generation);
    if (generation !== generationRef.current) return;
    setNotice(tr("useSharedWorkspace.importedRecipesLocalBrushesAndPicks", { imported, skipped }));
  }), [ensureLocalBaselineHistory, fingerprintPaths, localContent, matchSources, run, updateImages, updateProject]);

  const importOriginals = useCallback((files: readonly File[]) => run("import", async () => {
    const active = projectRef.current;
    const account = sessionRef.current;
    if (!active || !account) throw new Error(tr("useSharedWorkspace.openASharedProjectFirst"));
    if (active.role === "viewer") throw new Error(tr("useSharedWorkspace.viewersCannotUploadOrEditShared"));
    if (!files.length) return;
    const generation = generationRef.current;
    const client = new CollaborationClient(account.server_url);
    const storage = await client.originalStatus();
    if (generation !== generationRef.current) return;
    setOriginalStorage(storage);
    if (!storage.enabled) throw new Error(tr("useSharedWorkspace.objectStorageForOriginalsIsNot"));
    const oversized = files.find((file) => file.size > storage.max_original_bytes);
    if (oversized) {
      throw new Error(tr("useSharedWorkspace.exceedsTheServerLimitOfBytes", { name: oversized.name, max_original_bytes: storage.max_original_bytes }));
    }

    // Browser File objects carry bytes, not readable native paths. Only fingerprint
    // same-named library candidates to recover an existing local editing history.
    const names = new Set(files.map((file) => file.name.toLocaleLowerCase()));
    const candidates = uniquePaths([...viewRef.current.imagePaths, viewRef.current.previewPath])
      .filter((path) => names.has(basename(path)));
    const sources = await fingerprintPaths(candidates);
    if (generation !== generationRef.current || projectRef.current?.project_id !== active.project_id) return;
    let imported = 0;
    let attached = 0;
    let skipped = 0;
    for (const file of files) {
      if (generation !== generationRef.current || projectRef.current?.project_id !== active.project_id) return;
      const previousImages = imagesRef.current;
      const receipt = await client.uploadOriginal(
        account.token, active.project_id, createSharedImageId(), file,
      );
      if (generation !== generationRef.current || projectRef.current?.project_id !== active.project_id) return;
      if (receipt.original_available) {
        if (previousImages[receipt.image_id]?.server?.original_available) {
          skipped += 1;
          continue;
        }
        const detail = await client.project(account.token, active.project_id);
        if (generation !== generationRef.current || projectRef.current?.project_id !== active.project_id) return;
        const updated = detail.images.find((image) => image.image_id === receipt.image_id);
        if (!updated?.original_available) throw new Error(tr("useSharedWorkspace.theServerCouldNotConfirmThe"));
        receiveImage(active.project_id, updated, detail.revision);
        attached += 1;
        continue;
      }
      const matches = sources.filter((source) =>
        source.source_sha256 === receipt.source_sha256 &&
        source.source_size_bytes === receipt.source_size_bytes);
      const named = matches.filter((source) => source.filename.toLocaleLowerCase() === file.name.toLocaleLowerCase());
      const source = matches.length === 1 ? matches[0] : named.length === 1 ? named[0] : undefined;
      const { fallbackRecipe } = viewRef.current;
      const local = source
        ? localContent(source.source_path, true)!
        : localImageContent(recipeForNewPhoto(fallbackRecipe), {}, "");
      const update = createSharedImageUpdate({
        imageId: receipt.image_id, originalUploadId: receipt.upload_id,
        fingerprint: {
          source_path: source?.source_path ?? "", filename: receipt.filename,
          source_sha256: receipt.source_sha256, source_size_bytes: receipt.source_size_bytes,
        },
        local,
      });
      const event = await client.saveImage(account.token, active.project_id, receipt.image_id, update);
      if (generation !== generationRef.current || projectRef.current?.project_id !== active.project_id) return;
      if (!event.image) throw new Error(tr("useSharedWorkspace.theCollaborationServiceDidNotReturn"));
      const existing = imagesRef.current[receipt.image_id] ?? {};
      const newestBase =
        existing.base && existing.base.revision > event.image.revision
          ? existing.base
          : event.image;
      const newestServer =
        existing.server && existing.server.revision > event.image.revision
          ? existing.server
          : event.image;
      const nextPending =
        newestServer.revision > newestBase.revision ? existing.pending : undefined;
      if (source?.source_path) {
        ensureLocalBaselineHistory(source.source_path, newestBase);
      }
      updateImages(receipt.image_id, {
        ...existing,
        localPath: source?.source_path ?? existing.localPath,
        base: newestBase,
        server: newestServer,
        pending: nextPending,
      });
      const currentProject = projectRef.current;
      if (currentProject?.project_id === active.project_id) updateProject({
        ...currentProject,
        revision: Math.max(currentProject.revision, event.revision),
        images: [...currentProject.images.filter((image) => image.image_id !== receipt.image_id), newestServer],
      });
      imported += 1;
    }
    if (generation !== generationRef.current) return;
    await matchSources(generation);
    if (generation !== generationRef.current) return;
    setNotice(tr("useSharedWorkspace.uploadedAndImportedOriginalsFilledIn", { imported, attached, skipped }));
  }), [ensureLocalBaselineHistory, fingerprintPaths, localContent, matchSources, receiveImage, run, updateImages, updateProject]);

  const downloadOriginal = useCallback((imageId: string) => run("download", async () => {
    const active = projectRef.current;
    const account = sessionRef.current;
    const image = imagesRef.current[imageId]?.server;
    if (!active || !account || !image) throw new Error(tr("useSharedWorkspace.openASharedProjectFirst"));
    if (!image.original_available) throw new Error(tr("useSharedWorkspace.theServerHasNotReceivedThis"));
    const generation = generationRef.current;
    const client = new CollaborationClient(account.server_url);
    const saved = await saveOriginalFile(
      () => client.downloadOriginal(account.token, active.project_id, imageId), image.filename,
    );
    if (
      saved &&
      generation === generationRef.current &&
      sessionRef.current?.token === account.token &&
      projectRef.current?.project_id === active.project_id
    ) {
      setNotice(tr("useSharedWorkspace.savedAddTheDownloadFolderTo", { filename: image.filename }));
    }
  }), [run]);

  const saveImage = useCallback((requestedId?: string, force = false, expectedForceRevision?: number) => run("save", async () => {
    const active = projectRef.current;
    const account = sessionRef.current;
    if (!active || !account) throw new Error(tr("useSharedWorkspace.openASharedProjectFirst"));
    if (active.role === "viewer") throw new Error(tr("useSharedWorkspace.viewersCannotSaveSharedChanges"));
    const generation = generationRef.current;
    const imageId = requestedId ?? Object.entries(imagesRef.current)
      .find(([, state]) => state.localPath === viewRef.current.previewPath)?.[0];
    if (!imageId) throw new Error(tr("useSharedWorkspace.thisPhotoHasNotBeenImported"));
    const current = imagesRef.current[imageId];
    if (!current?.localPath) throw new Error(tr("useSharedWorkspace.localOriginalMissingMatchTheCurrent"));
    const local = localContent(current.localPath, true)!;
    const base = current.base;
    if (!force && base && sameImageContent(local, sharedImageContent(base))) {
      if (current.server && current.server.revision !== base.revision) receiveImage(active.project_id, current.server);
      setNotice(tr("useSharedWorkspace.noChangesToSaveForThis"));
      return;
    }
    if (
      !force &&
      current.server &&
      (current.pending?.reason === "local_changes" ||
        current.server.revision !== (base?.revision ?? 0))
    ) {
      receiveImage(active.project_id, current.server);
      setNotice(tr("useSharedWorkspace.aCollaboratorUpdatedThisPhotoLocal"));
      return;
    }
    if (
      force &&
      expectedForceRevision !== undefined &&
      current.server &&
      current.server.revision !== expectedForceRevision
    ) {
      receiveImage(active.project_id, current.server);
      setNotice(tr("useSharedWorkspace.aCollaboratorJustPublishedANewer"));
      return;
    }
    const fingerprint = (await fingerprintPaths([current.localPath]))[0];
    if (generation !== generationRef.current || projectRef.current?.project_id !== active.project_id) return;
    const update = createSharedImageUpdate({
      imageId, base: current.server, fingerprint, local,
      forceRevision: force
        ? (expectedForceRevision ?? current.server?.revision ?? 0)
        : (base?.revision ?? 0),
    });
    let event: ProjectEvent;
    try {
      event = await new CollaborationClient(account.server_url).saveImage(
        account.token, active.project_id, imageId, update,
      );
    } catch (reason) {
      if (generation !== generationRef.current) return;
      if (reason instanceof CollaborationRequestError && reason.status === 409 && reason.currentImage) {
        receiveImage(active.project_id, reason.currentImage);
        setNotice(tr("useSharedWorkspace.aNewerVersionExistsOnThe"));
        return;
      }
      throw reason;
    }
    if (generation !== generationRef.current || projectRef.current?.project_id !== active.project_id) return;
    if (!event.image) throw new Error(tr("useSharedWorkspace.theCollaborationServiceDidNotReturn2"));
    // Own save succeeded: advance base to the saved revision even if local edits
    // occurred while the PUT was in flight so the user does not self-conflict.
    const latestState = imagesRef.current[imageId] ?? current;
    const newestBase =
      latestState.base && latestState.base.revision > event.image.revision
        ? latestState.base
        : event.image;
    const newestServer = latestState.server && latestState.server.revision > event.image.revision
      ? latestState.server
      : event.image;
    const nextPending = newestServer.revision > newestBase.revision ? latestState.pending : undefined;
    ensureLocalBaselineHistory(current.localPath, newestBase);
    updateImages(imageId, {
      ...latestState,
      base: newestBase,
      server: newestServer,
      pending: nextPending,
    });
    const currentProject = projectRef.current;
    if (currentProject?.project_id === active.project_id) {
      const others = currentProject.images.filter((image) => image.image_id !== event.image!.image_id);
      updateProject({
        ...currentProject,
        revision: Math.max(currentProject.revision, event.revision),
        images: [...others, newestServer],
      });
    }
    setNotice(tr("useSharedWorkspace.savedAtVersionNewLocalEdits", { filename: event.image.filename, revision: event.image.revision }));
  }), [ensureLocalBaselineHistory, fingerprintPaths, localContent, receiveImage, run, updateImages, updateProject]);

  const acceptPending = useCallback((imageId: string) => {
    const current = imagesRef.current[imageId];
    if (!current?.server || !current.localPath || !current.pending) return;
    applyRemote(current.localPath, current.server);
    updateImages(imageId, {
      ...current, base: current.server, pending: undefined,
    });
    setError(null);
    setNotice(tr("useSharedWorkspace.acceptedUndoToRecoverThePrevious", { filename: current.server.filename }));
  }, [applyRemote, updateImages]);

  const login = useCallback((input: AccountInput, bootstrap = false) => run("login", async () => {
    const url = normalizeCollaborationUrl(serverUrl);
    const generation = generationRef.current;
    const client = new CollaborationClient(url);
    const next = bootstrap ? await client.bootstrap(input) : await client.login(input.username, input.password);
    if (generation !== generationRef.current) return;
    clearWorkspace();
    const stored = storeCollaborationSession(next, url);
    sessionRef.current = stored;
    setSession(stored);
    setStatus((current) =>
      current
        ? { ...current, enabled: true, needs_bootstrap: false }
        : { enabled: true, needs_bootstrap: false },
    );
    setServerUrl(url);
    setNotice(tr("useSharedWorkspace.signedInAs", { display_name: next.user.display_name }));
  }), [clearWorkspace, run, serverUrl]);

  const changeServer = useCallback((url: string) => {
    if (url === serverUrl) return;
    clearCollaborationSession();
    sessionRef.current = null;
    setSession(null);
    setProjects([]);
    setStatus(null);
    setOriginalStorage(null);
    setServerUrl(url);
    setError(null);
    setNotice(null);
    clearWorkspace();
  }, [clearWorkspace, serverUrl]);

  const logout = useCallback(async () => {
    const account = sessionRef.current;
    clearCollaborationSession();
    sessionRef.current = null;
    setSession(null);
    setProjects([]);
    setError(null);
    clearWorkspace();
    const logoutGen = generationRef.current;
    if (account) {
      try {
        await new CollaborationClient(account.server_url).logout(account.token);
      } catch {
        // The local bearer token is discarded even when the server is offline.
      }
    }
    if (generationRef.current === logoutGen && sessionRef.current === null) {
      setNotice(tr("useSharedWorkspace.signedOutLocalHistoryAndOriginals"));
    }
  }, [clearWorkspace]);

  const createUser = useCallback((input: AccountInput) => run("account", async () => {
    const account = sessionRef.current;
    if (!account) throw new Error(tr("useSharedWorkspace.signInAsAnAdministratorFirst"));
    const generation = generationRef.current;
    const created = await new CollaborationClient(account.server_url).createUser(account.token, input);
    if (generation !== generationRef.current || sessionRef.current?.token !== account.token) return;
    setNotice(tr("useSharedWorkspace.createdCollaboratorShareThePasswordThrough", { display_name: created.display_name, username: created.username }));
  }), [run]);

  const createProject = useCallback((name: string) => run("create", async () => {
    const account = sessionRef.current;
    if (!account) throw new Error(tr("useSharedWorkspace.signInToCollaborateFirst"));
    const generation = ++generationRef.current;
    const client = new CollaborationClient(account.server_url);
    const detail = await client.createProject(account.token, name);
    if (generation !== generationRef.current || sessionRef.current?.token !== account.token) return;
    const listSeq = ++projectsSeqRef.current;
    const listed = await client.listProjects(account.token);
    if (generation !== generationRef.current || sessionRef.current?.token !== account.token) return;
    if (projectsSeqRef.current === listSeq) {
      setProjects(listed);
    }
    await activateProject(detail, generation);
    if (
      generation !== generationRef.current ||
      sessionRef.current?.token !== account.token ||
      projectRef.current?.project_id !== detail.project_id
    ) return;
    setNotice(tr("useSharedWorkspace.createdSharedProjectImportYourLibrary", { name: detail.name }));
  }), [activateProject, run]);

  const addMember = useCallback((username: string, role: ProjectRole) => run("member", async () => {
    const account = sessionRef.current;
    const active = projectRef.current;
    if (!account || !active) return;
    const generation = generationRef.current;
    const detail = await new CollaborationClient(account.server_url).addMember(account.token, active.project_id, username, role);
    if (
      generation !== generationRef.current ||
      sessionRef.current?.token !== account.token ||
      projectRef.current?.project_id !== active.project_id
    ) return;
    updateProjectDetail(detail);
    setNotice(tr("useSharedWorkspace.invitedAs", { username, value: role === "editor" ? tr("collaborationPanel.editor") : tr("useSharedWorkspace.viewer") }));
  }), [run, updateProjectDetail]);

  const changeMember = useCallback((userId: string, role: ProjectRole) => run("member", async () => {
    const account = sessionRef.current;
    const active = projectRef.current;
    if (!account || !active) return;
    const generation = generationRef.current;
    const detail = await new CollaborationClient(account.server_url).changeMember(account.token, active.project_id, userId, role);
    if (
      generation !== generationRef.current ||
      sessionRef.current?.token !== account.token ||
      projectRef.current?.project_id !== active.project_id
    ) return;
    updateProjectDetail(detail);
    setNotice(tr("useSharedWorkspace.roleUpdatedPermissionsWillBeChecked"));
  }), [run, updateProjectDetail]);

  const removeMember = useCallback((userId: string) => run("member", async () => {
    const account = sessionRef.current;
    const active = projectRef.current;
    if (!account || !active) return;
    const generation = generationRef.current;
    const detail = await new CollaborationClient(account.server_url).removeMember(account.token, active.project_id, userId);
    if (
      generation !== generationRef.current ||
      sessionRef.current?.token !== account.token ||
      projectRef.current?.project_id !== active.project_id
    ) return;
    updateProjectDetail(detail);
    setNotice(tr("useSharedWorkspace.memberRemovedFutureReadsSavesAnd"));
  }), [run, updateProjectDetail]);

  useEffect(() => {
    let cancelled = false;
    let client: CollaborationClient;
    try {
      client = new CollaborationClient(serverUrl);
    } catch (reason) {
      setStatus(null);
      setError(errorMessage(reason));
      return;
    }
    void client.status().then(async (serviceStatus) => {
      if (cancelled) return;
      setStatus(serviceStatus);
      const storage = await client.originalStatus();
      if (cancelled) return;
      setOriginalStorage(storage);
      setError(null);
    }).catch((reason) => {
      if (!cancelled) reportError(reason);
    });
    return () => { cancelled = true; };
  }, [reportError, serverUrl]);

  const serviceEnabled = Boolean(status?.enabled);
  const sessionToken = session?.token ?? null;
  const sessionServerUrl = session?.server_url ?? null;

  useEffect(() => {
    if (!serviceEnabled || !sessionToken || !sessionServerUrl) return;
    let cancelled = false;
    let client: CollaborationClient;
    try {
      client = new CollaborationClient(serverUrl);
    } catch {
      return;
    }
    if (sessionServerUrl !== client.baseUrl) return;
    const listSeq = ++projectsSeqRef.current;
    void Promise.all([
      client.me(sessionToken), client.listProjects(sessionToken),
    ]).then(([identity, loaded]) => {
      if (cancelled) return;
      const refreshed = storeCollaborationSession(
        { user: identity.user, token: sessionToken, expires_at: identity.expires_at } as CollaborationSession,
        client.baseUrl,
      );
      const prev = sessionRef.current;
      const sessionUnchanged =
        prev !== null &&
        prev.token === refreshed.token &&
        prev.server_url === refreshed.server_url &&
        prev.expires_at === refreshed.expires_at &&
        JSON.stringify(prev.user) === JSON.stringify(refreshed.user);
      if (!sessionUnchanged) {
        sessionRef.current = refreshed;
        setSession(refreshed);
      }
      if (projectsSeqRef.current === listSeq) {
        setProjects(loaded);
      }
    }).catch((reason) => {
      if (!cancelled && sessionRef.current?.token === sessionToken) {
        reportError(reason);
      }
    });
    return () => { cancelled = true; };
  }, [reportError, serverUrl, serviceEnabled, sessionServerUrl, sessionToken]);

  useEffect(() => {
    const projectId = project?.project_id;
    if (!sessionToken || !sessionServerUrl || !projectId) {
      setConnection("offline");
      return;
    }
    return connectCollaborationSocket({
      baseUrl: sessionServerUrl,
      projectId,
      token: sessionToken,
      after: projectRef.current?.revision ?? 0,
      onEvent: (event) => receiveEvent(projectId, event),
      onResync: (after) => { void resync(projectId, after); },
      onStatus: setConnection,
      onFatal: (message) => {
        setError(message);
        clearCollaborationSession();
        sessionRef.current = null;
        setSession(null);
        clearWorkspace();
      },
    });
  }, [clearWorkspace, project?.project_id, receiveEvent, resync, sessionServerUrl, sessionToken]);

  useEffect(() => () => { generationRef.current += 1; }, []);

  const pending = useMemo(() => Object.values(images).flatMap((state) =>
    state.pending ? [state.pending] : [],
  ).sort((left, right) => left.image.filename.localeCompare(right.image.filename)), [images]);
  const matchedCount = useMemo(() => Object.values(images).filter((state) => state.localPath).length, [images]);
  const currentImage = useMemo(() => Object.entries(images).find(([, state]) =>
    state.localPath === options.previewPath,
  )?.[1], [images, options.previewPath]);

  return {
    serverUrl, session, status, originalStorage, projects, project, images, pending, matchedCount, currentImage,
    connection, busy, error, notice,
    login, logout, changeServer, createUser, createProject, openProject, matchOriginals,
    importImages, importOriginals, downloadOriginal, saveImage, acceptPending,
    addMember, changeMember, removeMember,
  };
}

export type SharedWorkspaceController = ReturnType<typeof useSharedWorkspace>;

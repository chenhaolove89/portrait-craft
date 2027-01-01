import { t } from "../i18n";
/**
 * Persistent shoot-project storage for Portrait Craft Mobile.
 *
 * Uses IndexedDB on browsers / Android WebView so each client shoot or outing
 * keeps its own isolated filmstrip, per-photo grading recipes, and default auto-preset.
 * Gracefully falls back to an in-memory Map in headless/SSR test environments.
 */

import type {
  MobileColorRecipe,
  MobilePortraitStrengths,
  MobileProject,
  MobileProjectPhotoRecord,
  MobileReshapeStrengths,
  MobileSceneAiSettings,
} from "../types/mobile";

const DB_NAME = "portrait_craft_mobile_projects_v1";
const DB_VERSION = 2;
const STORE_PROJECTS = "projects";
const STORE_PHOTOS = "project_photos";
const STORE_PHOTO_BLOBS = "photo_blobs";
const ACTIVE_PROJECT_KEY = "portrait_craft_mobile_active_project_v1";

export type PhotoEdits = Pick<
  MobileProjectPhotoRecord,
  | "recipe"
  | "strengths"
  | "reshape"
  | "sceneAi"
  | "perFaceOverrides"
  | "presetId"
  | "backendPreset"
  | "v2Selection"
>;

export type PhotoUpload = Required<Pick<MobileProjectPhotoRecord, "remotePath" | "remoteSha256" | "uploadedFullRaw">>;

interface PersistedPhotoBlobRecord {
  id: string;
  projectId: string;
  name: string;
  mimeType: string;
  blob: Blob;
  savedAt: string;
}

function cloneValue<T>(value: T): T {
  return JSON.parse(JSON.stringify(value)) as T;
}

function makeId(prefix: string): string {
  return `${prefix}_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 7)}`;
}

/** Generate default project name from creation date (YYYY-MM-DD), deduplicating same-day names. */
export function formatDateProjectName(
  now: Date = new Date(),
  existingNames: readonly string[] = [],
): string {
  const year = now.getFullYear();
  const month = String(now.getMonth() + 1).padStart(2, "0");
  const day = String(now.getDate()).padStart(2, "0");
  const base = `${year}-${month}-${day}`;
  const used = new Set(existingNames.map((n) => n.trim()));
  if (!used.has(base)) return base;
  let seq = 2;
  while (used.has(`${base} (${seq})`)) {
    seq += 1;
  }
  return `${base} (${seq})`;
}

export class MobileProjectStore {
  private readonly memoryProjects = new Map<string, MobileProject>();
  private readonly memoryPhotos = new Map<string, MobileProjectPhotoRecord>();
  private readonly memoryBlobs = new Map<string, PersistedPhotoBlobRecord>();
  private readonly useIndexedDb: boolean;

  constructor(forceMemory = false) {
    this.useIndexedDb =
      !forceMemory && typeof indexedDB !== "undefined" && indexedDB !== null;
  }

  private openDb(): Promise<IDBDatabase> {
    return new Promise((resolve, reject) => {
      const req = indexedDB.open(DB_NAME, DB_VERSION);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(STORE_PROJECTS)) {
          db.createObjectStore(STORE_PROJECTS, { keyPath: "id" });
        }
        if (!db.objectStoreNames.contains(STORE_PHOTOS)) {
          const store = db.createObjectStore(STORE_PHOTOS, { keyPath: "id" });
          store.createIndex("by_project", "projectId", { unique: false });
        }
        if (!db.objectStoreNames.contains(STORE_PHOTO_BLOBS)) {
          const blobStore = db.createObjectStore(STORE_PHOTO_BLOBS, { keyPath: "id" });
          blobStore.createIndex("by_project", "projectId", { unique: false });
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error ?? new Error(t("store.open")));
    });
  }

  private async runTx<T>(
    stores: string[],
    mode: IDBTransactionMode,
    work: (tx: IDBTransaction) => Promise<T>,
  ): Promise<T> {
    const db = await this.openDb();
    try {
      const tx = db.transaction(stores, mode);
      const committed = new Promise<void>((resolve, reject) => {
        tx.oncomplete = () => resolve();
        tx.onabort = () => reject(tx.error ?? new Error(t("store.abort")));
      });
      const [result] = await Promise.all([work(tx), committed]);
      return result;
    } finally {
      db.close();
    }
  }

  private idbReq<T>(request: IDBRequest<T>): Promise<T> {
    return new Promise((resolve, reject) => {
      request.onsuccess = () => resolve(request.result);
      request.onerror = () => reject(request.error ?? new Error(t("store.request")));
    });
  }

  public getSavedActiveProjectId(): string | null {
    try {
      if (typeof window === "undefined" || !window.localStorage) return null;
      return window.localStorage.getItem(ACTIVE_PROJECT_KEY);
    } catch {
      return null;
    }
  }

  public saveActiveProjectId(projectId: string): void {
    try {
      if (typeof window === "undefined" || !window.localStorage) return;
      window.localStorage.setItem(ACTIVE_PROJECT_KEY, projectId);
    } catch {
      // Ignore storage quota / privacy mode errors.
    }
  }

  public async listProjects(): Promise<MobileProject[]> {
    let items: MobileProject[];
    if (!this.useIndexedDb) {
      items = Array.from(this.memoryProjects.values()).map((p) => cloneValue(p));
    } else {
      items = await this.runTx([STORE_PROJECTS], "readonly", async (tx) => {
        const all = await this.idbReq(tx.objectStore(STORE_PROJECTS).getAll());
        return (all as MobileProject[]) ?? [];
      });
    }
    return items.sort((a, b) => b.updatedAt.localeCompare(a.updatedAt));
  }

  public async createProject(
    name: string,
    autoPresetId: string | null = null,
    watchFolderHint = "",
  ): Promise<MobileProject> {
    const nowDate = new Date();
    const now = nowDate.toISOString();
    let finalName = name.trim();
    if (!finalName) {
      const existing = await this.listProjects();
      finalName = formatDateProjectName(
        nowDate,
        existing.map((p) => p.name),
      );
    }
    const project: MobileProject = {
      id: makeId("proj"),
      name: finalName,
      createdAt: now,
      updatedAt: now,
      autoPresetId,
      watchFolderHint,
      photoCount: 0,
      coverThumbUrl: null,
      desktopProjectId: null,
    };
    if (!this.useIndexedDb) {
      this.memoryProjects.set(project.id, cloneValue(project));
    } else {
      await this.runTx([STORE_PROJECTS], "readwrite", async (tx) => {
        await this.idbReq(tx.objectStore(STORE_PROJECTS).put(project));
      });
    }
    this.saveActiveProjectId(project.id);
    return project;
  }

  public async ensureActiveProject(): Promise<{
    active: MobileProject;
    all: MobileProject[];
  }> {
    let all = await this.listProjects();
    if (all.length === 0) {
      const created = await this.createProject(formatDateProjectName());
      return { active: created, all: [created] };
    }
    const savedId = this.getSavedActiveProjectId();
    const active = all.find((p) => p.id === savedId) ?? all[0];
    this.saveActiveProjectId(active.id);
    return { active, all };
  }

  public async updateProjectMeta(
    projectId: string,
    patch: Partial<
      Pick<
        MobileProject,
        | "name"
        | "autoPresetId"
        | "watchFolderHint"
        | "photoCount"
        | "coverThumbUrl"
        | "desktopProjectId"
      >
    >,
  ): Promise<MobileProject> {
    const all = await this.listProjects();
    const existing = all.find((p) => p.id === projectId);
    if (!existing) {
      throw new Error(t("store.notFound", { id: projectId }));
    }
    const updated: MobileProject = {
      ...existing,
      ...patch,
      name: patch.name !== undefined ? patch.name.trim() || existing.name : existing.name,
      updatedAt: new Date().toISOString(),
    };
    if (!this.useIndexedDb) {
      this.memoryProjects.set(projectId, cloneValue(updated));
    } else {
      await this.runTx([STORE_PROJECTS], "readwrite", async (tx) => {
        await this.idbReq(tx.objectStore(STORE_PROJECTS).put(updated));
      });
    }
    return updated;
  }

  public async deleteProject(projectId: string): Promise<void> {
    if (!this.useIndexedDb) {
      this.memoryProjects.delete(projectId);
      for (const [photoId, rec] of this.memoryPhotos.entries()) {
        if (rec.projectId === projectId) {
          this.memoryPhotos.delete(photoId);
        }
      }
      for (const [blobId, rec] of this.memoryBlobs.entries()) {
        if (rec.projectId === projectId) {
          this.memoryBlobs.delete(blobId);
        }
      }
      return;
    }

    await this.runTx([STORE_PROJECTS, STORE_PHOTOS, STORE_PHOTO_BLOBS], "readwrite", async (tx) => {
      await this.idbReq(tx.objectStore(STORE_PROJECTS).delete(projectId));
      const photoStore = tx.objectStore(STORE_PHOTOS);
      const index = photoStore.index("by_project");
      const records = (await this.idbReq(index.getAll(projectId))) as MobileProjectPhotoRecord[];
      for (const rec of records) {
        await this.idbReq(photoStore.delete(rec.id));
      }
      const blobStore = tx.objectStore(STORE_PHOTO_BLOBS);
      const blobIndex = blobStore.index("by_project");
      const blobs = (await this.idbReq(blobIndex.getAll(projectId))) as PersistedPhotoBlobRecord[];
      for (const blobRec of blobs) {
        await this.idbReq(blobStore.delete(blobRec.id));
      }
    });
  }

  public async savePhotoOriginalBlob(
    photoId: string,
    projectId: string,
    file: Blob,
    filename: string,
  ): Promise<void> {
    const entry: PersistedPhotoBlobRecord = {
      id: photoId,
      projectId,
      name: filename,
      mimeType: file.type || "application/octet-stream",
      blob: file,
      savedAt: new Date().toISOString(),
    };
    if (!this.useIndexedDb) {
      this.memoryBlobs.set(photoId, entry);
      return;
    }
    await this.runTx([STORE_PHOTO_BLOBS], "readwrite", async (tx) => {
      await this.idbReq(tx.objectStore(STORE_PHOTO_BLOBS).put(entry));
    });
  }

  public async loadPhotoOriginalFile(photoId: string): Promise<File | null> {
    let entry: PersistedPhotoBlobRecord | undefined;
    if (!this.useIndexedDb) {
      entry = this.memoryBlobs.get(photoId);
    } else {
      entry = await this.runTx([STORE_PHOTO_BLOBS], "readonly", async (tx) => {
        const res = await this.idbReq(tx.objectStore(STORE_PHOTO_BLOBS).get(photoId));
        return res as PersistedPhotoBlobRecord | undefined;
      });
    }
    if (!entry?.blob) return null;
    if (typeof File !== "undefined") {
      return new File([entry.blob], entry.name, {
        type: entry.mimeType || entry.blob.type || "application/octet-stream",
      });
    }
    return entry.blob as File;
  }

  public async hasPhotoOriginalBlob(photoId: string): Promise<boolean> {
    if (!this.useIndexedDb) {
      return this.memoryBlobs.has(photoId);
    }
    const found = await this.runTx([STORE_PHOTO_BLOBS], "readonly", async (tx) => {
      const key = await this.idbReq(tx.objectStore(STORE_PHOTO_BLOBS).getKey(photoId));
      return key !== undefined;
    });
    return Boolean(found);
  }

  public async loadProjectPhotos(projectId: string): Promise<MobileProjectPhotoRecord[]> {
    let records: MobileProjectPhotoRecord[];
    if (!this.useIndexedDb) {
      records = Array.from(this.memoryPhotos.values())
        .filter((item) => item.projectId === projectId)
        .map((item) => cloneValue(item));
    } else {
      records = await this.runTx([STORE_PHOTOS], "readonly", async (tx) => {
        const index = tx.objectStore(STORE_PHOTOS).index("by_project");
        const res = await this.idbReq(index.getAll(projectId));
        return (res as MobileProjectPhotoRecord[]) ?? [];
      });
    }
    return records.sort((a, b) => a.addedAt.localeCompare(b.addedAt));
  }

  public async upsertProjectPhoto(record: MobileProjectPhotoRecord): Promise<void> {
    const clean = cloneValue(record);
    if (!this.useIndexedDb) {
      this.memoryPhotos.set(clean.id, clean);
    } else {
      await this.runTx([STORE_PHOTOS], "readwrite", async (tx) => {
        await this.idbReq(tx.objectStore(STORE_PHOTOS).put(clean));
      });
    }
    const list = await this.loadProjectPhotos(clean.projectId);
    const cover =
      clean.persistedPreviewDataUrl ||
      list.find((item) => Boolean(item.persistedPreviewDataUrl))?.persistedPreviewDataUrl ||
      null;
    await this.updateProjectMeta(clean.projectId, {
      photoCount: list.length,
      coverThumbUrl: cover,
    });
  }

  public savePhotoEdits(
    projectId: string, photoId: string, edits: PhotoEdits, editedAt = new Date().toISOString(),
  ): Promise<MobileProject | null> {
    return this.patchPhoto(projectId, photoId, { ...edits, editedAt });
  }

  // A slow upload must not overwrite a newer grade or move a photo to the end of the filmstrip.
  public savePhotoUpload(projectId: string, photoId: string, upload: PhotoUpload): Promise<MobileProject | null> {
    const { remotePath, remoteSha256, uploadedFullRaw } = upload;
    return this.patchPhoto(projectId, photoId, { remotePath, remoteSha256, uploadedFullRaw });
  }

  private async patchPhoto(
    projectId: string, photoId: string, edits: (PhotoEdits & { editedAt: string }) | PhotoUpload,
  ): Promise<MobileProject | null> {
    const updatedAt = new Date().toISOString();
    if (!this.useIndexedDb) {
      const photo = this.memoryPhotos.get(photoId);
      const project = this.memoryProjects.get(projectId);
      if (!project || photo?.projectId !== projectId) return null;
      const updatedProject = { ...project, updatedAt };
      this.memoryPhotos.set(photoId, cloneValue({ ...photo, ...edits }));
      this.memoryProjects.set(projectId, updatedProject);
      return cloneValue(updatedProject);
    }

    return this.runTx([STORE_PHOTOS, STORE_PROJECTS], "readwrite", async (tx) => {
      const photos = tx.objectStore(STORE_PHOTOS);
      const projects = tx.objectStore(STORE_PROJECTS);
      const photo = (await this.idbReq(photos.get(photoId))) as MobileProjectPhotoRecord | undefined;
      const project = (await this.idbReq(projects.get(projectId))) as MobileProject | undefined;
      if (!project || photo?.projectId !== projectId) return null;
      const updatedProject = { ...project, updatedAt };
      await this.idbReq(photos.put({ ...photo, ...edits }));
      await this.idbReq(projects.put(updatedProject));
      return updatedProject;
    });
  }

  /** Apply one grading recipe, preset & AI settings across every photo inside the active project. */
  public async syncRecipeToAllProjectPhotos(
    projectId: string,
    recipe: MobileColorRecipe,
    strengths: MobilePortraitStrengths,
    presetId: string | null,
    backendPreset: string,
    extras?: {
      reshape?: MobileReshapeStrengths;
      sceneAi?: MobileSceneAiSettings;
      editedAt?: string;
    },
  ): Promise<MobileProjectPhotoRecord[]> {
    const existing = await this.loadProjectPhotos(projectId);
    const editedAt = extras?.editedAt ?? new Date().toISOString();
    const updatedList = existing.map((rec) => ({
      ...rec,
      editedAt,
      recipe: cloneValue(recipe),
      strengths: cloneValue(strengths),
      ...(extras?.reshape ? { reshape: cloneValue(extras.reshape) } : {}),
      ...(extras?.sceneAi
        ? {
            sceneAi: cloneValue({
              ...extras.sceneAi,
              repairs: rec.sceneAi?.repairs ?? [],
            }),
          }
        : {}),
      presetId,
      backendPreset,
    }));
    if (!this.useIndexedDb) {
      for (const rec of updatedList) {
        this.memoryPhotos.set(rec.id, cloneValue(rec));
      }
    } else {
      await this.runTx([STORE_PHOTOS], "readwrite", async (tx) => {
        const store = tx.objectStore(STORE_PHOTOS);
        for (const rec of updatedList) {
          await this.idbReq(store.put(rec));
        }
      });
    }
    await this.updateProjectMeta(projectId, {});
    return updatedList;
  }

  public async setProjectDesktopId(
    projectId: string,
    desktopProjectId: string | null,
  ): Promise<MobileProject | null> {
    try {
      return await this.updateProjectMeta(projectId, { desktopProjectId });
    } catch {
      return null;
    }
  }
}

export const mobileProjectStore = new MobileProjectStore();

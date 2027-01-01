import { LanguageSelect } from "./LanguageSelect";
import { t, useLocale } from "../i18n";
import React, { useEffect, useMemo, useState } from "react";
import {
  Camera,
  ChevronRight,
  FolderOpen,
  Home,
  Plus,
  Server,
  Trash2,
  X,
} from "lucide-react";
import { formatDateProjectName } from "../services/mobileProjectStore";
import type { MobileUpdateCheckResult } from "../services/mobileUpdater";
import { buildPresetPreviewFilter } from "../services/xmpMobile";
import type { MobilePreset, MobileProject } from "../types/mobile";

const SAMPLE_PORTRAIT_URL = "/assets/sample-portrait.jpg";

interface MobileProjectsHomeProps {
  projects: MobileProject[];
  presets: readonly MobilePreset[];
  homeRigConnected: boolean;
  onOpenHomeRigSheet: () => void;
  onCreateProject: (
    name: string,
    autoPresetId: string | null,
    initialTab?: "tether" | "presets",
  ) => Promise<void>;
  onSelectProject: (
    projectId: string,
    initialTab?: "tether" | "presets",
  ) => Promise<void>;
  onDeleteProject: (projectId: string) => Promise<void>;
  appVersion: string;
  updateResult: MobileUpdateCheckResult | null;
  checkingUpdate: boolean;
  onCheckUpdateNow: () => void;
  onOpenUpdateModal: () => void;
}

export const MobileProjectsHome: React.FC<MobileProjectsHomeProps> = ({
  projects,
  presets,
  homeRigConnected,
  onOpenHomeRigSheet,
  onCreateProject,
  onSelectProject,
  onDeleteProject,
  appVersion,
  updateResult,
  checkingUpdate,
  onCheckUpdateNow,
  onOpenUpdateModal,
}) => {
  useLocale();
  const existingNames = useMemo(() => projects.map((p) => p.name), [projects]);
  const defaultDateName = useMemo(
    () => formatDateProjectName(new Date(), existingNames),
    [existingNames],
  );

  const [homeTab, setHomeTab] = useState<"home" | "projects">("home");
  const [createSheetOpen, setCreateSheetOpen] = useState(false);
  const [targetInitialTab, setTargetInitialTab] = useState<"tether" | "presets">("tether");
  const [nameInput, setNameInput] = useState<string>(defaultDateName);
  const [selectedPresetId, setSelectedPresetId] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    if (createSheetOpen) {
      setNameInput(defaultDateName);
    }
  }, [createSheetOpen, defaultDateName]);

  const openCreateSheet = (
    presetId: string | null = null,
    initialTab: "tether" | "presets" = "tether",
  ) => {
    setSelectedPresetId(presetId);
    setTargetInitialTab(initialTab);
    setNameInput(defaultDateName);
    setCreateSheetOpen(true);
  };

  const handleQuickTether = () => {
    if (projects.length > 0) {
      void onSelectProject(projects[0].id, "tether");
      return;
    }
    openCreateSheet(null, "tether");
  };

  const handleCreateSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (busy) return;
    setBusy(true);
    try {
      const finalName = nameInput.trim() || defaultDateName;
      await onCreateProject(finalName, selectedPresetId, targetInitialTab);
      setCreateSheetOpen(false);
    } finally {
      setBusy(false);
    }
  };

  const hasUpdate = Boolean(updateResult?.updateAvailable && updateResult.latestVersion);

  return (
    <div className="pc-home-shell">
      {/* Clean Minimal Brand Header (Zero Ads) */}
      <header className="pc-home-header">
        <div className="pc-home-brand">
          <img
            src="/assets/logo-mark.svg"
            alt=""
            width={24}
            height={24}
            className="pc-home-logo"
          />
          <span>{homeTab === "home" ? "Portrait Craft" : t("home.all")}</span>
        </div>

        <div className="pc-home-header-actions">
          <LanguageSelect />
          <button
            type="button"
            className={`pc-circle-btn ${homeRigConnected ? "is-online" : ""}`}
            onClick={onOpenHomeRigSheet}
            aria-label={t("rig.connect")}
            title={t("rig.connect")}
          >
            <Server size={15} />
            {homeRigConnected && <span className="pc-mini-dot" />}
          </button>
          <button
            type="button"
            className={`pc-ver-pill ${hasUpdate ? "is-update" : ""}`}
            disabled={checkingUpdate}
            onClick={hasUpdate ? onOpenUpdateModal : onCheckUpdateNow}
          >
            {hasUpdate && updateResult?.latestVersion
              ? `v${updateResult.latestVersion}`
              : `v${appVersion}`}
          </button>
        </div>
      </header>

      <div className="pc-home-scroll">
        {homeTab === "home" ? (
          <>
            {/* High-Contrast Dual Hero Cards (Reference Image 2: White Primary + Dark Spotlight Secondary) */}
            <section className="pc-hero-duo" aria-label={t("home.actions")}>
              <button
                type="button"
                className="pc-hero-white-card"
                onClick={() => openCreateSheet(null, "tether")}
              >
                <span className="pc-hero-plus-circle" aria-hidden="true">
                  <Plus size={18} strokeWidth={2.6} />
                </span>
                <strong>{t("home.create")}</strong>
              </button>

              <button
                type="button"
                className="pc-hero-dark-card"
                onClick={handleQuickTether}
              >
                <span className="pc-hero-cam-icon" aria-hidden="true">
                  <Camera size={22} />
                </span>
                <strong>{t("home.tether")}</strong>
              </button>
            </section>

            {/* Recent Projects Strip (Reference Image 2: "最近项目 >" horizontal square strip) */}
            <section className="pc-home-section">
              <div className="pc-section-head">
                <h2>{t("home.recent")}</h2>
                <button
                  type="button"
                  className="pc-section-more"
                  onClick={() => setHomeTab("projects")}
                  aria-label={t("home.showAll")}
                >
                  <ChevronRight size={18} />
                </button>
              </div>

              <div className="pc-recent-strip">
                {projects.length === 0 ? (
                  <button
                    type="button"
                    className="pc-recent-empty-tile"
                    onClick={() => openCreateSheet(null, "tether")}
                  >
                    <Plus size={18} />
                    <span>{defaultDateName}</span>
                  </button>
                ) : (
                  projects.slice(0, 10).map((proj) => (
                    <button
                      key={proj.id}
                      type="button"
                      className="pc-recent-tile"
                      onClick={() => void onSelectProject(proj.id, "tether")}
                      title={proj.name}
                    >
                      {proj.coverThumbUrl ? (
                        <img src={proj.coverThumbUrl} alt={proj.name} loading="lazy" />
                      ) : (
                        <span className="pc-recent-tile-placeholder">
                          <Camera size={16} />
                        </span>
                      )}
                      <span className="pc-recent-tile-label">{proj.name}</span>
                    </button>
                  ))
                )}
              </div>
            </section>

            {/* Recommended Preset Cards (Reference Image 2: 2-Column Vertical Portrait Cards) */}
            <section className="pc-home-section">
              <div className="pc-section-head">
                <h2>{t("home.styles")}</h2>
              </div>

              <div className="pc-preset-masonry">
                {presets.map((preset) => (
                  <button
                    key={preset.id}
                    type="button"
                    className="pc-showcase-card"
                    onClick={() => openCreateSheet(preset.id, "presets")}
                  >
                    <img
                      src={SAMPLE_PORTRAIT_URL}
                      alt={preset.name}
                      loading="lazy"
                      className="pc-showcase-after"
                      style={{ filter: buildPresetPreviewFilter(preset.color) }}
                    />
                    <img
                      src={SAMPLE_PORTRAIT_URL}
                      alt=""
                      aria-hidden="true"
                      loading="lazy"
                      className="pc-showcase-before"
                    />
                    <span className="pc-showcase-split-line" aria-hidden="true" />
                    <span className="pc-showcase-label">{preset.name}</span>
                  </button>
                ))}
              </div>
            </section>
          </>
        ) : (
          /* Full Projects Grid View */
          <section className="pc-home-section">
            {projects.length === 0 ? (
              <div className="pc-projects-empty-state">
                <button
                  type="button"
                  className="pc-btn pc-btn-yellow"
                  onClick={() => openCreateSheet(null, "tether")}
                >
                  <Plus size={16} />
                  <span>{t("home.today", { date: defaultDateName })}</span>
                </button>
              </div>
            ) : (
              <div className="pc-album-grid" aria-label={t("home.all")}>
                {projects.map((proj) => (
                  <article key={proj.id} className="pc-album-card">
                    <button
                      type="button"
                      className="pc-album-hit"
                      onClick={() => void onSelectProject(proj.id, "tether")}
                    >
                      <div className="pc-album-cover">
                        {proj.coverThumbUrl ? (
                          <img src={proj.coverThumbUrl} alt={proj.name} loading="lazy" />
                        ) : (
                          <span className="pc-album-empty-icon" aria-hidden="true">
                            <Camera size={22} />
                          </span>
                        )}
                      </div>
                      <div className="pc-album-meta">
                        <strong>{proj.name}</strong>
                        <span>{proj.photoCount === 1 ? t("home.single") : t("home.count", { count: proj.photoCount })}</span>
                      </div>
                    </button>

                    <button
                      type="button"
                      className="pc-album-del"
                      aria-label={t("project.deleteNamed", { name: proj.name })}
                      title={t("project.delete")}
                      onClick={(e) => {
                        e.stopPropagation();
                        void onDeleteProject(proj.id);
                      }}
                    >
                      <Trash2 size={13} />
                    </button>
                  </article>
                ))}
              </div>
            )}
          </section>
        )}
      </div>

      {/* Reference Image 2 Bottom Floating Capsule Nav + Detached Yellow "+" FAB */}
      <div className="pc-home-dock-wrap">
        <nav className="pc-home-pill-dock" aria-label={t("home.nav")}>
          <button
            type="button"
            className={`pc-dock-item ${homeTab === "home" ? "is-active" : ""}`}
            onClick={() => setHomeTab("home")}
          >
            <Home size={19} />
            <span>{t("home.home")}</span>
          </button>

          <button
            type="button"
            className={`pc-dock-item ${homeTab === "projects" ? "is-active" : ""}`}
            onClick={() => setHomeTab("projects")}
          >
            <FolderOpen size={19} />
            <span>{t("home.projects")}</span>
          </button>

          <button
            type="button"
            className="pc-dock-item"
            onClick={handleQuickTether}
          >
            <Camera size={19} />
            <span>{t("workspace.tether")}</span>
          </button>
        </nav>

        <button
          type="button"
          className="pc-home-fab"
          onClick={() => openCreateSheet(null, "tether")}
          aria-label={t("home.create")}
          title={t("home.create")}
        >
          <Plus size={25} strokeWidth={2.2} />
        </button>
      </div>

      {/* Create Project Modal (Centered, Default Name = Creation Date YYYY-MM-DD) */}
      {createSheetOpen && (
        <div
          className="pc-sheet-backdrop pc-modal-center"
          role="dialog"
          aria-modal="true"
          aria-label={t("home.create")}
          onClick={() => setCreateSheetOpen(false)}
        >
          <div className="pc-sheet pc-modal-card" onClick={(e) => e.stopPropagation()}>
            <header className="pc-sheet-header">
              <div className="pc-sheet-title">
                <h2>{t("home.create")}</h2>
              </div>
              <button
                type="button"
                className="pc-icon-btn"
                onClick={() => setCreateSheetOpen(false)}
                aria-label={t("common.close")}
              >
                <X size={17} />
              </button>
            </header>

            <form className="pc-sheet-body" onSubmit={handleCreateSubmit}>
              <label className="pc-field">
                <span>{t("home.name")}</span>
                <input
                  type="text"
                  value={nameInput}
                  onChange={(e) => setNameInput(e.target.value)}
                  placeholder={defaultDateName}
                  maxLength={40}
                />
              </label>

              <div className="pc-create-preset-block">
                <span className="pc-field-label">{t("home.default")}</span>
                <div className="pc-pill-scroller" role="radiogroup" aria-label={t("home.default")}>
                  <button
                    type="button"
                    role="radio"
                    aria-checked={selectedPresetId === null}
                    className={`pc-choice-pill ${selectedPresetId === null ? "is-active" : ""}`}
                    onClick={() => setSelectedPresetId(null)}
                  >
                    {t("photo.original")}</button>
                  {presets.map((preset) => (
                    <button
                      key={preset.id}
                      type="button"
                      role="radio"
                      aria-checked={selectedPresetId === preset.id}
                      className={`pc-choice-pill ${selectedPresetId === preset.id ? "is-active" : ""}`}
                      onClick={() => setSelectedPresetId(preset.id)}
                    >
                      {preset.name}
                    </button>
                  ))}
                </div>
              </div>

              <button
                type="submit"
                className="pc-btn pc-btn-yellow"
                disabled={busy}
              >
                <span>{t("home.enter")}</span>
              </button>
            </form>
          </div>
        </div>
      )}
    </div>
  );
};

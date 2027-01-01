import { tr } from "./i18n";
import { finishLanguageMigration, initializeLanguage, refreshSystemLanguage, useLanguage } from "./i18n";
import { lazy, StrictMode, Suspense } from "react";
import { createRoot } from "react-dom/client";
import { EngineStartupSplash } from "./components/EngineStartupSplash";
import { ErrorBoundary } from "./components/ErrorBoundary";
import { PublicReviewApp } from "./PublicReviewApp";
import { initializeNativeBackend } from "./services/client";
import {
  applyGlassMaterialToDocument,
  loadGlassMaterial,
  prefersReducedTransparency,
  resolveEffectiveGlassMaterial,
} from "./services/glassMaterial";
import "./styles/liquid-glass.css";
import "./styles/studio.css";
import "./styles/workbench.css";
import "./styles/culling.css";
import "./styles/projectHub.css";
import "./styles/startupSplash.css";
import "./styles/i18n.css";

const initialReducedTransparency = prefersReducedTransparency();
applyGlassMaterialToDocument(
  resolveEffectiveGlassMaterial(loadGlassMaterial(), initialReducedTransparency),
  initialReducedTransparency,
);

const shareToken = window.location.pathname.startsWith("/share/")
  ? window.location.pathname.slice("/share/".length).replace(/\/$/, "")
  : null;

initializeLanguage(!!shareToken);
window.addEventListener("languagechange", refreshSystemLanguage);

const Workbench = lazy(async () => {
  const [{ DesktopProjectShell }, { workspace, error }] = await Promise.all([
    import("./components/DesktopProjectShell"),
    import("./services/desktopWorkspace").then(({ openWorkbench }) => openWorkbench()),
    initializeNativeBackend(),
  ]);
  if (workspace) finishLanguageMigration(true);
  return {
    default: () => (
      <DesktopProjectShell legacyWorkspace={workspace} legacyWorkspaceError={error} />
    ),
  };
});

// Keep both component identities stable. A language change only rerenders the existing tree.
function Root() {
  useLanguage();
  if (shareToken) {
    return (
      <ErrorBoundary title={tr("main.unexpectedReviewError")}>
        <PublicReviewApp token={shareToken} />
      </ErrorBoundary>
    );
  }
  return (
    <ErrorBoundary title={tr("main.unexpectedPortraitCraftWorkspaceError")}>
      <Suspense fallback={<EngineStartupSplash stage="loading_ui" />}>
        <Workbench />
      </Suspense>
    </ErrorBoundary>
  );
}

createRoot(document.getElementById("root")!).render(<StrictMode><Root /></StrictMode>);

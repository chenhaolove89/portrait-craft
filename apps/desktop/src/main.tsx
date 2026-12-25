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

const initialReducedTransparency = prefersReducedTransparency();
applyGlassMaterialToDocument(
  resolveEffectiveGlassMaterial(loadGlassMaterial(), initialReducedTransparency),
  initialReducedTransparency,
);

const shareToken = window.location.pathname.startsWith("/share/")
  ? window.location.pathname.slice("/share/".length).replace(/\/$/, "")
  : null;

const root = createRoot(document.getElementById("root")!);
if (shareToken) {
  root.render(
    <StrictMode>
      <ErrorBoundary title="选片页面遇到意外异常">
        <PublicReviewApp token={shareToken} />
      </ErrorBoundary>
    </StrictMode>,
  );
} else {
  const Workbench = lazy(async () => {
    const [{ DesktopProjectShell }, { workspace, error }] = await Promise.all([
      import("./components/DesktopProjectShell"),
      import("./services/desktopWorkspace").then(({ openWorkbench }) => openWorkbench()),
      initializeNativeBackend(),
    ]);
    return {
      default: () => (
        <DesktopProjectShell legacyWorkspace={workspace} legacyWorkspaceError={error} />
      ),
    };
  });
  root.render(
    <StrictMode>
      <ErrorBoundary title="PortraitCraft 工作台遇到意外异常">
        <Suspense fallback={<EngineStartupSplash stage="loading_ui" />}>
          <Workbench />
        </Suspense>
      </ErrorBoundary>
    </StrictMode>,
  );
}

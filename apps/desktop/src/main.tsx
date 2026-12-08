import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import App from "./App";
import { PublicReviewApp } from "./PublicReviewApp";
import { openWorkbench } from "./services/desktopWorkspace";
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
  root.render(<StrictMode><PublicReviewApp token={shareToken} /></StrictMode>);
} else {
  void Promise.all([openWorkbench(), initializeNativeBackend()]).then(([{ workspace, error }]) => {
    root.render(<StrictMode><App initialWorkspace={workspace} workspaceError={error} /></StrictMode>);
  });
}

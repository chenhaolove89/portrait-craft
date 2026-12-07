import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import App from "./App";
import { PublicReviewApp } from "./PublicReviewApp";
import "./styles/studio.css";

const shareToken = window.location.pathname.startsWith("/share/")
  ? window.location.pathname.slice("/share/".length).replace(/\/$/, "")
  : null;

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    {shareToken ? <PublicReviewApp token={shareToken} /> : <App />}
  </StrictMode>
);

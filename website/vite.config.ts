import { readFileSync } from "node:fs";
import { fileURLToPath, URL } from "node:url";
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import { LANGUAGES, LOCALES, SITE_BASE } from "./src/i18n";
import { renderPage } from "./scripts/static-pages";

const entry = (path: string) => fileURLToPath(new URL(path, import.meta.url));

export default defineConfig({
  base: SITE_BASE,
  plugins: [
    react(),
    {
      name: "localized-html",
      transformIndexHtml: {
        order: "pre",
        handler(html) {
          const lang = LANGUAGES.find((code) => html.includes(`<html lang="${code}">`));
          if (!lang) throw new Error("Missing or unsupported page language");
          return renderPage(readFileSync(entry("./index.html"), "utf8"), lang);
        },
      },
    },
  ],
  resolve: {
    alias: { "@": entry("./src") },
  },
  build: {
    outDir: "dist",
    assetsDir: "chunks",
    sourcemap: false,
    rollupOptions: {
      input: LANGUAGES.map((lang) => entry("./" + LOCALES[lang].path.slice(SITE_BASE.length) + "index.html")),
    },
  },
});

import { useState } from "react";
import { Check, ChevronDown, Copy } from "lucide-react";
import { COPY, type Lang } from "../data/i18n";
import { SHORTCUTS } from "../data/showcase";
import { REPO_URL } from "../hooks/useGitHubSync";

interface EcosystemSectionProps {
  lang: Lang;
  onCopy: (text: string, msg?: string) => void;
}

const CLI_SNIPPET = `# 环境体检 / AI 选片 / 批量商业精修 + AI 追色
uv run portrait-craft doctor
uv run portrait-craft cull D:/Photos/Shoot --apply --strategy best_per_burst
uv run portrait-craft batch D:/Photos/Shoot D:/Exports/Final --preset commercial_portrait --reference D:/Ref/tone.jpg --protect-skin`;

const MCP_SNIPPET = `{
  "mcpServers": {
    "portrait-craft": {
      "command": "uv",
      "args": [
        "--directory", "D:/portrait-craft/backend",
        "run", "portrait-craft", "mcp",
        "--read-root", "D:/Photos",
        "--write-root", "D:/Exports"
      ]
    }
  }
}`;

export function EcosystemSection({ lang, onCopy }: EcosystemSectionProps) {
  const t = COPY[lang];
  const [tab, setTab] = useState<"shortcuts" | "cli" | "mcp">("shortcuts");
  const [copied, setCopied] = useState(false);

  const handleCopy = () => {
    const text = tab === "cli" ? CLI_SNIPPET : MCP_SNIPPET;
    onCopy(text);
    setCopied(true);
    window.setTimeout(() => setCopied(false), 1800);
  };

  return (
    <section className="section section--tinted" id="workflow">
      <div className="container">
        <div className="section-header-inline">
          <h2 className="section-title">{t.wfTitle}</h2>
          <p className="section-desc">{t.wfDesc}</p>
        </div>

        <div className="ecosystem-grid">
          <article className="eco-card">
            <div className="eco-visual">
              <img
                src="./assets/optics-darkroom.jpg"
                alt={lang === "en" ? "Optical cinema lens aperture darkroom" : "暗房光学镜片与精密机械光圈特写"}
                width={1152}
                height={864}
                loading="lazy"
              />
              <div className="eco-visual-overlay" />
              <span className="eco-platform-tag" translate="no">
                Windows · Tauri 2 + WebGL2
              </span>
            </div>
            <div className="eco-body">
              <h3>{t.ecoWinTitle}</h3>
              <p>{t.ecoWinDesc}</p>
              <div className="eco-chip-row">
                {t.ecoWinChips.map((chip) => (
                  <span key={chip}>{chip}</span>
                ))}
              </div>
            </div>
          </article>

          <article className="eco-card">
            <div className="eco-visual eco-visual--tether">
              <img
                src="./assets/portrait-backlit.jpg"
                alt={lang === "en" ? "Android camera USB PTP tethered live view" : "Android 外拍实时取景与相机联机监看画面"}
                width={1152}
                height={864}
                loading="lazy"
              />
              <div className="eco-visual-overlay" />
              <div className="tether-hud" aria-hidden="true">
                <span className="eco-platform-tag eco-platform-tag--gold" translate="no">
                  Android · USB PTP + QUIC P2P
                </span>
                <span className="tether-hud-badge" translate="no">
                  LIVE · 30fps
                </span>
                <div className="tether-af-box" />
                <div className="tether-hud-telemetry" translate="no">
                  <span>AF-C EYE</span>
                  <span>1/500s</span>
                  <span>F1.4</span>
                  <span>ISO 100</span>
                  <span>RAW+JPG</span>
                </div>
              </div>
            </div>
            <div className="eco-body">
              <h3>{t.ecoMobTitle}</h3>
              <p>{t.ecoMobDesc}</p>
              <div className="eco-chip-row">
                {t.ecoMobChips.map((chip) => (
                  <span key={chip}>{chip}</span>
                ))}
                <a
                  href={`${REPO_URL}/blob/main/apps/mobile/README.md`}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="eco-chip-link"
                >
                  {t.ecoMobDoc}
                </a>
              </div>
            </div>
          </article>
        </div>

        <details className="compact-drawer">
          <summary>
            <span>{t.powerDrawer}</span>
            <ChevronDown size={17} className="faq-chevron" aria-hidden="true" />
          </summary>
          <div className="compact-drawer-body compact-drawer-body--flush">
            <div className="console-header">
              <div className="console-tabs" role="tablist" aria-label={t.powerDrawer}>
                <button
                  type="button"
                  role="tab"
                  aria-selected={tab === "shortcuts"}
                  className={`console-tab${tab === "shortcuts" ? " is-active" : ""}`}
                  onClick={() => setTab("shortcuts")}
                >
                  {t.tabShortcuts}
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={tab === "cli"}
                  className={`console-tab${tab === "cli" ? " is-active" : ""}`}
                  onClick={() => setTab("cli")}
                >
                  {t.tabCli}
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={tab === "mcp"}
                  className={`console-tab${tab === "mcp" ? " is-active" : ""}`}
                  onClick={() => setTab("mcp")}
                >
                  {t.tabMcp}
                </button>
              </div>

              {tab !== "shortcuts" && (
                <button type="button" className={`copy-btn${copied ? " is-copied" : ""}`} onClick={handleCopy}>
                  {copied ? <Check size={13} aria-hidden="true" /> : <Copy size={13} aria-hidden="true" />}
                  <span>{copied ? t.copied : tab === "mcp" ? t.copyJson : t.copyCmd}</span>
                </button>
              )}
            </div>

            <div className="console-body">
              {tab === "shortcuts" && (
                <div className="shortcut-grid">
                  {SHORTCUTS.map((s) => (
                    <div key={s.key} className="shortcut-item">
                      <span>{lang === "en" ? s.en : s.zh}</span>
                      <kbd>{s.key}</kbd>
                    </div>
                  ))}
                </div>
              )}

              {tab === "cli" && (
                <pre className="code-block" translate="no">
                  {CLI_SNIPPET}
                </pre>
              )}

              {tab === "mcp" && (
                <pre className="code-block" translate="no">
                  {MCP_SNIPPET}
                </pre>
              )}
            </div>
          </div>
        </details>
      </div>
    </section>
  );
}

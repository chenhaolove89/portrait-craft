import { useEffect, useMemo, useRef, useState } from "react";
import { ChevronDown } from "lucide-react";
import { COPY, type Lang } from "../data/i18n";
import {
  buildShareUrl,
  CATEGORY_COVER_MAP,
  downloadPresetJsonFile,
  encodeShareCode,
  getTopStrengthEntries,
  OFFICIAL_PRESETS,
  PARAM_LABELS,
  parsePresetInput,
  type PresetItem,
} from "../data/presets";
import { NEW_PRESET_ISSUE_URL, REPO_URL } from "../hooks/useGitHubSync";

interface PresetGalleryProps {
  lang: Lang;
  presets: PresetItem[];
  communityCount: number;
  onCopy: (text: string, msg?: string) => void;
  onToast: (msg: string) => void;
}

export function PresetGallery({ lang, presets, communityCount, onCopy, onToast }: PresetGalleryProps) {
  const t = COPY[lang];
  const drawerRef = useRef<HTMLDetailsElement>(null);

  const [filter, setFilter] = useState("all");
  const [wbTab, setWbTab] = useState<"decode" | "encode">("decode");
  const [decodeInput, setDecodeInput] = useState("");
  const [decodeError, setDecodeError] = useState("");
  const [decoded, setDecoded] = useState<PresetItem>(OFFICIAL_PRESETS[0]);
  const [highlighted, setHighlighted] = useState(false);

  const [encodeName, setEncodeName] = useState("");
  const [encodeCategory, setEncodeCategory] = useState("商业精修");
  const [encodeJson, setEncodeJson] = useState("");
  const [encodeError, setEncodeError] = useState("");
  const [encodedCode, setEncodedCode] = useState("");
  const [submitHref, setSubmitHref] = useState(NEW_PRESET_ISSUE_URL);

  useEffect(() => {
    const param = new URLSearchParams(window.location.search).get("preset");
    if (!param) return;
    setDecodeInput(param);
    try {
      const parsed = parsePresetInput(param);
      setDecoded(parsed);
      setHighlighted(true);
      if (drawerRef.current) drawerRef.current.open = true;
      window.setTimeout(() => {
        drawerRef.current?.scrollIntoView({ behavior: "smooth", block: "center" });
      }, 300);
    } catch {
      setDecodeError("链接中的预设分享码无效。");
    }
  }, []);

  const filtered = useMemo(
    () =>
      presets.filter((item) => {
        if (filter === "all") return true;
        if (filter === "community") return item.source === "community";
        return item.category === filter;
      }),
    [presets, filter]
  );

  const filterButtons = [
    { key: "all", label: t.pfAll },
    { key: "商业精修", label: t.pfCom },
    { key: "影棚氛围", label: t.pfStu },
    { key: "原生自然", label: t.pfNat },
    { key: "儿童安全", label: t.pfChi },
    { key: "community", label: t.pfComm },
  ];

  const runDecode = (raw: string) => {
    setDecodeError("");
    try {
      const item = parsePresetInput(raw);
      setDecoded(item);
      setHighlighted(true);
      if (drawerRef.current) drawerRef.current.open = true;
      onToast(`已解析「${item.name}」`);
    } catch (err) {
      setDecodeError(err instanceof Error ? err.message : "解析失败");
    }
  };

  const runEncode = () => {
    setEncodeError("");
    try {
      const parsed = parsePresetInput(encodeJson);
      const finalPreset: PresetItem = {
        ...parsed,
        name: encodeName.trim() || parsed.name,
        category: encodeCategory || parsed.category || "商业精修",
      };
      const code = encodeShareCode(finalPreset);
      setEncodedCode(code);
      const params = new URLSearchParams({
        template: "preset-share.yml",
        labels: "preset-share",
        title: `[预设] ${finalPreset.name}`,
        preset_name: finalPreset.name,
        category: finalPreset.category,
        payload: code,
      });
      setSubmitHref(`${REPO_URL}/issues/new?${params.toString()}`);
      onToast("分享码已生成");
    } catch (err) {
      setEncodeError(err instanceof Error ? err.message : "生成失败");
    }
  };

  return (
    <section className="section section--tinted" id="presets">
      <div className="container">
        <div className="section-header-inline">
          <h2 className="section-title">{t.plazaTitle}</h2>
          <div className="plaza-toolbar-inline">
            <div className="filter-group" role="group" aria-label={t.plazaTitle}>
              {filterButtons.map((btn) => (
                <button
                  key={btn.key}
                  type="button"
                  className={`filter-btn${filter === btn.key ? " is-active" : ""}`}
                  onClick={() => setFilter(btn.key)}
                >
                  {btn.label}
                </button>
              ))}
            </div>
            <a href={NEW_PRESET_ISSUE_URL} target="_blank" rel="noopener noreferrer" className="btn btn--surface btn--sm">
              {t.pfSubmit}
            </a>
          </div>
        </div>

        <div className="preset-grid" aria-live="polite">
          {filtered.length === 0 ? (
            <div className="surface-panel plaza-empty">{t.pfEmpty}</div>
          ) : (
            filtered.map((item) => {
              const isCommunity = item.source === "community";
              const coverSrc =
                item.previewImage || item.cover || CATEGORY_COVER_MAP[item.category] || "./assets/portrait-studio.jpg";
              const metaLine = item.metaTag || `基准 ${item.preset}`;

              return (
                <article key={item.id} className="preset-card">
                  <div
                    className="preset-card-media"
                    onClick={() => {
                      setDecoded(item);
                      setHighlighted(true);
                      setWbTab("decode");
                      if (drawerRef.current) drawerRef.current.open = true;
                      onToast(`已展开「${item.name}」配方参数`);
                    }}
                  >
                    <img
                      src={coverSrc}
                      alt={`${item.name} 调色预览`}
                      width={1152}
                      height={864}
                      loading="lazy"
                      style={item.coverFilter ? { filter: item.coverFilter } : undefined}
                    />
                    <div className="preset-media-top">
                      <span className={`preset-source-badge${isCommunity ? " preset-source-badge--community" : ""}`}>
                        {isCommunity ? `@${item.author}` : item.category}
                      </span>
                    </div>
                    <div className="preset-media-caption">
                      <h3>{item.name}</h3>
                      <span>{metaLine}</span>
                    </div>
                  </div>
                  <div className="preset-card-footer">
                    <button
                      type="button"
                      className="card-action-btn card-action-btn--accent"
                      onClick={() => {
                        onCopy(encodeShareCode(item), `已复制「${item.name}」分享码`);
                        setDecoded(item);
                      }}
                    >
                      {t.copyCode}
                    </button>
                    <button
                      type="button"
                      className="card-action-btn"
                      onClick={() => {
                        downloadPresetJsonFile(item);
                        onToast(`已下载「${item.name}」.json 配方`);
                      }}
                    >
                      {t.downloadJson}
                    </button>
                  </div>
                </article>
              );
            })
          )}
        </div>

        <details ref={drawerRef} className="compact-drawer">
          <summary>
            <span>{t.wbDrawer}</span>
            <ChevronDown size={17} className="faq-chevron" aria-hidden="true" />
          </summary>

          <div className="compact-drawer-body compact-drawer-body--flush">
            <div className="console-header">
              <div className="console-tabs" role="tablist" aria-label={t.wbDrawer}>
                <button
                  type="button"
                  role="tab"
                  aria-selected={wbTab === "decode"}
                  className={`console-tab${wbTab === "decode" ? " is-active" : ""}`}
                  onClick={() => setWbTab("decode")}
                >
                  {t.wbDecode}
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={wbTab === "encode"}
                  className={`console-tab${wbTab === "encode" ? " is-active" : ""}`}
                  onClick={() => setWbTab("encode")}
                >
                  {t.wbEncode}
                </button>
              </div>
              <span className="sync-status">
                {communityCount > 0 ? `已同步 ${communityCount} 套社区投稿` : "已加载官方旗舰预设"}
              </span>
            </div>

            <div className="console-body">
              {wbTab === "decode" ? (
                <div className="workbench-grid">
                  <div>
                    <div className="field-group">
                      <label className="field-label" htmlFor="decode-input">
                        {t.wbDecodeLbl}
                      </label>
                      <textarea
                        id="decode-input"
                        value={decodeInput}
                        onChange={(e) => setDecodeInput(e.target.value)}
                        autoComplete="off"
                        spellCheck={false}
                        className="dark-textarea"
                        placeholder="粘贴 PC1-… 分享码或 .json 内容…"
                      />
                    </div>
                    <div className="workbench-actions">
                      <button type="button" className="btn btn--primary btn--sm" onClick={() => runDecode(decodeInput)}>
                        {t.wbParse}
                      </button>
                      <button
                        type="button"
                        className="btn btn--surface btn--sm"
                        onClick={() => {
                          const sample = encodeShareCode(OFFICIAL_PRESETS[0]);
                          setDecodeInput(sample);
                          runDecode(sample);
                        }}
                      >
                        {t.wbSample}
                      </button>
                      {decodeError && (
                        <span className="workbench-error" role="alert">
                          {decodeError}
                        </span>
                      )}
                    </div>
                  </div>

                  <div className={`decoded-box${highlighted ? " is-highlighted" : ""}`}>
                    <div className="decoded-header">
                      <span className="decoded-title">{decoded.name}</span>
                      <span className="decoded-meta">
                        {decoded.category} · {decoded.preset}
                      </span>
                    </div>
                    <div className="param-bars">
                      {getTopStrengthEntries(decoded.strengths, 6).map(([k, val]) => {
                        const pct = Math.min(100, Math.max(4, Math.round(Math.abs(val) * 100)));
                        const formatted = k === "preserve_texture" ? `${Math.round(val * 100)}%` : val.toFixed(2);
                        return (
                          <div key={k} className="param-bar-item">
                            <div className="param-bar-top">
                              <span>{PARAM_LABELS[k] || k}</span>
                              <strong>{formatted}</strong>
                            </div>
                            <div className="param-bar-track">
                              <div className="param-bar-fill" style={{ width: `${pct}%` }} />
                            </div>
                          </div>
                        );
                      })}
                    </div>
                    <div className="workbench-actions">
                      <button
                        type="button"
                        className="btn btn--primary btn--sm"
                        onClick={() => {
                          downloadPresetJsonFile(decoded);
                          onToast(`已下载「${decoded.name}」.json 配方`);
                        }}
                      >
                        {t.downloadJson}
                      </button>
                      <button
                        type="button"
                        className="btn btn--surface btn--sm"
                        onClick={() => onCopy(encodeShareCode(decoded), "已复制分享码")}
                      >
                        {t.copyCode}
                      </button>
                      <button
                        type="button"
                        className="btn btn--surface btn--sm"
                        onClick={() => onCopy(buildShareUrl(encodeShareCode(decoded)), "已复制分享链接")}
                      >
                        {t.wbCopyLink}
                      </button>
                    </div>
                  </div>
                </div>
              ) : (
                <div className="workbench-grid">
                  <div>
                    <div className="field-row">
                      <div className="field-group">
                        <label className="field-label" htmlFor="encode-name">
                          {t.wbName}
                        </label>
                        <input
                          id="encode-name"
                          type="text"
                          value={encodeName}
                          onChange={(e) => setEncodeName(e.target.value)}
                          autoComplete="off"
                          maxLength={48}
                          className="dark-input"
                          placeholder="如：法式柔光棚拍…"
                        />
                      </div>
                      <div className="field-group">
                        <label className="field-label" htmlFor="encode-category">
                          {t.wbCat}
                        </label>
                        <select
                          id="encode-category"
                          value={encodeCategory}
                          onChange={(e) => setEncodeCategory(e.target.value)}
                          className="dark-select"
                        >
                          <option value="商业精修">商业精修</option>
                          <option value="原生自然">原生自然</option>
                          <option value="影棚氛围">影棚氛围</option>
                          <option value="儿童安全">儿童安全</option>
                        </select>
                      </div>
                    </div>

                    <div className="field-group">
                      <div className="field-label-bar">
                        <label className="field-label" htmlFor="encode-json">
                          {t.wbJson}
                        </label>
                        <label className="file-upload-label" htmlFor="encode-file">
                          <span>{t.wbPickFile}</span>
                          <input
                            id="encode-file"
                            type="file"
                            accept=".json,application/json"
                            onChange={(e) => {
                              const file = e.target.files?.[0];
                              if (!file) return;
                              const reader = new FileReader();
                              reader.onload = () => {
                                if (typeof reader.result === "string") {
                                  setEncodeJson(reader.result);
                                  if (!encodeName.trim()) {
                                    setEncodeName(file.name.replace(/\.portrait-craft\.json$|\.json$/i, ""));
                                  }
                                }
                              };
                              reader.readAsText(file);
                            }}
                          />
                        </label>
                      </div>
                      <textarea
                        id="encode-json"
                        value={encodeJson}
                        onChange={(e) => setEncodeJson(e.target.value)}
                        autoComplete="off"
                        spellCheck={false}
                        className="dark-textarea"
                        placeholder='{"version": 1, "preset": "commercial_portrait", "strengths": {"preserve_texture": 0.95}}…'
                      />
                    </div>

                    <div className="workbench-actions">
                      <button type="button" className="btn btn--primary btn--sm" onClick={runEncode}>
                        {t.wbGen}
                      </button>
                      {encodeError && (
                        <span className="workbench-error" role="alert">
                          {encodeError}
                        </span>
                      )}
                    </div>
                  </div>

                  <div className="decoded-box">
                    <div className="decoded-header">
                      <span className="decoded-title">{t.wbOutTitle}</span>
                      <span className="decoded-meta" translate="no">
                        {encodedCode ? `PC1 · ${encodedCode.length} chars` : "PC1 · Base64URL"}
                      </span>
                    </div>
                    <div className="share-code-output">{encodedCode || "填写左侧配方后点击「生成分享码」。"}</div>
                    {encodedCode && (
                      <div className="workbench-actions">
                        <button
                          type="button"
                          className="btn btn--primary btn--sm"
                          onClick={() => onCopy(encodedCode, "已复制分享码")}
                        >
                          {t.copyCode}
                        </button>
                        <button
                          type="button"
                          className="btn btn--surface btn--sm"
                          onClick={() => onCopy(buildShareUrl(encodedCode), "已复制分享链接")}
                        >
                          {t.wbCopyLink}
                        </button>
                        <a href={submitHref} target="_blank" rel="noopener noreferrer" className="btn btn--surface btn--sm">
                          {t.wbSubmit}
                        </a>
                      </div>
                    )}
                  </div>
                </div>
              )}
            </div>
          </div>
        </details>
      </div>
    </section>
  );
}

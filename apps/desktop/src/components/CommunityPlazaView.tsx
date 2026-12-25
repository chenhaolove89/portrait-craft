import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  CloudOff,
  Download,
  Eye,
  EyeOff,
  Globe,
  Plus,
  RefreshCw,
  Rss,
  ShieldCheck,
  Trash2,
} from "lucide-react";
import {
  confirmCommunityInstallV2,
  fetchCommunityCatalogV2,
  previewCommunityInstallV2,
  subscribeCommunityFeedV2,
  unsubscribeCommunityFeedV2,
} from "../services/client";
import { FALLBACK_PRESETS_V2 } from "../services/fallbackPresetsV2";
import { PRESET_SCOPE_META } from "../services/presetStack";
import type {
  CommunityCatalogResponse,
  CommunityFeedEntry,
  PresetKind,
  PresetV2,
} from "../types/api";

const SCOPE_LABELS = new Map(PRESET_SCOPE_META.map((item) => [item.scope, item.label]));

const KIND_LABELS: Record<PresetKind, string> = {
  portrait: "人物",
  scene: "场景",
  combo: "组合",
  modifier: "微调",
};

function buildOfflineCatalogFallback(): CommunityCatalogResponse {
  const picks = FALLBACK_PRESETS_V2.filter((p) =>
    [
      "builtin:portrait:bridal_radiance",
      "builtin:portrait:male_sculpt",
      "builtin:portrait:child_safe",
      "builtin:scene:fuji_classic_chrome",
      "builtin:scene:forest_wedding",
      "builtin:combo:sunset_backlit_editorial",
    ].includes(p.id),
  );
  return {
    count: picks.length,
    offline_degraded: true,
    sources: [
      {
        id: "offline-curated",
        name: "官方离线精选",
        url: "",
        official: true,
        status: "offline_fallback",
        count: picks.length,
      },
    ],
    feeds: [],
    entries: picks.map((p) => ({
      id: `offline:${p.id}`,
      name: `官方精选 · ${p.name}`,
      kind: p.kind,
      category: p.category,
      tags: [...p.tags, "离线精选"],
      description: p.description,
      author: p.author,
      scopes: [...p.scopes],
      child_safe: p.child_safe,
      swatch: p.swatch ?? null,
      has_external_lut: false,
      feed_id: "offline-curated",
      feed_name: "官方离线精选",
      preview_preset: p,
    })),
  };
}

interface CommunityPlazaViewProps {
  activeTrialId: string | null;
  onStartTrial: (entryId: string, preset: PresetV2) => void;
  onCancelTrial: () => void;
  onInstalledPreset: (preset: PresetV2) => void;
}

export function CommunityPlazaView({
  activeTrialId,
  onStartTrial,
  onCancelTrial,
  onInstalledPreset,
}: CommunityPlazaViewProps) {
  const [catalog, setCatalog] = useState<CommunityCatalogResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [kindFilter, setKindFilter] = useState<"all" | PresetKind>("all");
  const [query, setQuery] = useState("");
  const [feedUrl, setFeedUrl] = useState("");
  const [feedName, setFeedName] = useState("");
  const [subscribing, setSubscribing] = useState(false);
  const [removingFeedId, setRemovingFeedId] = useState<string | null>(null);
  const [trialBusyEntryId, setTrialBusyEntryId] = useState<string | null>(null);
  const [installingEntryId, setInstallingEntryId] = useState<string | null>(null);
  const [status, setStatus] = useState("");
  const [error, setError] = useState("");
  const mountedRef = useRef(true);
  const catalogSeqRef = useRef(0);
  const trialSeqRef = useRef(0);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      catalogSeqRef.current += 1;
      trialSeqRef.current += 1;
    };
  }, []);

  const loadCatalog = useCallback(async (refresh = false) => {
    const seq = ++catalogSeqRef.current;
    setLoading(true);
    setError("");
    try {
      const data = await fetchCommunityCatalogV2(refresh);
      if (!mountedRef.current || catalogSeqRef.current !== seq) return;
      setCatalog(data);
      if (refresh) {
        setStatus(
          data.offline_degraded
            ? `网络受限，已降级加载本地缓存与官方精选（共 ${data.count} 套）。`
            : `已刷新社区广场与订阅源（共 ${data.count} 套开放预设）。`,
        );
      }
    } catch {
      if (!mountedRef.current || catalogSeqRef.current !== seq) return;
      setCatalog(buildOfflineCatalogFallback());
      setStatus("本地引擎或网络离线，已优雅降级展示官方离线精选预设。");
    } finally {
      if (mountedRef.current && catalogSeqRef.current === seq) {
        setLoading(false);
      }
    }
  }, []);

  useEffect(() => {
    void loadCatalog(false);
  }, [loadCatalog]);

  const entries = catalog?.entries ?? [];
  const visibleEntries = useMemo(() => {
    const q = query.trim().toLocaleLowerCase();
    return entries.filter((item) => {
      if (kindFilter !== "all" && item.kind !== kindFilter) return false;
      if (!q) return true;
      const hay = `${item.name} ${item.category} ${item.author?.name || ""} ${item.description} ${item.tags.join(" ")} ${item.feed_name || ""}`.toLocaleLowerCase();
      return hay.includes(q);
    });
  }, [entries, kindFilter, query]);

  async function resolveEntryForTrial(entry: CommunityFeedEntry): Promise<PresetV2> {
    if (entry.preview_preset) return entry.preview_preset;
    const preview = await previewCommunityInstallV2({
      ...(entry.share_code ? { code: entry.share_code } : {}),
      ...(entry.preset_url ? { url: entry.preset_url } : {}),
      ...(entry.sha256 ? { expected_sha256: entry.sha256 } : {}),
    });
    const now = new Date().toISOString();
    return {
      schema: "portrait-craft.preset",
      version: 2,
      id: `trial:${entry.id}`,
      kind: preview.preset.kind,
      name: preview.preset.name,
      category: preview.preset.category || entry.category,
      tags: preview.preset.tags || entry.tags,
      description: preview.preset.description || entry.description,
      builtin: false,
      favorite: false,
      author: preview.preset.author || entry.author,
      origin: preview.preset.origin || { source: "community" },
      scopes: preview.preset.scopes,
      default_strength: preview.preset.default_strength ?? 1.0,
      child_safe: Boolean(preview.preset.child_safe),
      role_profiles: preview.preset.role_profiles ?? null,
      payload: preview.preset.payload,
      combo_refs: preview.preset.combo_refs ?? null,
      created_at: now,
      updated_at: now,
    };
  }

  async function handleToggleTrial(entry: CommunityFeedEntry) {
    if (installingEntryId !== null) return;
    setError("");
    if (activeTrialId === entry.id) {
      trialSeqRef.current += 1;
      setTrialBusyEntryId(null);
      onCancelTrial();
      setStatus("已退出试看并完整还原原照片参数。");
      return;
    }
    const seq = ++trialSeqRef.current;
    setTrialBusyEntryId(entry.id);
    try {
      const trialPreset = await resolveEntryForTrial(entry);
      if (!mountedRef.current || trialSeqRef.current !== seq) return;
      onStartTrial(entry.id, trialPreset);
      setStatus(`正在免安装实时试看「${entry.name}」（退出试看不会污染当前配方）。`);
    } catch (problem) {
      if (!mountedRef.current || trialSeqRef.current !== seq) return;
      setError(problem instanceof Error ? problem.message : "无法加载该预设进行试看。");
    } finally {
      if (mountedRef.current && trialSeqRef.current === seq) {
        setTrialBusyEntryId(null);
      }
    }
  }

  async function handleInstall(entry: CommunityFeedEntry) {
    if (installingEntryId !== null) return;
    trialSeqRef.current += 1;
    setTrialBusyEntryId(null);
    setError("");
    setInstallingEntryId(entry.id);
    try {
      let installed: PresetV2;
      if (entry.share_code || entry.preset_url) {
        const res = await confirmCommunityInstallV2({
          ...(entry.share_code ? { code: entry.share_code } : {}),
          ...(entry.preset_url ? { url: entry.preset_url } : {}),
          ...(entry.sha256 ? { expected_sha256: entry.sha256 } : {}),
        });
        installed = res.preset;
      } else if (entry.preview_preset) {
        installed = entry.preview_preset;
      } else {
        throw new Error("该条目缺少有效的安装源。");
      }
      if (!mountedRef.current) return;
      onInstalledPreset(installed);
      setStatus(`已安装开放预设「${installed.name}」并叠加到对应槽位，右侧滑块可直接微调。`);
    } catch (problem) {
      if (!mountedRef.current) return;
      setError(problem instanceof Error ? problem.message : "安装社区预设失败。");
    } finally {
      if (mountedRef.current) setInstallingEntryId(null);
    }
  }

  async function handleSubscribeFeed(event: React.FormEvent) {
    event.preventDefault();
    const url = feedUrl.trim();
    if (!url || subscribing) return;
    setSubscribing(true);
    setError("");
    setStatus("");
    try {
      const res = await subscribeCommunityFeedV2(url, feedName.trim() || undefined);
      if (!mountedRef.current) return;
      setFeedUrl("");
      setFeedName("");
      setStatus(`已订阅开放预设源「${res.feed.name}」（载入 ${res.entries_count} 套预设）。`);
      await loadCatalog(false);
    } catch (problem) {
      if (!mountedRef.current) return;
      setError(problem instanceof Error ? problem.message : "订阅第三方 feed.json 失败。");
    } finally {
      if (mountedRef.current) setSubscribing(false);
    }
  }

  async function handleRemoveFeed(feedId: string, name: string) {
    if (removingFeedId || subscribing) return;
    setRemovingFeedId(feedId);
    setError("");
    try {
      await unsubscribeCommunityFeedV2(feedId);
      if (!mountedRef.current) return;
      setStatus(`已取消订阅「${name}」。`);
      await loadCatalog(false);
    } catch (problem) {
      if (!mountedRef.current) return;
      setError(problem instanceof Error ? problem.message : "取消订阅失败。");
    } finally {
      if (mountedRef.current) setRemovingFeedId(null);
    }
  }

  return (
    <div className="community-plaza-view" aria-label="开放社区预设广场">
      <div className="community-plaza-toolbar">
        <div className="community-kind-pills" role="group" aria-label="社区预设类型筛选">
          {([
            ["all", "全部"],
            ["portrait", "人物"],
            ["scene", "场景"],
            ["combo", "组合"],
          ] as const).map(([key, label]) => (
            <button
              key={key}
              type="button"
              className={`preset-kind-pill ${kindFilter === key ? "active" : ""}`}
              aria-pressed={kindFilter === key}
              onClick={() => setKindFilter(key)}
            >
              {label}
            </button>
          ))}
        </div>
        <button
          type="button"
          className="preset-slot-icon-btn"
          title="刷新官方社区广场与第三方订阅源"
          aria-label="刷新社区广场"
          disabled={loading}
          onClick={() => void loadCatalog(true)}
        >
          <RefreshCw size={12} className={loading ? "spin" : ""} />
        </button>
      </div>

      <div className="community-search-row">
        <input
          type="search"
          aria-label="搜索社区开放预设"
          placeholder="搜索社区预设、作者或订阅频道…"
          value={query}
          onChange={(event) => setQuery(event.target.value)}
        />
        {catalog?.offline_degraded && (
          <span
            className="community-offline-badge"
            title="当前网络不可达或部分源超时，已自动使用本地缓存与官方精选，不影响编辑体验"
          >
            <CloudOff size={11} aria-hidden="true" /> 离线缓存
          </span>
        )}
      </div>

      <div className="community-card-list" role="list">
        {visibleEntries.map((entry) => {
          const isTrial = activeTrialId === entry.id;
          const isTrialLoading = trialBusyEntryId === entry.id;
          const isInstalling = installingEntryId === entry.id;
          const anyInstalling = installingEntryId !== null;
          return (
            <article
              key={`${entry.feed_id || "feed"}-${entry.id}`}
              className={`community-preset-card ${isTrial ? "is-trialing" : ""}`}
              role="listitem"
            >
              <div className="community-card-head">
                <div className="community-card-title-row">
                  <span className={`community-kind-tag is-${entry.kind}`}>
                    {KIND_LABELS[entry.kind]}
                  </span>
                  <strong className="community-card-name" title={entry.name}>
                    {entry.name}
                  </strong>
                  {entry.child_safe && (
                    <span className="preset-slot-badge is-child-safe" title="已通过护童锁安全校验">
                      <ShieldCheck size={10} aria-hidden="true" /> 护童
                    </span>
                  )}
                </div>
                <span className="community-card-meta">
                  {entry.author?.name || "Community"} · {entry.feed_name || "社区广场"}
                </span>
              </div>

              {entry.description && <p className="community-card-desc">{entry.description}</p>}

              <div className="community-card-scopes">
                {entry.scopes.slice(0, 4).map((scope) => (
                  <span key={scope} className="community-scope-chip">
                    {SCOPE_LABELS.get(scope) || scope}
                  </span>
                ))}
                {entry.has_external_lut && (
                  <span className="community-scope-chip is-lut">含 3D LUT</span>
                )}
              </div>

              <div className="community-card-actions">
                <button
                  type="button"
                  className={`btn btn-xs ${isTrial ? "btn-secondary" : "btn-glass"}`}
                  disabled={isTrialLoading || anyInstalling}
                  onClick={() => void handleToggleTrial(entry)}
                >
                  {isTrial ? <EyeOff size={11} aria-hidden="true" /> : <Eye size={11} aria-hidden="true" />}
                  {isTrial ? "退出试看" : isTrialLoading ? "加载中…" : "免安装试看"}
                </button>
                <button
                  type="button"
                  className="btn btn-primary btn-xs"
                  disabled={anyInstalling}
                  onClick={() => void handleInstall(entry)}
                >
                  <Download size={11} aria-hidden="true" /> {isInstalling ? "处理中…" : "安装"}
                </button>
              </div>
            </article>
          );
        })}

        {!loading && visibleEntries.length === 0 && (
          <div className="empty-muted preset-v2-empty">
            暂无匹配的社区预设，可尝试切换分类或在下方添加第三方 `feed.json` 订阅源。
          </div>
        )}
      </div>

      {/* 去中心化第三方开放订阅源（Open Feeds）管理 */}
      <details className="community-feeds-drawer">
        <summary>
          <Rss size={12} aria-hidden="true" />
          <span>第三方开放预设源 (feed.json) · 已订阅 {catalog?.feeds.length ?? 0} 个</span>
        </summary>
        <div className="community-feeds-body">
          <form className="community-feed-form" onSubmit={(e) => void handleSubscribeFeed(e)}>
            <input
              type="url"
              aria-label="第三方 feed.json 订阅地址"
              placeholder="https://example.com/feed.json"
              value={feedUrl}
              disabled={subscribing}
              onChange={(e) => setFeedUrl(e.target.value)}
            />
            <div className="community-feed-form-row">
              <input
                type="text"
                aria-label="订阅频道备注名（可选）"
                placeholder="频道名称（可选）"
                value={feedName}
                maxLength={60}
                disabled={subscribing}
                onChange={(e) => setFeedName(e.target.value)}
              />
              <button
                type="submit"
                className="btn btn-secondary btn-xs"
                disabled={!feedUrl.trim() || subscribing}
              >
                <Plus size={11} aria-hidden="true" /> {subscribing ? "校验中…" : "添加源"}
              </button>
            </div>
          </form>

          {catalog && catalog.feeds.length > 0 && (
            <ul className="community-feed-list">
              {catalog.feeds.map((feed) => {
                const src = catalog.sources.find((s) => s.id === feed.id);
                return (
                  <li key={feed.id}>
                    <div className="community-feed-info">
                      <Globe size={11} aria-hidden="true" />
                      <strong title={feed.url}>{feed.name}</strong>
                      <small>{src ? `${src.count} 套 · ${src.status === "cached" ? "缓存" : src.status === "live" ? "在线" : "离线"}` : ""}</small>
                    </div>
                    <button
                      type="button"
                      className="preset-v2-mini-btn"
                      title="取消订阅该源"
                      aria-label={`取消订阅 ${feed.name}`}
                      disabled={Boolean(removingFeedId) || subscribing}
                      onClick={() => void handleRemoveFeed(feed.id, feed.name)}
                    >
                      <Trash2 size={11} />
                    </button>
                  </li>
                );
              })}
            </ul>
          )}
        </div>
      </details>

      {status && <div role="status" className="preset-status">{status}</div>}
      {error && <div role="alert" className="text-warn">{error}</div>}
    </div>
  );
}

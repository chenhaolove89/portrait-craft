/* ==========================================================================
   Portrait Craft — Official Website Interactions & GitHub Release Sync
   ========================================================================== */

(() => {
  'use strict';

  const GITHUB_REPO = 'chenhaolove89/portrait-craft';
  const RELEASES_API = `https://api.github.com/repos/${GITHUB_REPO}/releases?per_page=8`;

  /* ------------------------------------------------------------------------
     1. Header Scroll State & Mobile Navigation
     ------------------------------------------------------------------------ */
  const header = document.getElementById('site-header');
  const mobileToggle = document.getElementById('nav-mobile-toggle');
  const navLinks = document.getElementById('nav-links');

  const updateHeaderScroll = () => {
    if (!header) return;
    header.classList.toggle('is-scrolled', window.scrollY > 24);
  };

  window.addEventListener('scroll', updateHeaderScroll, { passive: true });
  updateHeaderScroll();

  if (mobileToggle && navLinks) {
    mobileToggle.addEventListener('click', () => {
      const open = navLinks.classList.toggle('is-open');
      mobileToggle.setAttribute('aria-expanded', String(open));
    });

    navLinks.querySelectorAll('a').forEach((link) => {
      link.addEventListener('click', () => {
        navLinks.classList.remove('is-open');
        mobileToggle.setAttribute('aria-expanded', 'false');
      });
    });
  }

  /* ------------------------------------------------------------------------
     2. Interactive Before / After Darkroom Wipe-Split & Preset Switcher
     ------------------------------------------------------------------------ */
  const compareStage = document.getElementById('compare-stage');
  const afterLabel = document.getElementById('compare-after-label');
  const telIta = document.getElementById('tel-ita');
  const telPores = document.getElementById('tel-pores');
  const telCatchlight = document.getElementById('tel-catchlight');

  const PRESETS = {
    commercial: {
      label: '商业精修 · Commercial',
      ita: '54.2°',
      pores: '84%',
      catchlight: '光学 4 层',
    },
    natural: {
      label: '原生质感 · Natural',
      ita: '49.8°',
      pores: '92%',
      catchlight: '自然微光',
    },
    cool_glow: {
      label: '冷白通透 · Cool Glow',
      ita: '61.5°',
      pores: '81%',
      catchlight: '八角柔光',
    },
  };

  if (compareStage) {
    let splitPercent = 52;
    let isDragging = false;

    const setSplit = (pct) => {
      splitPercent = Math.min(95, Math.max(5, pct));
      compareStage.style.setProperty('--split', `${splitPercent.toFixed(1)}%`);
      compareStage.setAttribute('aria-valuenow', String(Math.round(splitPercent)));
    };

    const updateFromClientX = (clientX) => {
      const rect = compareStage.getBoundingClientRect();
      if (!rect.width) return;
      const pct = ((clientX - rect.left) / rect.width) * 100;
      setSplit(pct);
    };

    compareStage.addEventListener('pointerdown', (e) => {
      isDragging = true;
      compareStage.setPointerCapture(e.pointerId);
      updateFromClientX(e.clientX);
    });

    compareStage.addEventListener('pointermove', (e) => {
      if (!isDragging) return;
      updateFromClientX(e.clientX);
    });

    const stopDragging = () => {
      isDragging = false;
    };

    compareStage.addEventListener('pointerup', stopDragging);
    compareStage.addEventListener('pointercancel', stopDragging);

    compareStage.addEventListener('keydown', (e) => {
      if (e.key === 'ArrowLeft') {
        e.preventDefault();
        setSplit(splitPercent - 4);
      } else if (e.key === 'ArrowRight') {
        e.preventDefault();
        setSplit(splitPercent + 4);
      }
    });

    document.querySelectorAll('.preset-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        const presetKey = btn.dataset.preset;
        const cfg = PRESETS[presetKey];
        if (!cfg) return;

        document.querySelectorAll('.preset-btn').forEach((b) => {
          b.classList.toggle('is-active', b === btn);
        });
        compareStage.dataset.preset = presetKey;
        if (afterLabel) afterLabel.textContent = cfg.label;
        if (telIta) telIta.textContent = cfg.ita;
        if (telPores) telPores.textContent = cfg.pores;
        if (telCatchlight) telCatchlight.textContent = cfg.catchlight;
      });
    });
  }

  /* ------------------------------------------------------------------------
     3. Usage Console Tabs & One-Click Copy
     ------------------------------------------------------------------------ */
  const consoleTabs = document.querySelectorAll('#usage .console-tab');
  const consoleCopyBtn = document.getElementById('console-copy-btn');
  let activeTabKey = 'desktop';

  const COPY_TARGETS = {
    cli: 'code-cli',
    mcp: 'code-mcp',
  };

  consoleTabs.forEach((tab) => {
    tab.addEventListener('click', () => {
      const target = tab.dataset.tab;
      if (!target) return;
      activeTabKey = target;

      consoleTabs.forEach((t) => {
        const active = t === tab;
        t.classList.toggle('is-active', active);
        t.setAttribute('aria-selected', String(active));
      });

      document.querySelectorAll('#usage .console-panel').forEach((panel) => {
        panel.classList.toggle('is-active', panel.id === `panel-${target}`);
      });

      if (consoleCopyBtn) {
        consoleCopyBtn.hidden = !COPY_TARGETS[target];
        consoleCopyBtn.classList.remove('is-copied');
        const label = consoleCopyBtn.querySelector('span');
        if (label) label.textContent = target === 'mcp' ? '复制配置' : '复制命令';
      }
    });
  });

  if (consoleCopyBtn) {
    consoleCopyBtn.addEventListener('click', async () => {
      const codeEl = document.getElementById(COPY_TARGETS[activeTabKey]);
      if (!codeEl) return;
      const text = codeEl.textContent || '';

      try {
        await navigator.clipboard.writeText(text);
      } catch {
        const ta = document.createElement('textarea');
        ta.value = text;
        ta.style.position = 'fixed';
        ta.style.opacity = '0';
        document.body.appendChild(ta);
        ta.select();
        document.execCommand('copy');
        document.body.removeChild(ta);
      }

      consoleCopyBtn.classList.add('is-copied');
      const label = consoleCopyBtn.querySelector('span');
      if (label) label.textContent = '已复制';
      setTimeout(() => {
        consoleCopyBtn.classList.remove('is-copied');
        if (label) label.textContent = activeTabKey === 'mcp' ? '复制配置' : '复制命令';
      }, 1800);
    });
  }

  /* ------------------------------------------------------------------------
     4. Changelog Category Filter
     ------------------------------------------------------------------------ */
  const filterBtns = document.querySelectorAll('.filter-btn');
  let activeFilter = 'all';

  const applyChangelogFilter = (filter) => {
    activeFilter = filter;
    document.querySelectorAll('#changelog-timeline .release-entry').forEach((entry) => {
      const cat = entry.dataset.category || 'release';
      const show = filter === 'all' || cat === filter;
      entry.classList.toggle('is-hidden', !show);
    });
  };

  filterBtns.forEach((btn) => {
    btn.addEventListener('click', () => {
      const filter = btn.dataset.filter || 'all';
      filterBtns.forEach((b) => b.classList.toggle('is-active', b === btn));
      applyChangelogFilter(filter);
    });
  });

  /* ------------------------------------------------------------------------
     5. Live GitHub Releases Sync (Download Links + Release Notes)
     ------------------------------------------------------------------------ */
  const formatBytes = (bytes) => {
    if (!bytes || bytes <= 0) return '';
    const mb = bytes / (1024 * 1024);
    return `${mb.toFixed(1)} MB`;
  };

  const formatDate = (iso) => {
    if (!iso) return '';
    return iso.slice(0, 10);
  };

  const parseReleaseBullets = (body) => {
    if (!body) return ['完整更新说明请查看 GitHub Release 页面。'];
    const lines = body
      .split(/\r?\n/)
      .map((l) => l.trim())
      .filter((l) => /^[-*•]\s+/.test(l))
      .map((l) => l.replace(/^[-*•]\s+/, '').replace(/\*\*(.*?)\*\*/g, '$1'))
      .slice(0, 6);
    if (lines.length > 0) return lines;
    const summary = body.replace(/\s+/g, ' ').trim().slice(0, 180);
    return [summary || '完整更新说明请查看 GitHub Release 页面。'];
  };

  const syncGitHubReleases = async () => {
    const syncStatus = document.getElementById('changelog-sync-status');
    try {
      const res = await fetch(RELEASES_API, {
        headers: { Accept: 'application/vnd.github+json' },
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const releases = await res.json();

      if (!Array.isArray(releases) || releases.length === 0) {
        if (syncStatus) syncStatus.textContent = '当前展示仓库里程碑记录 · 首个 Release 发布后自动同步';
        return;
      }

      const latest = releases.find((r) => !r.draft) || releases[0];
      const tag = latest.tag_name || 'v0.1.0';
      const pubDate = formatDate(latest.published_at);
      const assets = Array.isArray(latest.assets) ? latest.assets : [];

      const msiAsset = assets.find((a) => /\.msi$/i.test(a.name));
      const exeAsset = assets.find((a) => /\.exe$/i.test(a.name));
      const shaAsset = assets.find((a) => /sha256/i.test(a.name));

      // Update Hero & Download Card metadata
      const heroEyebrow = document.getElementById('hero-version-eyebrow');
      if (heroEyebrow) heroEyebrow.textContent = `LOCAL AI DARKROOM STUDIO · ${tag.toUpperCase()}`;

      const versionPill = document.getElementById('dl-version-pill');
      if (versionPill) versionPill.textContent = `${tag} · 独立离线版`;

      const dateInfo = document.getElementById('dl-date-info');
      if (dateInfo && pubDate) dateInfo.textContent = `发布日期：${pubDate} · GitHub Releases`;

      const msiBtn = document.getElementById('dl-btn-msi');
      const msiText = document.getElementById('dl-btn-msi-text');
      if (msiBtn && msiAsset) {
        msiBtn.href = msiAsset.browser_download_url;
        if (msiText) msiText.textContent = `下载 .msi (${formatBytes(msiAsset.size)})`;
      } else if (msiBtn && latest.html_url) {
        msiBtn.href = latest.html_url;
      }

      const exeBtn = document.getElementById('dl-btn-exe');
      const exeText = document.getElementById('dl-btn-exe-text');
      if (exeBtn && exeAsset) {
        exeBtn.href = exeAsset.browser_download_url;
        if (exeText) exeText.textContent = `下载 -setup.exe (${formatBytes(exeAsset.size)})`;
      } else if (exeBtn && latest.html_url) {
        exeBtn.href = latest.html_url;
      }

      const shaLink = document.getElementById('dl-sha-link');
      if (shaLink && shaAsset) {
        shaLink.href = shaAsset.browser_download_url;
        shaLink.textContent = `下载 ${shaAsset.name}`;
      }

      // Prepend live GitHub releases not already matching static v0.1.0
      const timeline = document.getElementById('changelog-timeline');
      if (timeline) {
        const existingVersions = new Set(
          Array.from(timeline.querySelectorAll('.release-version')).map((el) =>
            (el.textContent || '').trim().toLowerCase()
          )
        );

        const newReleases = releases.filter(
          (r) => !r.draft && !existingVersions.has((r.tag_name || '').trim().toLowerCase())
        );

        if (newReleases.length > 0) {
          timeline.querySelectorAll('.release-entry--latest').forEach((el) => {
            el.classList.remove('release-entry--latest');
          });
        }

        newReleases.reverse().forEach((rel, idx) => {
          const isNewest = idx === newReleases.length - 1;
          const article = document.createElement('article');
          article.className = `glass-panel release-entry reveal is-visible${isNewest ? ' release-entry--latest' : ''}`;
          article.dataset.category = 'release';

          const bullets = parseReleaseBullets(rel.body);
          const notesHtml = bullets.map((item) => `<li>${escapeHtml(item)}</li>`).join('');

          article.innerHTML = `
            <div class="release-head">
              <span class="release-version">${escapeHtml(rel.tag_name || '')}</span>
              ${isNewest ? '<span class="release-tag release-tag--highlight">最新正式版</span>' : '<span class="release-tag">GitHub Release</span>'}
              <time class="release-date" datetime="${escapeHtml(formatDate(rel.published_at))}">${escapeHtml(formatDate(rel.published_at))}</time>
            </div>
            <h3 class="release-title">${escapeHtml(rel.name || rel.tag_name || '新版本发布')}</h3>
            <ul class="release-notes">${notesHtml}</ul>
          `;
          timeline.prepend(article);
        });

        applyChangelogFilter(activeFilter);
      }

      if (syncStatus) syncStatus.textContent = `已同步 GitHub Releases · 最新版本 ${tag}`;
    } catch {
      if (syncStatus) syncStatus.textContent = '已加载内置里程碑 · 可前往 GitHub Releases 查看最新安装包';
    }
  };

  const escapeHtml = (str) =>
    String(str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');

  syncGitHubReleases();

  /* ------------------------------------------------------------------------
     6. Scroll Reveal Observer
     ------------------------------------------------------------------------ */
  const revealEls = document.querySelectorAll('.reveal');
  if ('IntersectionObserver' in window && revealEls.length > 0) {
    const observer = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            entry.target.classList.add('is-visible');
            observer.unobserve(entry.target);
          }
        });
      },
      { threshold: 0.12, rootMargin: '0px 0px -36px 0px' }
    );
    revealEls.forEach((el) => observer.observe(el));
  } else {
    revealEls.forEach((el) => el.classList.add('is-visible'));
  }

  /* ------------------------------------------------------------------------
     7. Preset Plaza & PC1 Share Code Workbench (预设广场与分享码引擎)
     ------------------------------------------------------------------------ */
  const PRESET_ISSUES_API = `https://api.github.com/repos/${GITHUB_REPO}/issues?labels=preset-share&state=open&per_page=30`;
  const NEW_PRESET_ISSUE_BASE = `https://github.com/${GITHUB_REPO}/issues/new`;

  const PARAM_LABELS = {
    skin_smoothing: '保真磨皮',
    skin_whitening: 'ITA° 美白',
    skin_tone_unify: '肤色均化',
    preserve_texture: '毛孔保留',
    blemish_removal: '瑕疵祛痘',
    under_eye_cleanup: '黑眼圈提亮',
    eye_bag_removal: '眼袋修饰',
    nasolabial_fold: '法令纹柔化',
    fine_wrinkle_removal: '细纹淡化',
    shine_removal: '油光抑制',
    dodge_burn: '中性灰光影',
    warmth_shift: '暖调偏移',
    jaw_slim: '自然颌线',
    body_skin_tone: '全身肤色同步',
  };

  const OFFICIAL_PRESETS = [
    {
      id: 'official-commercial',
      name: '商业旗舰 · Commercial',
      category: '商业精修',
      source: 'official',
      author: 'Portrait Craft',
      description: 'ITA° 自适应美白、酒窝保护分级祛纹、自然颌线微调与 80%+ 毛孔质感保留，适合商业棚拍与精修交付。',
      preset: 'commercial_portrait',
      strengths: {
        skin_smoothing: 0.36,
        skin_whitening: 0.74,
        skin_tone_unify: 0.84,
        preserve_texture: 0.95,
        blemish_removal: 0.6,
        eye_bag_removal: 0.76,
        nasolabial_fold: 0.74,
        fine_wrinkle_removal: 0.9,
        shine_removal: 0.54,
        dodge_burn: 0.38,
        jaw_slim: 0.46,
        allow_liquify: false,
        allow_face_reshape: true,
      },
    },
    {
      id: 'official-studio',
      name: '影棚高定 · Studio',
      category: '商业精修',
      source: 'official',
      author: 'Portrait Craft',
      description: '克制的成人棚拍精修，重点平衡面部高光与分级皱纹修饰，保持高级杂志质感。',
      preset: 'studio_portrait',
      strengths: {
        skin_smoothing: 0.14,
        skin_whitening: 0.46,
        skin_tone_unify: 0.58,
        preserve_texture: 0.97,
        blemish_removal: 0.36,
        eye_bag_removal: 0.52,
        nasolabial_fold: 0.46,
        fine_wrinkle_removal: 0.62,
        shine_removal: 0.44,
        dodge_burn: 0.32,
        jaw_slim: 0.18,
        allow_liquify: false,
        allow_face_reshape: true,
      },
    },
    {
      id: 'official-cool-glow',
      name: '清透冷白 · Cool Glow',
      category: '影棚氛围',
      source: 'official',
      author: 'Portrait Craft',
      description: '高通透冷白肌调与干净背景反差，适合室内冷调棚拍、证件照及高端形象照。',
      preset: 'cool_glow_portrait',
      strengths: {
        skin_smoothing: 0.28,
        skin_whitening: 0.68,
        skin_tone_unify: 0.72,
        preserve_texture: 0.92,
        blemish_removal: 0.55,
        under_eye_cleanup: 0.34,
        shine_removal: 0.48,
        dodge_burn: 0.42,
        warmth_shift: -0.08,
        allow_liquify: false,
        allow_face_reshape: false,
      },
    },
    {
      id: 'official-natural',
      name: '原生质感 · Natural',
      category: '原生自然',
      source: 'official',
      author: 'Portrait Craft',
      description: '极致保留真实皮肤肌理与原生骨骼结构，仅清除临时瑕疵与轻微油光，适合纪实与日常人像。',
      preset: 'natural_portrait',
      strengths: {
        skin_smoothing: 0.2,
        preserve_texture: 0.94,
        blemish_removal: 0.48,
        under_eye_cleanup: 0.24,
        shine_removal: 0.3,
        dodge_burn: 0.24,
        warmth_shift: 0.08,
        allow_liquify: false,
        allow_face_reshape: false,
      },
    },
    {
      id: 'official-backlit',
      name: '暖阳逆光 · Backlit Warm',
      category: '影棚氛围',
      source: 'official',
      author: 'Portrait Craft',
      description: '针对户外逆光与黄金时刻优化，柔和拉回面部暗部并赋予温润通透的肤色光泽。',
      preset: 'backlit_warm',
      strengths: {
        skin_smoothing: 0.26,
        preserve_texture: 0.94,
        blemish_removal: 0.5,
        under_eye_cleanup: 0.28,
        dodge_burn: 0.46,
        warmth_shift: 0.18,
        highlight_recovery: 0.36,
        shadow_lift: 0.42,
        allow_liquify: false,
        allow_face_reshape: false,
      },
    },
    {
      id: 'official-child-safe',
      name: '幼童柔护 · Child Safe',
      category: '儿童安全',
      source: 'official',
      author: 'Portrait Craft',
      description: '内置儿童安全约束：自动禁用液化与面部形变，严控磨皮上限，完整守护自然雀斑与童真神态。',
      preset: 'child_safe',
      strengths: {
        skin_smoothing: 0.18,
        preserve_texture: 0.96,
        blemish_removal: 0.35,
        under_eye_cleanup: 0.16,
        dodge_burn: 0.18,
        warmth_shift: 0.06,
        allow_liquify: false,
        allow_face_reshape: false,
      },
    },
  ];

  // Toast helper
  let toastTimer = null;
  const showToast = (msg) => {
    const el = document.getElementById('site-toast');
    if (!el) return;
    el.textContent = msg;
    el.classList.add('is-visible');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.remove('is-visible'), 2400);
  };

  // Clipboard helper
  const copyText = async (text, successMsg) => {
    try {
      await navigator.clipboard.writeText(text);
    } catch {
      const ta = document.createElement('textarea');
      ta.value = text;
      ta.style.position = 'fixed';
      ta.style.opacity = '0';
      document.body.appendChild(ta);
      ta.select();
      document.execCommand('copy');
      document.body.removeChild(ta);
    }
    if (successMsg) showToast(successMsg);
  };

  // UTF-8 Base64URL encode / decode (no external libs)
  const utf8ToBase64Url = (str) => {
    const bytes = new TextEncoder().encode(str);
    let binary = '';
    bytes.forEach((b) => {
      binary += String.fromCharCode(b);
    });
    return btoa(binary).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
  };

  const base64UrlToUtf8 = (b64url) => {
    let b64 = b64url.replace(/-/g, '+').replace(/_/g, '/');
    while (b64.length % 4) b64 += '=';
    const binary = atob(b64);
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i += 1) {
      bytes[i] = binary.charCodeAt(i);
    }
    return new TextDecoder().decode(bytes);
  };

  // Encode preset object -> PC1-... share code
  const encodeShareCode = (item) => {
    const compact = {
      v: 1,
      n: String(item.name || '未命名预设').slice(0, 48),
      c: String(item.category || '商业精修').slice(0, 24),
      d: String(item.description || '').slice(0, 140),
      p: String(item.preset || 'commercial_portrait'),
      s: item.strengths && typeof item.strengths === 'object' ? item.strengths : {},
    };
    if (item.adjustments && typeof item.adjustments === 'object') {
      compact.a = item.adjustments;
    }
    return `PC1-${utf8ToBase64Url(JSON.stringify(compact))}`;
  };

  // Build Portrait Craft parseRecipeBundle-compatible JSON string
  const buildRecipeBundleJson = (item) => {
    const recipe = {
      version: 1,
      preset: item.preset || 'commercial_portrait',
      strengths: item.strengths || {},
    };
    if (item.adjustments) {
      recipe.adjustments = item.adjustments;
    }
    return JSON.stringify(
      {
        kind: 'portrait-craft.preset-library',
        version: 1,
        includes_local_masks: false,
        presets: [
          {
            name: item.name || 'Imported Preset',
            category: item.category || '商业精修',
            favorite: false,
            recipe,
          },
        ],
      },
      null,
      2
    );
  };

  const downloadPresetJson = (item) => {
    const content = buildRecipeBundleJson(item);
    const blob = new Blob([content], { type: 'application/json;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const safeName = (item.name || 'portrait-craft-preset')
      .replace(/[\\/:*?"<>|\s]+/g, '-')
      .replace(/-+/g, '-')
      .replace(/^-|-$/g, '')
      .toLowerCase();
    const a = document.createElement('a');
    a.href = url;
    a.download = `${safeName || 'preset'}.portrait-craft.json`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
    showToast(`已下载「${item.name}」配方文件，可直接导入桌面端`);
  };

  const buildShareUrl = (code) => {
    const base = `${window.location.origin}${window.location.pathname}`;
    return `${base}?preset=${encodeURIComponent(code)}#presets`;
  };

  // Parse PC1 share code, URL with ?preset=, or Portrait Craft JSON recipe/bundle
  const parsePresetInput = (rawInput) => {
    const trimmed = String(rawInput || '').trim();
    if (!trimmed) throw new Error('请输入分享码（PC1-...）、分享链接或 JSON 配方。');

    // 1. Extract PC1-... token from raw text or URL
    let token = null;
    if (/^https?:\/\//i.test(trimmed)) {
      try {
        const u = new URL(trimmed);
        const qp = u.searchParams.get('preset');
        if (qp && qp.startsWith('PC1-')) token = qp.trim();
      } catch {
        // fall through to regex match
      }
    }
    if (!token) {
      const m = trimmed.match(/PC1-[A-Za-z0-9_-]{12,}/);
      if (m) token = m[0];
    }

    if (token) {
      const jsonStr = base64UrlToUtf8(token.slice(4));
      const data = JSON.parse(jsonStr);
      if (!data || data.v !== 1 || typeof data.p !== 'string') {
        throw new Error('分享码格式无效或版本不受支持。');
      }
      return {
        name: String(data.n || '分享预设').slice(0, 48),
        category: String(data.c || '商业精修').slice(0, 24),
        description: String(data.d || '通过 PC1 分享码导入的人像精修配方。'),
        preset: data.p,
        strengths: data.s && typeof data.s === 'object' ? data.s : {},
        adjustments: data.a && typeof data.a === 'object' ? data.a : undefined,
      };
    }

    // 2. Try parsing JSON (either preset-library bundle or single recipe)
    const jsonMatch = trimmed.match(/\{[\s\S]*\}/);
    if (!jsonMatch) {
      throw new Error('未识别到有效的 PC1- 分享码或 JSON 配方。');
    }
    const parsed = JSON.parse(jsonMatch[0]);
    if (parsed && parsed.kind === 'portrait-craft.preset-library' && Array.isArray(parsed.presets) && parsed.presets.length > 0) {
      const first = parsed.presets[0];
      const rec = first.recipe || {};
      return {
        name: String(first.name || '导入预设').slice(0, 48),
        category: String(first.category || '商业精修').slice(0, 24),
        description: '从 Portrait Craft 预设库 JSON 解析。',
        preset: String(rec.preset || 'commercial_portrait'),
        strengths: rec.strengths && typeof rec.strengths === 'object' ? rec.strengths : {},
        adjustments: rec.adjustments && typeof rec.adjustments === 'object' ? rec.adjustments : undefined,
      };
    }
    if (parsed && (typeof parsed.preset === 'string' || (parsed.strengths && typeof parsed.strengths === 'object'))) {
      return {
        name: String(parsed.name || parsed.display_name || '自定义配方').slice(0, 48),
        category: String(parsed.category || '商业精修').slice(0, 24),
        description: String(parsed.description || '从 Portrait Craft 单条配方 JSON 解析。'),
        preset: String(parsed.preset || 'commercial_portrait'),
        strengths: parsed.strengths && typeof parsed.strengths === 'object' ? parsed.strengths : {},
        adjustments: parsed.adjustments && typeof parsed.adjustments === 'object' ? parsed.adjustments : undefined,
      };
    }
    throw new Error('JSON 缺少 preset 或 strengths 字段，请确认来自 Portrait Craft 导出文件。');
  };

  // Plaza state & rendering
  let allPresets = [...OFFICIAL_PRESETS];
  let activePlazaFilter = 'all';
  let currentDecodedPreset = null;
  let currentEncodedCode = '';

  const getTopStrengthEntries = (strengths, limit = 4) => {
    if (!strengths || typeof strengths !== 'object') return [];
    const priority = [
      'skin_smoothing',
      'skin_whitening',
      'preserve_texture',
      'blemish_removal',
      'skin_tone_unify',
      'jaw_slim',
      'dodge_burn',
      'shine_removal',
      'eye_bag_removal',
      'nasolabial_fold',
      'warmth_shift',
    ];
    const items = [];
    for (const key of priority) {
      if (typeof strengths[key] === 'number' && strengths[key] !== 0) {
        items.push([key, strengths[key]]);
      }
      if (items.length >= limit) break;
    }
    return items;
  };

  const renderDecodedPreview = (item, highlight = false) => {
    currentDecodedPreset = item;
    const box = document.getElementById('decoded-result-box');
    const titleEl = document.getElementById('decoded-title');
    const metaEl = document.getElementById('decoded-meta');
    const descEl = document.getElementById('decoded-desc');
    const barsEl = document.getElementById('decoded-param-bars');
    const actionsEl = document.getElementById('decoded-actions');

    if (titleEl) titleEl.textContent = item.name;
    if (metaEl) metaEl.textContent = `${item.category} · 基准 ${item.preset}`;
    if (descEl) descEl.textContent = item.description || '已成功解析 Portrait Craft 精修配方。';
    if (box) box.classList.toggle('is-highlighted', highlight);

    if (barsEl) {
      const entries = getTopStrengthEntries(item.strengths, 6);
      if (entries.length === 0) {
        barsEl.innerHTML = '<span style="font-size:12px;color:var(--ink-tertiary)">使用基准预设默认强度参数</span>';
      } else {
        barsEl.innerHTML = entries
          .map(([key, val]) => {
            const label = PARAM_LABELS[key] || key;
            const pct = Math.min(100, Math.max(4, Math.round(Math.abs(val) * 100)));
            const formatted = key === 'preserve_texture' ? `${Math.round(val * 100)}%` : val.toFixed(2);
            return `
              <div class="param-bar-item">
                <div class="param-bar-top">
                  <span>${escapeHtml(label)}</span>
                  <strong>${escapeHtml(formatted)}</strong>
                </div>
                <div class="param-bar-track">
                  <div class="param-bar-fill" style="width:${pct}%"></div>
                </div>
              </div>
            `;
          })
          .join('');
      }
    }

    if (actionsEl) actionsEl.hidden = false;
  };

  const renderPresetGrid = () => {
    const grid = document.getElementById('preset-grid');
    if (!grid) return;

    const filtered = allPresets.filter((item) => {
      if (activePlazaFilter === 'all') return true;
      if (activePlazaFilter === 'community') return item.source === 'community';
      return item.category === activePlazaFilter;
    });

    if (filtered.length === 0) {
      grid.innerHTML = `
        <div class="glass-panel plaza-empty">
          当前分类暂无社区投稿预设。点击右上角「投稿我的预设」，通过 GitHub 成为第一位分享者吧！
        </div>
      `;
      return;
    }

    grid.innerHTML = filtered
      .map((item) => {
        const isCommunity = item.source === 'community';
        const badgeText = isCommunity ? `社区 · @${item.author}` : '官方精选';
        const chips = getTopStrengthEntries(item.strengths, 4)
          .map(([k, v]) => {
            const label = PARAM_LABELS[k] || k;
            const valStr = k === 'preserve_texture' ? `${Math.round(v * 100)}%` : v.toFixed(2);
            return `<span class="preset-param-chip">${escapeHtml(label)}<strong>${escapeHtml(valStr)}</strong></span>`;
          })
          .join('');

        const previewHtml = item.previewImage
          ? `<div class="preset-card-preview"><img src="${escapeHtml(item.previewImage)}" alt="${escapeHtml(item.name)} 效果图" loading="lazy" /></div>`
          : '';

        const issueLinkHtml = item.issueUrl
          ? `<a href="${escapeHtml(item.issueUrl)}" target="_blank" rel="noopener noreferrer" class="preset-category-tag" title="查看原帖">#${escapeHtml(String(item.issueNumber || ''))} · ${escapeHtml(item.category)}</a>`
          : `<span class="preset-category-tag">${escapeHtml(item.category)}</span>`;

        return `
          <article class="glass-panel glass-panel--interactive preset-card" data-preset-id="${escapeHtml(item.id)}">
            <div class="preset-card-head">
              <span class="preset-source-badge${isCommunity ? ' preset-source-badge--community' : ''}">${escapeHtml(badgeText)}</span>
              ${issueLinkHtml}
            </div>
            ${previewHtml}
            <h3>${escapeHtml(item.name)}</h3>
            <p class="preset-card-desc">${escapeHtml(item.description)}</p>
            <div class="preset-params">${chips}</div>
            <div class="preset-card-actions">
              <button type="button" class="card-action-btn card-action-btn--accent" data-action="copy-code" data-id="${escapeHtml(item.id)}">复制分享码</button>
              <button type="button" class="card-action-btn" data-action="copy-url" data-id="${escapeHtml(item.id)}">分享链接</button>
              <button type="button" class="card-action-btn" data-action="download-json" data-id="${escapeHtml(item.id)}">下载 .json</button>
            </div>
          </article>
        `;
      })
      .join('');
  };

  // Delegate preset card button clicks
  const presetGridEl = document.getElementById('preset-grid');
  if (presetGridEl) {
    presetGridEl.addEventListener('click', (e) => {
      const btn = e.target.closest('button[data-action]');
      if (!btn) return;
      const item = allPresets.find((p) => p.id === btn.dataset.id);
      if (!item) return;

      const code = encodeShareCode(item);
      if (btn.dataset.action === 'copy-code') {
        copyText(code, `已复制「${item.name}」分享码`);
        renderDecodedPreview(item, true);
      } else if (btn.dataset.action === 'copy-url') {
        copyText(buildShareUrl(code), `已复制「${item.name}」分享链接`);
        renderDecodedPreview(item, true);
      } else if (btn.dataset.action === 'download-json') {
        downloadPresetJson(item);
      }
    });
  }

  // Plaza filter buttons
  document.querySelectorAll('.plaza-filter-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      activePlazaFilter = btn.dataset.plazaFilter || 'all';
      document.querySelectorAll('.plaza-filter-btn').forEach((b) => {
        b.classList.toggle('is-active', b === btn);
      });
      renderPresetGrid();
    });
  });

  // Workbench tab switching (Decode vs Encode)
  document.querySelectorAll('.workbench-tab').forEach((tab) => {
    tab.addEventListener('click', () => {
      const target = tab.dataset.workbench;
      if (!target) return;
      document.querySelectorAll('.workbench-tab').forEach((t) => {
        const active = t === tab;
        t.classList.toggle('is-active', active);
        t.setAttribute('aria-selected', String(active));
      });
      document.getElementById('wb-panel-decode')?.classList.toggle('is-active', target === 'decode');
      document.getElementById('wb-panel-encode')?.classList.toggle('is-active', target === 'encode');
    });
  });

  // Decode workbench actions
  const decodeInput = document.getElementById('decode-input');
  const decodeError = document.getElementById('decode-error');

  const runDecode = (raw) => {
    if (decodeError) decodeError.textContent = '';
    try {
      const item = parsePresetInput(raw);
      renderDecodedPreview(item, true);
      showToast(`已解析预设「${item.name}」`);
    } catch (err) {
      if (decodeError) decodeError.textContent = err instanceof Error ? err.message : '解析失败，请检查输入格式。';
    }
  };

  document.getElementById('btn-decode-run')?.addEventListener('click', () => {
    runDecode(decodeInput?.value || '');
  });

  document.getElementById('btn-decode-sample')?.addEventListener('click', () => {
    const sampleCode = encodeShareCode(OFFICIAL_PRESETS[0]);
    if (decodeInput) decodeInput.value = sampleCode;
    runDecode(sampleCode);
  });

  document.getElementById('btn-decoded-download')?.addEventListener('click', () => {
    if (currentDecodedPreset) downloadPresetJson(currentDecodedPreset);
  });

  document.getElementById('btn-decoded-copy-code')?.addEventListener('click', () => {
    if (!currentDecodedPreset) return;
    copyText(encodeShareCode(currentDecodedPreset), '已复制分享码');
  });

  document.getElementById('btn-decoded-copy-url')?.addEventListener('click', () => {
    if (!currentDecodedPreset) return;
    copyText(buildShareUrl(encodeShareCode(currentDecodedPreset)), '已复制分享链接');
  });

  // Encode workbench actions
  const encodeFile = document.getElementById('encode-file');
  const encodeJson = document.getElementById('encode-json');
  const encodeName = document.getElementById('encode-name');
  const encodeCategory = document.getElementById('encode-category');
  const encodeDesc = document.getElementById('encode-desc');
  const encodeError = document.getElementById('encode-error');

  encodeFile?.addEventListener('change', (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      if (encodeJson && typeof reader.result === 'string') {
        encodeJson.value = reader.result;
        if (encodeName && !encodeName.value.trim()) {
          encodeName.value = file.name.replace(/\.portrait-craft\.json$|\.json$/i, '');
        }
        showToast(`已载入 ${file.name}`);
      }
    };
    reader.readAsText(file);
  });

  document.getElementById('btn-encode-run')?.addEventListener('click', () => {
    if (encodeError) encodeError.textContent = '';
    try {
      const parsed = parsePresetInput(encodeJson?.value || '');
      const finalPreset = {
        ...parsed,
        name: (encodeName?.value || '').trim() || parsed.name,
        category: encodeCategory?.value || parsed.category || '商业精修',
        description: (encodeDesc?.value || '').trim() || parsed.description,
      };
      const code = encodeShareCode(finalPreset);
      currentEncodedCode = code;

      const outEl = document.getElementById('encoded-code-output');
      const sizeEl = document.getElementById('encoded-size-meta');
      const actionsEl = document.getElementById('encoded-actions');
      const submitBtn = document.getElementById('btn-encoded-submit-gh');

      if (outEl) outEl.textContent = code;
      if (sizeEl) sizeEl.textContent = `PC1 · ${code.length} 字符`;
      if (actionsEl) actionsEl.hidden = false;

      if (submitBtn) {
        const params = new URLSearchParams({
          template: 'preset-share.yml',
          labels: 'preset-share',
          title: `[预设] ${finalPreset.name}`,
          preset_name: finalPreset.name,
          category: finalPreset.category,
          summary: finalPreset.description,
          payload: code,
        });
        submitBtn.href = `${NEW_PRESET_ISSUE_BASE}?${params.toString()}`;
      }

      showToast('分享码已生成，可一键复制或投稿到 GitHub 广场');
    } catch (err) {
      if (encodeError) encodeError.textContent = err instanceof Error ? err.message : '生成失败，请检查 JSON 格式。';
    }
  });

  document.getElementById('btn-encoded-copy-code')?.addEventListener('click', () => {
    if (currentEncodedCode) copyText(currentEncodedCode, '已复制分享码');
  });

  document.getElementById('btn-encoded-copy-url')?.addEventListener('click', () => {
    if (currentEncodedCode) copyText(buildShareUrl(currentEncodedCode), '已复制分享链接');
  });

  // Parse GitHub Issue Form body into a community preset entry
  const parseIssueField = (body, heading) => {
    const escaped = heading.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    const regex = new RegExp(`###\\s*${escaped}\\s*\\r?\\n+([\\s\\S]*?)(?=\\r?\\n###\\s|$)`, 'i');
    const match = body.match(regex);
    if (!match) return '';
    const val = match[1].trim();
    return val === '_No response_' ? '' : val;
  };

  const extractSafeImageUrl = (text) => {
    if (!text) return '';
    const mdImg = text.match(/!\[[^\]]*\]\((https:\/\/[^)\s]+)\)/i);
    if (mdImg) return mdImg[1];
    const htmlImg = text.match(/src=["'](https:\/\/[^"'\s]+)["']/i);
    if (htmlImg) return htmlImg[1];
    return '';
  };

  const syncCommunityPresets = async () => {
    const statusEl = document.getElementById('plaza-sync-status');
    try {
      const res = await fetch(PRESET_ISSUES_API, {
        headers: { Accept: 'application/vnd.github+json' },
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const issues = await res.json();
      if (!Array.isArray(issues)) throw new Error('Invalid issues response');

      const communityItems = [];
      for (const issue of issues) {
        if (issue.pull_request) continue;
        const body = String(issue.body || '');
        const payloadText = parseIssueField(body, '分享码 (PC1-...) 或配方 JSON') || body;
        try {
          const decoded = parsePresetInput(payloadText);
          const formName = parseIssueField(body, '预设名称');
          const formCategory = parseIssueField(body, '风格分类');
          const formSummary = parseIssueField(body, '适用场景与效果说明');
          const previewField = parseIssueField(body, '效果对比样张（可选）');

          communityItems.push({
            id: `gh-issue-${issue.number}`,
            name: formName || String(issue.title || '').replace(/^\[预设\]\s*/, '') || decoded.name,
            category: formCategory || decoded.category || '商业精修',
            description: formSummary || decoded.description,
            preset: decoded.preset,
            strengths: decoded.strengths,
            adjustments: decoded.adjustments,
            source: 'community',
            author: issue.user?.login || 'community',
            issueNumber: issue.number,
            issueUrl: issue.html_url,
            previewImage: extractSafeImageUrl(previewField || body),
          });
        } catch {
          // Skip issues that do not contain a valid PC1 code or JSON recipe
        }
      }

      allPresets = [...communityItems, ...OFFICIAL_PRESETS];
      renderPresetGrid();

      if (statusEl) {
        statusEl.textContent =
          communityItems.length > 0
            ? `已同步 ${communityItems.length} 个社区投稿 · 共 ${allPresets.length} 套预设`
            : `已加载 ${OFFICIAL_PRESETS.length} 套官方精选 · 欢迎投稿首个社区预设`;
      }
    } catch {
      if (statusEl) statusEl.textContent = `已加载 ${OFFICIAL_PRESETS.length} 套官方精选 · 社区投稿将自动同步`;
    }
  };

  // Initial render + check URL ?preset=PC1-... deep link
  renderPresetGrid();
  syncCommunityPresets();

  const urlPresetParam = new URLSearchParams(window.location.search).get('preset');
  if (urlPresetParam) {
    if (decodeInput) decodeInput.value = urlPresetParam;
    try {
      const decoded = parsePresetInput(urlPresetParam);
      renderDecodedPreview(decoded, true);
      setTimeout(() => {
        document.getElementById('share-workbench')?.scrollIntoView({ behavior: 'smooth', block: 'center' });
      }, 350);
    } catch {
      if (decodeError) decodeError.textContent = '链接中的预设分享码无效。';
    }
  }
})();


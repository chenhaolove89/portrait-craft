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
  const consoleTabs = document.querySelectorAll('.console-tab');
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

      document.querySelectorAll('.console-panel').forEach((panel) => {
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
})();

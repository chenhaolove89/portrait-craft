/* ==========================================================================
   Portrait Craft — Official Website Interactions & Live GitHub Sync
   ========================================================================== */

(() => {
  'use strict';

  const GITHUB_REPO = 'chenhaolove89/portrait-craft';
  const RELEASES_API = `https://api.github.com/repos/${GITHUB_REPO}/releases?per_page=8`;
  const REPO_API = `https://api.github.com/repos/${GITHUB_REPO}`;
  const PRESET_ISSUES_API = `https://api.github.com/repos/${GITHUB_REPO}/issues?labels=preset-share&state=open&per_page=30`;
  const NEW_PRESET_ISSUE_BASE = `https://github.com/${GITHUB_REPO}/issues/new`;
  const LATEST_APK_FALLBACK_URL = `https://github.com/${GITHUB_REPO}/releases/latest/download/Portrait-Craft-Mobile-android-arm64.apk`;

  let syncedApkSizeText = '';
  let syncedApkTag = 'v0.2.2';
  let currentLang = 'zh';

  const escapeHtml = (str) =>
    String(str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');

  const formatNumber = (num) => new Intl.NumberFormat(currentLang === 'en' ? 'en-US' : 'zh-CN').format(num);

  /* ------------------------------------------------------------------------
     1. Toast & Clipboard Helpers
     ------------------------------------------------------------------------ */
  let toastTimer = null;
  const showToast = (msg) => {
    const el = document.getElementById('site-toast');
    if (!el) return;
    el.textContent = msg;
    el.classList.add('is-visible');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.remove('is-visible'), 2400);
  };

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

  /* ------------------------------------------------------------------------
     2. Header Scroll State, Scroll-Spy & Mobile Drawer
     ------------------------------------------------------------------------ */
  const header = document.getElementById('site-header');
  const mobileToggle = document.getElementById('nav-mobile-toggle');
  const navLinks = document.getElementById('nav-links');

  const updateHeaderScroll = () => {
    if (!header) return;
    header.classList.toggle('is-scrolled', window.scrollY > 20);
  };
  window.addEventListener('scroll', updateHeaderScroll, { passive: true });
  updateHeaderScroll();

  if (mobileToggle && navLinks) {
    const closeNav = () => {
      navLinks.classList.remove('is-open');
      mobileToggle.setAttribute('aria-expanded', 'false');
    };

    mobileToggle.addEventListener('click', () => {
      const open = navLinks.classList.toggle('is-open');
      mobileToggle.setAttribute('aria-expanded', String(open));
    });

    navLinks.querySelectorAll('a').forEach((link) => {
      link.addEventListener('click', closeNav);
    });

    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape' && navLinks.classList.contains('is-open')) {
        closeNav();
        mobileToggle.focus();
      }
    });
  }

  // Highlight active navigation link while scrolling
  const navAnchors = Array.from(document.querySelectorAll('.nav-links a[href^="#"]'));
  if ('IntersectionObserver' in window && navAnchors.length > 0) {
    const sectionMap = new Map();
    navAnchors.forEach((a) => {
      const id = a.getAttribute('href')?.slice(1);
      const sec = id ? document.getElementById(id) : null;
      if (sec) sectionMap.set(sec, a);
    });

    const spyObserver = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            navAnchors.forEach((a) => a.classList.remove('is-active'));
            sectionMap.get(entry.target)?.classList.add('is-active');
          }
        });
      },
      { rootMargin: '-32% 0px -56% 0px', threshold: 0 }
    );
    sectionMap.forEach((_a, sec) => spyObserver.observe(sec));
  }

  /* ------------------------------------------------------------------------
     3. Interactive Darkroom Theater (Split Compare + Live Sliders + 200% Loupe)
     ------------------------------------------------------------------------ */
  const compareStage = document.getElementById('compare-stage');
  const afterLabel = document.getElementById('compare-after-label');
  const telIta = document.getElementById('tel-ita');
  const telPores = document.getElementById('tel-pores');
  const telCatchlight = document.getElementById('tel-catchlight');
  const darkroomFilename = document.getElementById('darkroom-filename');
  const compareImgBefore = document.getElementById('compare-img-before');
  const compareImgAfter = document.getElementById('compare-img-after');

  const sliderLuma = document.getElementById('slider-luma');
  const sliderContrast = document.getElementById('slider-contrast');
  const sliderWarmth = document.getElementById('slider-warmth');
  const valLuma = document.getElementById('val-luma');
  const valContrast = document.getElementById('val-contrast');
  const valWarmth = document.getElementById('val-warmth');
  const btnInspectorReset = document.getElementById('btn-inspector-reset');

  const btnLoupeToggle = document.getElementById('btn-loupe-toggle');
  const opticalLoupe = document.getElementById('optical-loupe');
  const loupeLens = document.getElementById('loupe-lens');
  const loupeReadout = document.getElementById('loupe-readout');

  const RAW_FILTER = 'brightness(0.81) contrast(0.83) saturate(0.72) sepia(0.11) hue-rotate(-3deg)';

  const SCENES = {
    studio: {
      src: './assets/portrait-studio.jpg',
      filename: 'STUDIO_85MM_042.ARW · 16-BIT PROPHOTO',
      defaultPreset: 'commercial',
      labelZh: '商业精修 · Commercial',
      labelEn: 'Commercial Retouch',
      ita: 54.2,
      pores: 84,
      catchlightZh: '光学 4 层',
      catchlightEn: '4-Layer Optical',
    },
    backlit: {
      src: './assets/portrait-backlit.jpg',
      filename: 'GOLDEN_85MM_118.ARW · BACKLIT WARM',
      defaultPreset: 'natural',
      labelZh: '暖阳逆光 · Backlit Warm',
      labelEn: 'Backlit Warm',
      ita: 51.6,
      pores: 88,
      catchlightZh: '自然微光',
      catchlightEn: 'Natural Rim',
    },
    idphoto: {
      src: './assets/portrait-idphoto.jpg',
      filename: 'ID_300DPI_2INCH.CR3 · STUDIO BLUE',
      defaultPreset: 'cool_glow',
      labelZh: '专业证件 · 300 DPI ID',
      labelEn: '300 DPI Studio ID',
      ita: 56.8,
      pores: 86,
      catchlightZh: '八角柔光',
      catchlightEn: 'Octabox Soft',
    },
    child: {
      src: './assets/portrait-child.jpg',
      filename: 'FAMILY_50MM_019.DNG · CHILD SAFE',
      defaultPreset: 'natural',
      labelZh: '幼童柔护 · Child Safe',
      labelEn: 'Child Safe Guard',
      ita: 52.4,
      pores: 96,
      catchlightZh: '自然窗光',
      catchlightEn: 'Window Light',
    },
  };

  const PRESETS = {
    commercial: {
      labelZh: '商业精修 · Commercial',
      labelEn: 'Commercial Retouch',
      luma: 54,
      contrast: 52,
      warmth: -4,
      ita: 54.2,
      pores: 84,
      catchlightZh: '光学 4 层',
      catchlightEn: '4-Layer Optical',
    },
    natural: {
      labelZh: '原生质感 · Natural',
      labelEn: 'Natural Texture',
      luma: 48,
      contrast: 50,
      warmth: 6,
      ita: 50.4,
      pores: 92,
      catchlightZh: '自然微光',
      catchlightEn: 'Natural Soft',
    },
    cool_glow: {
      labelZh: '冷白通透 · Cool Glow',
      labelEn: 'Cool Translucent',
      luma: 74,
      contrast: 54,
      warmth: -14,
      ita: 61.5,
      pores: 82,
      catchlightZh: '八角柔光',
      catchlightEn: 'Octabox Soft',
    },
  };

  let activeSceneKey = 'studio';
  let activePresetKey = 'commercial';
  let splitPercent = 50;
  let loupeActive = false;
  let currentAfterFilter = '';

  const buildAfterFilter = () => {
    const lumaVal = Number(sliderLuma?.value ?? 62);
    const contVal = Number(sliderContrast?.value ?? 58);
    const warmVal = Number(sliderWarmth?.value ?? 0);

    const brightness = (0.92 + (lumaVal / 100) * 0.19).toFixed(3);
    const contrast = (0.93 + (contVal / 100) * 0.2).toFixed(3);
    const saturate = (0.98 + (contVal - 50) * 0.0018 - Math.abs(warmVal) * 0.0015).toFixed(3);
    const sepia = warmVal > 0 ? (warmVal * 0.0026).toFixed(3) : '0';
    const hue = (warmVal * -0.1).toFixed(1);

    currentAfterFilter = `brightness(${brightness}) contrast(${contrast}) saturate(${saturate}) sepia(${sepia}) hue-rotate(${hue}deg)`;
    if (compareImgAfter) {
      compareImgAfter.style.filter = currentAfterFilter;
    }

    // Update slider readouts
    const lumaSigned = lumaVal - 38;
    const contSigned = contVal - 40;
    if (valLuma) valLuma.textContent = lumaSigned > 0 ? `+${lumaSigned}` : String(lumaSigned);
    if (valContrast) valContrast.textContent = contSigned > 0 ? `+${contSigned}` : String(contSigned);
    if (valWarmth) valWarmth.textContent = warmVal > 0 ? `+${warmVal}` : String(warmVal);

    // Live subtle telemetry response
    const scene = SCENES[activeSceneKey] || SCENES.studio;
    const preset = PRESETS[activePresetKey] || PRESETS.commercial;
    const liveIta = (preset.ita + (lumaVal - preset.luma) * 0.14 - warmVal * 0.08).toFixed(1);
    const livePores = Math.min(98, Math.max(76, Math.round(scene.pores - (lumaVal - 50) * 0.08)));
    if (telIta) telIta.textContent = `${liveIta}°`;
    if (telPores) telPores.textContent = `${livePores}%`;
  };

  const applyPresetMood = (presetKey, sceneOverride) => {
    const cfg = PRESETS[presetKey] || PRESETS.commercial;
    activePresetKey = presetKey;
    document.querySelectorAll('.mood-btn').forEach((b) => {
      b.classList.toggle('is-active', b.dataset.preset === presetKey);
    });
    if (compareStage) compareStage.dataset.preset = presetKey;
    if (sliderLuma) sliderLuma.value = String(cfg.luma);
    if (sliderContrast) sliderContrast.value = String(cfg.contrast);
    if (sliderWarmth) sliderWarmth.value = String(cfg.warmth);

    const meta = sceneOverride || cfg;
    if (afterLabel) {
      afterLabel.textContent = currentLang === 'en' ? meta.labelEn : meta.labelZh;
    }
    if (telCatchlight) {
      telCatchlight.textContent = currentLang === 'en' ? meta.catchlightEn : meta.catchlightZh;
    }
    buildAfterFilter();
  };

  if (compareStage) {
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

    const updateLoupePosition = (clientX, clientY) => {
      if (!loupeActive || !opticalLoupe || !loupeLens || !compareImgAfter) return;
      const rect = compareStage.getBoundingClientRect();
      const x = clientX - rect.left;
      const y = clientY - rect.top;
      if (x < 0 || y < 0 || x > rect.width || y > rect.height) {
        opticalLoupe.classList.remove('is-visible');
        return;
      }

      const loupeSize = 160;
      const zoom = 2.15;
      opticalLoupe.style.transform = `translate(${x - loupeSize / 2}px, ${y - loupeSize / 2}px)`;
      opticalLoupe.classList.add('is-visible');

      // Map coordinates accurately for object-fit: cover + object-position: center 20%
      const natW = compareImgAfter.naturalWidth || 1152;
      const natH = compareImgAfter.naturalHeight || 864;
      const stageRatio = rect.width / rect.height;
      const imgRatio = natW / natH;

      let renderW = rect.width;
      let renderH = rect.height;
      let offsetX = 0;
      let offsetY = 0;

      if (stageRatio > imgRatio) {
        renderW = rect.width;
        renderH = rect.width / imgRatio;
        offsetY = (rect.height - renderH) * 0.2;
      } else {
        renderH = rect.height;
        renderW = rect.height * imgRatio;
        offsetX = (rect.width - renderW) * 0.5;
      }

      const bgW = renderW * zoom;
      const bgH = renderH * zoom;
      const bgX = -((x - offsetX) * zoom - loupeSize / 2);
      const bgY = -((y - offsetY) * zoom - loupeSize / 2);

      const isRawSide = (x / rect.width) * 100 < splitPercent;
      loupeLens.style.backgroundImage = `url("${compareImgAfter.currentSrc || compareImgAfter.src}")`;
      loupeLens.style.backgroundSize = `${bgW}px ${bgH}px`;
      loupeLens.style.backgroundPosition = `${bgX}px ${bgY}px`;
      loupeLens.style.filter = isRawSide ? RAW_FILTER : currentAfterFilter;

      if (loupeReadout) {
        loupeReadout.textContent = isRawSide ? '200% · RAW' : '200% · PORES';
      }
    };

    compareStage.addEventListener('pointerdown', (e) => {
      if (loupeActive) return;
      isDragging = true;
      compareStage.setPointerCapture(e.pointerId);
      updateFromClientX(e.clientX);
    });

    compareStage.addEventListener('pointermove', (e) => {
      if (loupeActive) {
        updateLoupePosition(e.clientX, e.clientY);
        return;
      }
      if (!isDragging) return;
      updateFromClientX(e.clientX);
    });

    compareStage.addEventListener('pointerleave', () => {
      if (opticalLoupe) opticalLoupe.classList.remove('is-visible');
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

    btnLoupeToggle?.addEventListener('click', () => {
      loupeActive = !loupeActive;
      btnLoupeToggle.classList.toggle('is-active', loupeActive);
      btnLoupeToggle.setAttribute('aria-pressed', String(loupeActive));
      compareStage.classList.toggle('loupe-enabled', loupeActive);
      if (!loupeActive && opticalLoupe) {
        opticalLoupe.classList.remove('is-visible');
      } else {
        showToast(
          currentLang === 'en'
            ? 'Move cursor over portrait to inspect 200% pores'
            : '移动鼠标至人像面部即可 200% 检视原生毛孔细节'
        );
      }
    });

    [sliderLuma, sliderContrast, sliderWarmth].forEach((sl) => {
      sl?.addEventListener('input', buildAfterFilter);
    });

    btnInspectorReset?.addEventListener('click', () => {
      applyPresetMood(activePresetKey);
      showToast(currentLang === 'en' ? 'Reset to preset baseline' : '已复位至当前预设基准');
    });

    document.querySelectorAll('.mood-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        applyPresetMood(btn.dataset.preset || 'commercial');
      });
    });

    document.querySelectorAll('.film-thumb').forEach((btn) => {
      btn.addEventListener('click', () => {
        const sceneKey = btn.dataset.scene;
        const scene = SCENES[sceneKey];
        if (!scene) return;
        activeSceneKey = sceneKey;
        document.querySelectorAll('.film-thumb').forEach((b) => {
          b.classList.toggle('is-active', b === btn);
        });
        if (compareImgBefore) compareImgBefore.src = scene.src;
        if (compareImgAfter) compareImgAfter.src = scene.src;
        if (darkroomFilename) darkroomFilename.textContent = scene.filename;
        applyPresetMood(scene.defaultPreset, scene);
      });
    });

    applyPresetMood('commercial', SCENES.studio);
  }

  /* ------------------------------------------------------------------------
     4. Interactive Capability Showcase (PixCake-Style Proof Stage)
     ------------------------------------------------------------------------ */
  const showcaseTabs = document.querySelectorAll('.showcase-tab');
  const showcaseMediaWrap = document.getElementById('showcase-media-wrap');
  const showcaseImg = document.getElementById('showcase-img');
  const showcaseCaption = document.getElementById('showcase-caption');

  const SHOWCASE_DATA = {
    skin: {
      src: './assets/portrait-studio.jpg',
      alt: '商业棚拍人像中性灰精修效果预览',
      capZh: '高频纹理层 86% 保留 · 商业中性灰双曲线匀肤',
      capEn: '86% micro-pore layer preserved · Neutral-gray frequency retouch',
    },
    raw: {
      src: './assets/portrait-backlit.jpg',
      alt: '逆光外景 RAW 线性转档与 3D 语义 LUT AI 追色预览',
      capZh: '16-bit ProPhoto 线性高光滚降 · 肤色保护 3D AI 追色',
      capEn: '16-bit ProPhoto highlight roll-off · Skin-protected 3D LUT match',
    },
    idphoto: {
      src: './assets/portrait-idphoto.jpg',
      alt: '300 DPI 专业证件照与净色换底实时预览',
      capZh: '瞳孔智能对齐 · 边缘去污染净色换底与 6 寸自动排版',
      capEn: 'Smart pupil framing · Decontaminated backdrop & 6-inch print sheet',
    },
    safety: {
      src: './assets/portrait-child.jpg',
      alt: '幼童柔护模式自然人像与雀斑保护效果',
      capZh: '幼童安全模式锁定液化形变 · PathGuard 严格禁止覆盖原片',
      capEn: 'Child-safe liquify lock · PathGuard read-only original protection',
    },
  };

  let activeShowcaseKey = 'skin';

  const setShowcaseMode = (key) => {
    const item = SHOWCASE_DATA[key];
    if (!item || !showcaseMediaWrap) return;
    activeShowcaseKey = key;

    showcaseTabs.forEach((tab) => {
      const active = tab.dataset.showcase === key;
      tab.classList.toggle('is-active', active);
      tab.setAttribute('aria-selected', String(active));
    });

    showcaseMediaWrap.dataset.mode = key;
    showcaseMediaWrap.classList.remove('is-raw-hold');
    delete showcaseMediaWrap.dataset.grade;
    delete showcaseMediaWrap.dataset.bg;

    if (key === 'raw') {
      const activeGrade = document.querySelector('.showcase-ctrl[data-ctrl="raw"] .pill-action.is-active');
      showcaseMediaWrap.dataset.grade = activeGrade?.dataset.grade || 'warm';
    } else if (key === 'idphoto') {
      const activeBg = document.querySelector('.showcase-ctrl[data-ctrl="idphoto"] .swatch-btn.is-active');
      showcaseMediaWrap.dataset.bg = activeBg?.dataset.bg || 'blue';
    }

    if (showcaseImg) {
      showcaseImg.src = item.src;
      showcaseImg.alt = item.alt;
    }
    if (showcaseCaption) {
      showcaseCaption.textContent = currentLang === 'en' ? item.capEn : item.capZh;
    }

    document.querySelectorAll('.showcase-ctrl').forEach((ctrl) => {
      ctrl.classList.toggle('is-active', ctrl.dataset.ctrl === key);
    });
  };

  showcaseTabs.forEach((tab) => {
    tab.addEventListener('click', () => setShowcaseMode(tab.dataset.showcase || 'skin'));
  });

  // Hold to view RAW original in Skin Showcase
  const btnRawHold = document.getElementById('btn-showcase-raw-hold');
  if (btnRawHold && showcaseMediaWrap) {
    const setRawHold = (holding) => {
      showcaseMediaWrap.classList.toggle('is-raw-hold', holding);
      btnRawHold.classList.toggle('is-active', holding);
    };
    btnRawHold.addEventListener('pointerdown', () => setRawHold(true));
    btnRawHold.addEventListener('pointerup', () => setRawHold(false));
    btnRawHold.addEventListener('pointerleave', () => setRawHold(false));
    btnRawHold.addEventListener('pointercancel', () => setRawHold(false));
    btnRawHold.addEventListener('keydown', (e) => {
      if (e.key === ' ' || e.key === 'Enter') {
        e.preventDefault();
        setRawHold(!showcaseMediaWrap.classList.contains('is-raw-hold'));
      }
    });
  }

  // AI Color Grade Swatches
  document.querySelectorAll('.showcase-ctrl[data-ctrl="raw"] .pill-action').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.showcase-ctrl[data-ctrl="raw"] .pill-action').forEach((b) => {
        b.classList.toggle('is-active', b === btn);
      });
      if (showcaseMediaWrap) showcaseMediaWrap.dataset.grade = btn.dataset.grade || 'warm';
    });
  });

  // ID Photo Backdrop Swatches
  document.querySelectorAll('.showcase-ctrl[data-ctrl="idphoto"] .swatch-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.showcase-ctrl[data-ctrl="idphoto"] .swatch-btn').forEach((b) => {
        b.classList.toggle('is-active', b === btn);
      });
      if (showcaseMediaWrap) showcaseMediaWrap.dataset.bg = btn.dataset.bg || 'blue';
    });
  });

  /* ------------------------------------------------------------------------
     5. Usage Console Tabs & One-Click Copy
     ------------------------------------------------------------------------ */
  const consoleTabs = document.querySelectorAll('#workflow .console-tab');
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

      document.querySelectorAll('#workflow .console-panel').forEach((panel) => {
        panel.classList.toggle('is-active', panel.id === `panel-${target}`);
      });

      if (consoleCopyBtn) {
        consoleCopyBtn.hidden = !COPY_TARGETS[target];
        consoleCopyBtn.classList.remove('is-copied');
        const label = consoleCopyBtn.querySelector('span');
        if (label) {
          label.textContent =
            currentLang === 'en'
              ? target === 'mcp' ? 'Copy JSON' : 'Copy CLI'
              : target === 'mcp' ? '复制配置' : '复制命令';
        }
      }
    });
  });

  consoleCopyBtn?.addEventListener('click', async () => {
    const codeEl = document.getElementById(COPY_TARGETS[activeTabKey]);
    if (!codeEl) return;
    await copyText(codeEl.textContent || '');
    consoleCopyBtn.classList.add('is-copied');
    const label = consoleCopyBtn.querySelector('span');
    if (label) label.textContent = currentLang === 'en' ? 'Copied' : '已复制';
    setTimeout(() => {
      consoleCopyBtn.classList.remove('is-copied');
      if (label) {
        label.textContent =
          currentLang === 'en'
            ? activeTabKey === 'mcp' ? 'Copy JSON' : 'Copy CLI'
            : activeTabKey === 'mcp' ? '复制配置' : '复制命令';
      }
    }, 1800);
  });

  /* ------------------------------------------------------------------------
     6. Visual Preset Plaza & PC1 Share Code Workbench
     ------------------------------------------------------------------------ */
  const PARAM_LABELS = {
    skin_smoothing: '水润磨皮',
    skin_whitening: '皮肤美白',
    skin_tone_unify: '肤色统一',
    preserve_texture: '毛孔保留',
    blemish_removal: '祛痘祛印',
    under_eye_cleanup: '泪沟提亮',
    eye_bag_removal: '祛黑眼圈',
    nasolabial_fold: '祛法令纹',
    fine_wrinkle_removal: '眼周细纹',
    shine_removal: '祛油光',
    dodge_burn: '五官立体',
    warmth_shift: '肤色冷暖',
    jaw_slim: '收下颌',
  };

  const CATEGORY_COVER_MAP = {
    商业精修: './assets/portrait-studio.jpg',
    原生自然: './assets/portrait-studio.jpg',
    影棚氛围: './assets/portrait-backlit.jpg',
    儿童安全: './assets/portrait-child.jpg',
  };

  const OFFICIAL_PRESETS = [
    {
      id: 'official-commercial',
      name: '商业旗舰 · Commercial',
      category: '商业精修',
      source: 'official',
      author: 'Portrait Craft',
      cover: './assets/portrait-studio.jpg',
      coverFilter: 'brightness(1.05) contrast(1.06) saturate(1.04)',
      description: '商业级中性灰匀肤、全身肤色统一与自然颌线微调，保留 95% 毛孔肌理，适合高定棚拍与商业客片。',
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
      cover: './assets/portrait-studio.jpg',
      coverFilter: 'brightness(0.98) contrast(1.1) saturate(0.92) sepia(0.05)',
      description: '克制的时尚杂志级棚拍方案，重点柔化眼周细纹与控油提亮，突出电影级立体骨相。',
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
      cover: './assets/portrait-idphoto.jpg',
      coverFilter: 'brightness(1.07) contrast(1.03) saturate(0.96) hue-rotate(4deg)',
      description: '清透冷白肤调配干净背景层次，适合室内冷调写真、证件照及高端职场形象照。',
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
      cover: './assets/portrait-backlit.jpg',
      coverFilter: 'brightness(1.01) contrast(1.01) saturate(0.96)',
      description: '完整保留原生皮肤肌理与面部特征，仅轻度祛痘祛油光，适合纪实人像与清透日常客片。',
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
      cover: './assets/portrait-backlit.jpg',
      coverFilter: 'brightness(1.05) contrast(1.04) saturate(1.12) sepia(0.09)',
      description: '针对外景逆光与落日时分调校，柔和滚降高光并提亮面部暗影，赋予肤色温润通透光泽。',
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
      cover: './assets/portrait-child.jpg',
      coverFilter: 'brightness(1.03) contrast(1.02) saturate(1.02)',
      description: '儿童专属柔护方案：自动锁定液化形变并严控磨皮上限，真实守护童年雀斑与灵动神态。',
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

  // UTF-8 Base64URL encode / decode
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

  const buildRecipeBundleJson = (item) => {
    const recipe = {
      version: 1,
      preset: item.preset || 'commercial_portrait',
      strength_overrides: item.strengths || {},
    };
    if (item.adjustments) recipe.adjustments = item.adjustments;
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

  const parsePresetInput = (rawInput) => {
    const trimmed = String(rawInput || '').trim();
    if (!trimmed) throw new Error('请输入分享码（PC1-…）、分享链接或 JSON 配方。');

    let token = null;
    if (/^https?:\/\//i.test(trimmed)) {
      try {
        const u = new URL(trimmed);
        const qp = u.searchParams.get('preset');
        if (qp && qp.startsWith('PC1-')) token = qp.trim();
      } catch {
        // fallback to regex match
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
        throw new Error('分享码格式无效或版本不受支持，请确认来源为 Portrait Craft。');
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

    const jsonMatch = trimmed.match(/\{[\s\S]*\}/);
    if (!jsonMatch) throw new Error('未识别到有效的 PC1- 分享码或 JSON 配方，请重新粘贴。');

    const parsed = JSON.parse(jsonMatch[0]);
    if (parsed && parsed.kind === 'portrait-craft.preset-library' && Array.isArray(parsed.presets) && parsed.presets.length > 0) {
      const first = parsed.presets[0];
      const rec = first.recipe || {};
      const strObj = rec.strength_overrides && typeof rec.strength_overrides === 'object'
        ? rec.strength_overrides
        : rec.strengths && typeof rec.strengths === 'object'
          ? rec.strengths
          : {};
      return {
        name: String(first.name || '导入预设').slice(0, 48),
        category: String(first.category || '商业精修').slice(0, 24),
        description: '从 Portrait Craft 预设库 JSON 解析。',
        preset: String(rec.preset || 'commercial_portrait'),
        strengths: strObj,
        adjustments: rec.adjustments && typeof rec.adjustments === 'object' ? rec.adjustments : undefined,
      };
    }

    const singleStrengths = parsed && parsed.strength_overrides && typeof parsed.strength_overrides === 'object'
      ? parsed.strength_overrides
      : parsed && parsed.strengths && typeof parsed.strengths === 'object'
        ? parsed.strengths
        : null;
    if (parsed && (typeof parsed.preset === 'string' || singleStrengths)) {
      return {
        name: String(parsed.name || parsed.display_name || '自定义配方').slice(0, 48),
        category: String(parsed.category || '商业精修').slice(0, 24),
        description: String(parsed.description || '从 Portrait Craft 单条配方 JSON 解析。'),
        preset: String(parsed.preset || 'commercial_portrait'),
        strengths: singleStrengths || {},
        adjustments: parsed.adjustments && typeof parsed.adjustments === 'object' ? parsed.adjustments : undefined,
      };
    }
    throw new Error('JSON 缺少 preset 或 strengths 字段，请确认文件导出自 Portrait Craft。');
  };

  let allPresets = [...OFFICIAL_PRESETS];
  let activePlazaFilter = 'all';
  let currentDecodedPreset = null;
  let currentEncodedCode = '';

  const getTopStrengthEntries = (strengths, limit = 3) => {
    if (!strengths || typeof strengths !== 'object') return [];
    const priority = [
      'preserve_texture',
      'skin_smoothing',
      'skin_whitening',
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
        barsEl.innerHTML = '<span style="font-size:12px;color:var(--ink-muted)">使用基准预设默认强度参数</span>';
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
        <div class="surface-panel plaza-empty">
          当前分类暂无社区投稿预设。点击右上角「投稿我的预设」，分享你的第一套商业人像配方。
        </div>
      `;
      return;
    }

    grid.innerHTML = filtered
      .map((item) => {
        const isCommunity = item.source === 'community';
        const badgeText = isCommunity ? `社区 · @${item.author}` : '官方旗舰';
        const coverSrc = item.previewImage || item.cover || CATEGORY_COVER_MAP[item.category] || './assets/portrait-studio.jpg';
        const filterStyle = item.coverFilter ? ` style="filter:${escapeHtml(item.coverFilter)}"` : '';

        const meters = getTopStrengthEntries(item.strengths, 3)
          .map(([k, v]) => {
            const label = PARAM_LABELS[k] || k;
            const valStr = k === 'preserve_texture' ? `${Math.round(v * 100)}%` : v.toFixed(2);
            return `<div class="preset-meter"><span>${escapeHtml(label)}</span><strong>${escapeHtml(valStr)}</strong></div>`;
          })
          .join('');

        const categoryBadge = item.issueUrl
          ? `<a href="${escapeHtml(item.issueUrl)}" target="_blank" rel="noopener noreferrer" class="preset-category-tag">#${escapeHtml(String(item.issueNumber || ''))} · ${escapeHtml(item.category)}</a>`
          : `<span class="preset-category-tag">${escapeHtml(item.category)}</span>`;

        return `
          <article class="preset-card" data-preset-id="${escapeHtml(item.id)}">
            <div class="preset-card-media">
              <img src="${escapeHtml(coverSrc)}" alt="${escapeHtml(item.name)} 调色风格预览" width="1152" height="864" loading="lazy"${filterStyle} />
              <div class="preset-media-badges">
                <span class="preset-source-badge${isCommunity ? ' preset-source-badge--community' : ''}">${escapeHtml(badgeText)}</span>
                ${categoryBadge}
              </div>
            </div>
            <div class="preset-card-body">
              <h3>${escapeHtml(item.name)}</h3>
              <p class="preset-card-desc">${escapeHtml(item.description)}</p>
              <div class="preset-meter-list">${meters}</div>
              <div class="preset-card-actions">
                <button type="button" class="card-action-btn card-action-btn--accent" data-action="copy-code" data-id="${escapeHtml(item.id)}">复制分享码</button>
                <button type="button" class="card-action-btn" data-action="download-json" data-id="${escapeHtml(item.id)}">下载 .json</button>
              </div>
            </div>
          </article>
        `;
      })
      .join('');
  };

  const presetGridEl = document.getElementById('preset-grid');
  presetGridEl?.addEventListener('click', (e) => {
    const btn = e.target.closest('button[data-action]');
    if (btn) {
      const item = allPresets.find((p) => p.id === btn.dataset.id);
      if (!item) return;
      const code = encodeShareCode(item);
      if (btn.dataset.action === 'copy-code') {
        copyText(code, `已复制「${item.name}」分享码`);
        renderDecodedPreview(item, true);
      } else if (btn.dataset.action === 'download-json') {
        downloadPresetJson(item);
        renderDecodedPreview(item, true);
      }
      return;
    }

    const card = e.target.closest('.preset-card');
    if (card && !e.target.closest('a')) {
      const item = allPresets.find((p) => p.id === card.dataset.presetId);
      if (item) {
        renderDecodedPreview(item, true);
        showToast(`已在下方工作台载入「${item.name}」详细参数`);
      }
    }
  });

  document.querySelectorAll('.plaza-filter-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      activePlazaFilter = btn.dataset.plazaFilter || 'all';
      document.querySelectorAll('.plaza-filter-btn').forEach((b) => {
        b.classList.toggle('is-active', b === btn);
      });
      renderPresetGrid();
    });
  });

  // Workbench tabs (Decode vs Encode)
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

  document.getElementById('btn-decode-run')?.addEventListener('click', () => runDecode(decodeInput?.value || ''));
  document.getElementById('btn-decode-sample')?.addEventListener('click', () => {
    const sampleCode = encodeShareCode(OFFICIAL_PRESETS[0]);
    if (decodeInput) decodeInput.value = sampleCode;
    runDecode(sampleCode);
  });
  document.getElementById('btn-decoded-download')?.addEventListener('click', () => {
    if (currentDecodedPreset) downloadPresetJson(currentDecodedPreset);
  });
  document.getElementById('btn-decoded-copy-code')?.addEventListener('click', () => {
    if (currentDecodedPreset) copyText(encodeShareCode(currentDecodedPreset), '已复制分享码');
  });
  document.getElementById('btn-decoded-copy-url')?.addEventListener('click', () => {
    if (currentDecodedPreset) copyText(buildShareUrl(encodeShareCode(currentDecodedPreset)), '已复制分享链接');
  });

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
      if (sizeEl) sizeEl.textContent = `PC1 · ${code.length} chars`;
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
      showToast('分享码已生成，可复制或投稿到 GitHub 广场');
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
      if (!Array.isArray(issues)) throw new Error('Invalid response');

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
          // Ignore non-preset issues
        }
      }

      allPresets = [...communityItems, ...OFFICIAL_PRESETS];
      renderPresetGrid();

      if (statusEl) {
        statusEl.textContent =
          communityItems.length > 0
            ? `已同步 ${communityItems.length} 套社区投稿 · 共 ${allPresets.length} 套预设`
            : `已加载 ${OFFICIAL_PRESETS.length} 套官方旗舰预设`;
      }
    } catch {
      if (statusEl) statusEl.textContent = `已加载 ${OFFICIAL_PRESETS.length} 套官方旗舰预设`;
    }
  };

  renderPresetGrid();
  renderDecodedPreview(OFFICIAL_PRESETS[0], false);
  syncCommunityPresets();

  const urlPresetParam = new URLSearchParams(window.location.search).get('preset');
  if (urlPresetParam) {
    if (decodeInput) decodeInput.value = urlPresetParam;
    try {
      const decoded = parsePresetInput(urlPresetParam);
      renderDecodedPreview(decoded, true);
      setTimeout(() => {
        document.getElementById('share-workbench')?.scrollIntoView({ behavior: 'smooth', block: 'center' });
      }, 320);
    } catch {
      if (decodeError) decodeError.textContent = '链接中的预设分享码无效，请检查是否完整复制。';
    }
  }

  /* ------------------------------------------------------------------------
     7. Changelog Filter, Collapse Toggle & Live GitHub Releases Sync
     ------------------------------------------------------------------------ */
  const clFilterBtns = document.querySelectorAll('.cl-filter-btn');
  const timelineEl = document.getElementById('changelog-timeline');
  const btnChangelogToggle = document.getElementById('btn-changelog-toggle');
  let activeClFilter = 'all';

  const applyChangelogFilter = (filter) => {
    activeClFilter = filter;
    const isFiltered = filter !== 'all';
    if (timelineEl && isFiltered) {
      timelineEl.classList.add('is-expanded');
    }
    document.querySelectorAll('#changelog-timeline .release-entry').forEach((entry) => {
      const cat = entry.dataset.category || 'release';
      const show = filter === 'all' || cat === filter;
      entry.classList.toggle('is-hidden', !show);
    });
  };

  clFilterBtns.forEach((btn) => {
    btn.addEventListener('click', () => {
      const filter = btn.dataset.filter || 'all';
      clFilterBtns.forEach((b) => b.classList.toggle('is-active', b === btn));
      applyChangelogFilter(filter);
    });
  });

  btnChangelogToggle?.addEventListener('click', () => {
    if (!timelineEl) return;
    const expanded = timelineEl.classList.toggle('is-expanded');
    btnChangelogToggle.setAttribute('aria-expanded', String(expanded));
    btnChangelogToggle.textContent =
      currentLang === 'en'
        ? expanded ? 'Collapse earlier milestones' : 'Show earlier milestones'
        : expanded ? '收起更早里程碑' : '展开更早里程碑';
  });

  const formatBytes = (bytes) => {
    if (!bytes || bytes <= 0) return '';
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  };

  const formatDate = (iso) => (iso ? iso.slice(0, 10) : '');

  const parseReleaseBullets = (body) => {
    if (!body) return ['完整更新说明请查看 GitHub Release 页面。'];
    const cleaned = body
      .split(/\r?\n/)
      .map((l) => l.trim())
      .filter((l) => l && !/^#{1,4}\s/.test(l) && !/^\*\*Full Changelog\*\*/i.test(l) && !/^Full Changelog:/i.test(l))
      .map((l) =>
        l
          .replace(/^[-*•]\s+/, '')
          .replace(/\*\*(.*?)\*\*/g, '$1')
          .replace(/\s+by\s+@[\w-]+\s+in\s+https?:\/\/\S+/gi, '')
          .replace(/https?:\/\/github\.com\/\S+/gi, '')
          .trim()
      )
      .filter((l) => l.length > 4)
      .slice(0, 5);
    return cleaned.length > 0 ? cleaned : ['性能优化与稳定性改进，详情见 GitHub Release 页面。'];
  };

  const updateMobileDownloadLabels = () => {
    const apkText = document.getElementById('dl-btn-apk-text');
    const mobilePill = document.getElementById('dl-mobile-version-pill');
    if (apkText) {
      const base = currentLang === 'en' ? 'Download Android .apk' : '下载 Android .apk';
      apkText.textContent = syncedApkSizeText ? `${base} (${syncedApkSizeText})` : base;
    }
    if (mobilePill) {
      mobilePill.textContent =
        currentLang === 'en' ? `${syncedApkTag} · Signed APK` : `${syncedApkTag} · 已签名 APK`;
    }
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
        const dlStat = document.getElementById('stat-downloads');
        if (dlStat) dlStat.textContent = '0';
        if (syncStatus) syncStatus.textContent = '已加载内置里程碑记录';
        return;
      }

      const totalDownloads = releases.reduce((sum, rel) => {
        const list = Array.isArray(rel.assets) ? rel.assets : [];
        return sum + list.reduce((s, a) => s + (typeof a.download_count === 'number' ? a.download_count : 0), 0);
      }, 0);
      const dlStat = document.getElementById('stat-downloads');
      if (dlStat) dlStat.textContent = formatNumber(totalDownloads);

      const latest = releases.find((r) => !r.draft) || releases[0];
      const tag = latest.tag_name || 'v0.2.2';
      const pubDate = formatDate(latest.published_at);
      const assets = Array.isArray(latest.assets) ? latest.assets : [];

      const msiAsset = assets.find((a) => /\.msi$/i.test(a.name));
      const exeAsset = assets.find((a) => /\.exe$/i.test(a.name));
      const shaAsset = assets.find((a) => /sha256/i.test(a.name));
      const apkRelease =
        releases.find((r) => !r.draft && Array.isArray(r.assets) && r.assets.some((a) => /\.apk$/i.test(a.name))) ||
        latest;
      const apkCandidates = (Array.isArray(apkRelease.assets) ? apkRelease.assets : []).filter((a) =>
        /\.apk$/i.test(a.name)
      );
      const apkAsset = apkCandidates.find((a) => /_\d+\.\d+/i.test(a.name)) || apkCandidates[0];

      const versionPill = document.getElementById('dl-version-pill');
      if (versionPill) {
        versionPill.textContent = currentLang === 'en' ? `${tag} · Offline Build` : `${tag} · 独立离线版`;
      }

      const heroVersionText = document.getElementById('hero-version-text');
      if (heroVersionText) {
        heroVersionText.textContent =
          currentLang === 'en'
            ? `${tag} Released · Native Sony USB Tethering & Local Heavy AI Engine`
            : `${tag} 现已发布 · 支持 Sony USB 联机取景与本地重型 AI 引擎`;
      }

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

      const apkBtn = document.getElementById('dl-btn-apk');
      if (apkBtn) {
        apkBtn.href = apkAsset ? apkAsset.browser_download_url : LATEST_APK_FALLBACK_URL;
      }
      if (apkAsset) {
        syncedApkSizeText = formatBytes(apkAsset.size);
        syncedApkTag = apkRelease.tag_name || tag;
        updateMobileDownloadLabels();
      }

      // Only prepend truly newer GitHub releases not yet in our curated timeline
      if (timelineEl) {
        const existingVersions = new Set(
          Array.from(timelineEl.querySelectorAll('.release-version')).map((el) =>
            (el.textContent || '').trim().toLowerCase()
          )
        );
        const newReleases = releases.filter(
          (r) => !r.draft && !existingVersions.has((r.tag_name || '').trim().toLowerCase())
        );

        if (newReleases.length > 0) {
          timelineEl.querySelectorAll('.release-entry--latest').forEach((el) => {
            el.classList.remove('release-entry--latest');
          });

          newReleases.reverse().forEach((rel, idx) => {
            const isNewest = idx === newReleases.length - 1;
            const article = document.createElement('article');
            article.className = `surface-panel release-entry${isNewest ? ' release-entry--latest' : ''}`;
            article.dataset.category = 'release';

            const bullets = parseReleaseBullets(rel.body);
            const notesHtml = bullets.map((item) => `<li>${escapeHtml(item)}</li>`).join('');

            article.innerHTML = `
              <div class="release-head">
                <span class="release-version" translate="no">${escapeHtml(rel.tag_name || '')}</span>
                ${isNewest ? '<span class="release-tag release-tag--highlight">最新正式版</span>' : '<span class="release-tag">GitHub Release</span>'}
                <time class="release-date" datetime="${escapeHtml(formatDate(rel.published_at))}">${escapeHtml(formatDate(rel.published_at))}</time>
              </div>
              <h3 class="release-title">${escapeHtml(rel.name || rel.tag_name || '新版本发布')}</h3>
              <ul class="release-notes">${notesHtml}</ul>
            `;
            timelineEl.prepend(article);
          });
          applyChangelogFilter(activeClFilter);
        }
      }

      if (syncStatus) syncStatus.textContent = `已同步 GitHub Releases · 最新 ${tag}`;
    } catch {
      if (syncStatus) syncStatus.textContent = '已加载最新里程碑 · 前往 GitHub Releases 获取完整包';
    }
  };

  const syncRepoStats = async () => {
    try {
      const res = await fetch(REPO_API, {
        headers: { Accept: 'application/vnd.github+json' },
      });
      if (!res.ok) return;
      const repo = await res.json();
      if (typeof repo.stargazers_count === 'number') {
        const formatted = repo.stargazers_count > 0 ? formatNumber(repo.stargazers_count) : 'GitHub';
        const statText = repo.stargazers_count > 0 ? formatNumber(repo.stargazers_count) : 'Open';
        const navStar = document.getElementById('nav-star-count');
        const statStars = document.getElementById('stat-stars');
        if (navStar) navStar.textContent = formatted;
        if (statStars) statStars.textContent = statText;
      }
    } catch {
      // keep defaults
    }
  };

  syncGitHubReleases();
  syncRepoStats();

  // Optional Analytics & Copy APK Direct Link
  const trackEvent = (name, props = {}) => {
    try {
      if (typeof window.umami?.track === 'function') window.umami.track(name, props);
      if (typeof window.plausible === 'function') window.plausible(name, { props });
      if (typeof window.gtag === 'function') window.gtag('event', name, props);
    } catch {
      // non-blocking
    }
  };

  document.getElementById('dl-btn-msi')?.addEventListener('click', () => trackEvent('download_click', { asset: 'msi' }));
  document.getElementById('dl-btn-exe')?.addEventListener('click', () => trackEvent('download_click', { asset: 'exe' }));
  document.getElementById('dl-btn-apk')?.addEventListener('click', () => trackEvent('download_click', { asset: 'apk' }));
  document.getElementById('dl-copy-apk-link')?.addEventListener('click', () => {
    const apkBtn = document.getElementById('dl-btn-apk');
    const url = apkBtn?.getAttribute('href') || LATEST_APK_FALLBACK_URL;
    copyText(
      url,
      currentLang === 'en' ? 'Copied Android APK direct link' : '已复制 Android APK 下载直链'
    );
  });

  /* ------------------------------------------------------------------------
     8. Progressive Scroll Reveal (Content visible by default; animates below fold)
     ------------------------------------------------------------------------ */
  const prefersReduced = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
  const revealEls = document.querySelectorAll('.reveal');
  if (!prefersReduced && 'IntersectionObserver' in window && revealEls.length > 0) {
    const revealObserver = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            entry.target.classList.remove('is-pending');
            entry.target.classList.add('is-visible');
            revealObserver.unobserve(entry.target);
          }
        });
      },
      { threshold: 0.08, rootMargin: '0px 0px -24px 0px' }
    );

    const vh = window.innerHeight || 900;
    revealEls.forEach((el) => {
      if (el.getBoundingClientRect().top > vh * 0.95) {
        el.classList.add('is-pending');
        revealObserver.observe(el);
      }
    });
  }

  /* ------------------------------------------------------------------------
     9. Bilingual ZH / EN Engine
     ------------------------------------------------------------------------ */
  const I18N_EN = {
    skip_main: 'Skip to main content',
    nav_features: 'Retouch Engine',
    nav_workflow: 'Tethering',
    nav_presets: 'Presets',
    nav_idspecs: 'ID Specs',
    nav_download: 'Download',
    nav_cta: 'Free Download',
    hero_release_pill: 'v0.2.2 Released · Native Sony USB Tethering & Local Heavy AI Engine',
    hero_title: 'Local AI Commercial Retouching<br />Keep Every Real Skin Pore',
    hero_subtitle:
      'A 100% offline portrait darkroom built for photographers and studios. Ships with built-in 16-bit LibRaw decoding, neutral-gray skin sculpting, 3D AI color matching, and wired camera tethering—originals never leave your device.',
    hero_cta_dl: 'Download for Windows',
    hero_cta_mobile: 'Android App & QR',
    hero_trust_note:
      'Open Source (Apache 2.0) · Zero Subscriptions · 100% Offline Non-Destructive · Windows 10/11 & Android 9+',
    tool_loupe: '200% Pore Loupe',
    compare_raw: 'RAW Original',
    scene_studio: 'Studio Glamour',
    scene_backlit: 'Backlit Warm',
    scene_idphoto: 'ID & Corporate',
    scene_child: 'Child Safe',
    insp_preset_title: 'Darkroom Preset',
    insp_reset: 'Reset',
    mood_commercial: 'Commercial',
    mood_natural: 'Natural',
    mood_cool: 'Cool Glow',
    insp_sliders_title: 'Live Optics',
    insp_sliders_hint: 'Drag to preview',
    sl_luma: 'Skin Clarity & Lift',
    sl_contrast: 'Facial Sculpt Depth',
    sl_warmth: 'Skin Tone Warmth',
    tel_pores_label: 'Micro-Pore Retention',
    tel_eye_label: 'Optical Catchlight',
    insp_footnote:
      'Web preview simulates optical filters. The desktop engine computes 4-band frequency skin & 3D landmarks in 16-bit linear space.',
    eng_title: 'Built for Authentic Texture & Commercial Delivery',
    eng_desc:
      'Say goodbye to plastic smoothing and cloud privacy risks. Portrait Craft fuses optical color science with local AI inference for pixel-level control from culling to layered PSD handoff.',
    cap_skin_t: 'Neutral-Gray Skin & Background-Locked Body Sculpt',
    cap_skin_d:
      '4-band frequency separation removes blemishes, eye bags, and folds while sparing true moles and 85%+ natural pores—paired with zero-distortion 3D body reshaping.',
    cap_skin_m: 'Neutral-Gray · 3-Way Blemish Control · 4-Layer Catchlights · Locked Warp',
    cap_raw_t: '16-bit LibRaw Decoding & 3D Semantic AI Color Match',
    cap_raw_d:
      'Reads Sony, Canon, Nikon, and Fujifilm RAW files natively at 60fps via WebGL2; matches reference grades with skin-ellipsoid protection and exports standard .cube LUTs.',
    cap_raw_m: 'ARW / CR3 / NEF / RAF / DNG · 3D LUT Transfer · WebGL2 60fps',
    cap_id_t: '300 DPI ID Photo Suite & Clean Backdrop Swap',
    cap_id_d:
      '8 built-in passport, visa, and corporate specs with automatic pupil alignment, decontaminated hair edges, and maximum-yield 6-inch (4R) print sheets.',
    cap_id_m: 'Smart Pupil Framing · Decontaminated Cutout · 4R Print Sheet',
    cap_safe_t: 'Child-Safe Guard & Zero-Overwrite Original Protection',
    cap_safe_d:
      'PathGuard physically blocks writing back to source folders; child_safe presets lock reshaping and cap smoothing to protect authentic freckles and expressions.',
    cap_safe_m: 'PathGuard Read-Only · child_safe Lock · 100% Local Offline',
    sc_hold_raw: 'Hold for Original',
    sc_grade_warm: 'Sunset Amber',
    sc_grade_film: 'Clean Film',
    sc_grade_ed: 'Cool Editorial',
    bg_blue: 'Studio Blue',
    bg_white: 'Pure White',
    bg_red: 'ID Red',
    bg_gray: 'Pro Gray',
    sc_safe_badge: 'Liquify Locked · Smoothing Cap 0.35',
    wf_title: 'From Wired Field Tethering to Studio Batch Delivery',
    wf_desc:
      'Desktop and Android share one non-destructive darkroom architecture: monitor and transfer shots over USB on location, then tap your home GPU over encrypted P2P.',
    eco_win_t: 'Desktop Workstation · AI Culling & Batch Sync',
    eco_win_d:
      'Unifies library culling, 60fps darkroom editing, and batch export: AI burst grouping with 100% eye-sharpness compare, 5-category batch sync, session skin consistency, and layered PSD export.',
    eco_win_h1: 'AI burst grouping & 100% eye-sharpness loupe',
    eco_win_h2: 'Session-wide exposure & multi-person skin tone matching',
    eco_win_h3: 'Manual frequency separation brushes & 17-model local ONNX hub',
    eco_win_h4: 'PhotoCraft layered PSD handoff & client review share links',
    eco_mob_t: 'Field Camera Monitor & Remote Home GPU P2P',
    eco_mob_d:
      'Connect Sony cameras over a single USB-C OTG cable for native PTP live view, focus peaking, and shoot-and-transfer. Away from home? Punch straight through NAT via iroh QUIC P2P to retouch on your home GPU.',
    teth_n1_t: 'Camera USB OTG',
    teth_n1_d: 'Sony PTP / UVC live view & auto-transfer',
    teth_n2_t: 'One-Hand Darkroom',
    teth_n2_d: 'Offline RAW decoding & WebGL2 grading',
    teth_n3_t: 'QUIC P2P Home GPU',
    teth_n3_d: 'Zero public IP · Full desktop AI power',
    eco_mob_cta: 'Get Android Tether App',
    eco_mob_doc: 'View USB & P2P Setup Guide →',
    st1_tag: 'Import & Cull',
    st1_t: 'Drop Folder · Pick Best Frames Fast',
    st1_d: 'Import RAW/JPEG/HEIC or watch tether folders; use P, X, and 1–5 shortcuts to lock keepers in seconds.',
    st2_tag: 'Retouch & Grade',
    st2_t: 'Start with Presets · Inspect at 200%',
    st2_d: 'Apply commercial or child-safe recipes, hold \\ to compare originals, and zoom to 200% for pore-level fidelity.',
    st3_tag: 'Sync & Deliver',
    st3_t: 'Consistent Batch · Wide-Gamut Export',
    st3_d: 'Sync parameters across shoots with unified skin tones and batch export JPG, 16-bit TIFF, PSD, or 300 DPI ID sheets.',
    tab_shortcuts: 'Shortcuts',
    tab_cli: 'CLI Batch',
    tab_mcp: 'MCP Agent',
    sc_k1: 'Hold to view original',
    sc_k2: 'Pan canvas',
    sc_k3: 'Keep / Reject / Clear',
    sc_k4: 'Star rating / Color tag',
    sc_k5: 'Previous / Next photo',
    sc_k6: 'Reset slider to preset',
    cli_note: 'Automate high-volume commercial culling, retouching, and AI color matching from source:',
    mcp_note: 'Connect Claude Desktop, Cursor, or Antigravity to drive culling and batch retouching in natural language:',
    plaza_title: 'Commercial Preset Gallery & Share Codes',
    plaza_desc:
      'Curated studio recipes plus automatic sync from GitHub issues tagged <code translate="no">preset-share</code>. Exchange exact recipes across workstations via <code translate="no">PC1-</code> codes or <code translate="no">.json</code> files.',
    pf_all: 'All Presets',
    pf_comm: 'Community',
    pf_com: 'Commercial',
    pf_nat: 'Natural',
    pf_stu: 'Studio Mood',
    pf_chi: 'Child Safe',
    pf_submit: 'Submit Preset',
    wb_decode: 'Decode Share Code',
    wb_encode: 'Create Code & Submit',
    wb_compat: 'Portrait Craft v1 recipe format',
    wb_decode_lbl: 'Paste PC1-… share code, share URL, or exported JSON',
    wb_btn_parse: 'Parse Preset',
    wb_btn_sample: 'Load Sample Code',
    wb_dl_json: 'Download .json',
    wb_copy_code: 'Copy Code',
    wb_copy_url: 'Copy Link',
    wb_name: 'Preset Name',
    wb_cat: 'Category',
    wb_desc: 'Usage Notes (Optional)',
    wb_json: 'Paste exported .json recipe',
    wb_pick_file: 'Choose .json File',
    wb_btn_gen: 'Generate Code',
    wb_out_title: 'Generated Share Code & Submission',
    wb_out_desc: 'Share codes store lightweight parameters only—never personal photos.',
    wb_submit_gh: 'Submit to GitHub Plaza',
    idspecs_title: '8 Built-in 300 DPI ID Photo & Print Specs',
    idspecs_desc:
      'Smart pupil alignment, auto-leveling, decontaminated backdrop replacement, and maximum-yield 6-inch (4R · 1800×1200 px) print sheets with exterior cut guides.',
    th_spec: 'Specification',
    th_mm: 'Physical Size (mm)',
    th_px: '300 DPI Pixels',
    th_yield: '6-inch (4R) Yield',
    th_backdrop: 'Backdrops',
    th_scene: 'Typical Usage',
    dl_title: 'Download Portrait Craft',
    dl_desc:
      'Standalone offline installers bundle the local AI engine, LibRaw RAW decoder, and portrait models—zero environment setup with built-in update checks.',
    dl_win_title: 'Windows Desktop Workstation',
    dl_win_desc:
      'Bundles the native Tauri 2 desktop app and local AI engine with built-in RAW decoding, on-demand ONNX acceleration, and 4-hour throttled update checks.',
    stat_downloads_label: 'Downloads',
    stat_license_label: 'License',
    dl_android_title: 'Android Mobile & Field Monitor',
    dl_android_desc:
      'Precision single-hand darkroom with native Sony USB PTP / UVC live monitoring, shoot-and-transfer, offline RAW editing, and encrypted QUIC P2P home GPU tunneling.',
    dl_qr_caption: 'Scan for latest .apk',
    dl_btn_apk: 'Download Android .apk',
    dl_copy_apk: 'Copy Direct APK Link',
    dl_qr_tip: 'Scan with your camera or browser (in WeChat, tap ··· → Open in Browser).',
    dl_mobile_meta: 'arm64-v8a · V2/V3 Signed · In-App Auto Update',
    dl_mobile_guide: 'Mobile P2P & Camera Tether Guide',
    dev_title: 'Developers & Self-Hosted Builds',
    dev_specs: 'Apache 2.0 · Python 3.12 · React 18 · Rust (Tauri 2) · Optional BYO Google Cloud GPU compute',
    dev_repo: 'GitHub Repo',
    dev_docs: 'Architecture Docs',
    cl_title: 'Release Changelog',
    cl_desc: 'Continuous improvements across local AI perception, camera tethering stability, and darkroom precision.',
    cf_all: 'All',
    cf_rel: 'Releases',
    cf_ret: 'Retouch Engine',
    cf_dr: 'Darkroom & Tether',
    cl_show_more: 'Show earlier milestones',
    faq_title: 'Frequently Asked Questions',
    faq_desc: 'Quick answers on offline privacy, hardware specs, RAW formats, SmartScreen, and preset share codes.',
    faq_q1: 'Are my photos uploaded to the cloud? Can I connect my own Google Cloud GPU?',
    faq_a1:
      'By default, Portrait Craft runs <strong>100% locally offline</strong>—originals never leave your machine. For massive batches or thin laptops, deploy the open-source container to <strong>your own Google Cloud GPU (Cloud Run L4 / Compute Engine)</strong> and enter your private endpoint and token so photos remain strictly inside your own project.',
    faq_q2: 'Can it run without a discrete GPU? What specs are recommended?',
    faq_a2:
      'Yes. The engineered retouching pipeline, LibRaw RAW decoder, MediaPipe FaceMesh, and 60fps WebGL2 darkroom run smoothly on integrated graphics and modern CPUs (16 GB RAM recommended). For optional heavy ONNX restoration/super-res models, an 8 GB+ NVIDIA GPU or private cloud GPU node is recommended.',
    faq_q3: 'Which camera RAW formats are supported? Do I need darktable?',
    faq_a3:
      'No external darktable or PhotoCraft installation is needed. Built-in <code translate="no">rawpy</code> (LibRaw) decodes 16-bit linear ProPhoto RAW directly from Sony <code translate="no">.arw</code>, Canon <code translate="no">.cr2/.cr3</code>, Nikon <code translate="no">.nef</code>, Fujifilm <code translate="no">.raf</code>, Leica/Adobe <code translate="no">.dng</code>, Olympus <code translate="no">.orf</code>, Panasonic <code translate="no">.rw2</code>, plus HEIC and 16-bit TIFF/PNG.',
    faq_q4: 'Why does Windows SmartScreen warn on first install?',
    faq_a4:
      'Community open-source installers are not signed with a paid commercial EV certificate. Click "More info" → "Run anyway" to install, and verify integrity anytime against <code translate="no">SHA256SUMS.txt</code> published by GitHub Actions.',
    faq_q5: 'How do I import PC1 share codes into the desktop app?',
    faq_a5:
      'Two quick options: 1) In Edit → My Presets, click "Share Code Import" and paste any PC1-… code or URL; 2) Download the .json recipe file here and click "Import" inside the desktop app.',
    footer_copy: 'Apache License 2.0 · 100% Local Offline Commercial Portrait & Tethering Studio',
    ft_repo: 'GitHub',
    ft_rel: 'Releases',
    ft_submit: 'Submit Preset',
    ft_docs: 'Docs',
    ft_lic: 'License',
  };

  const I18N_ZH = {};
  document.querySelectorAll('[data-i18n]').forEach((el) => {
    I18N_ZH[el.dataset.i18n] = el.textContent;
  });
  document.querySelectorAll('[data-i18n-html]').forEach((el) => {
    I18N_ZH[el.dataset.i18nHtml] = el.innerHTML;
  });

  const langToggleBtn = document.getElementById('lang-toggle');

  const applyLanguage = (lang) => {
    currentLang = lang === 'en' ? 'en' : 'zh';
    document.documentElement.lang = currentLang === 'en' ? 'en' : 'zh-CN';
    const dict = currentLang === 'en' ? I18N_EN : I18N_ZH;

    document.querySelectorAll('[data-i18n]').forEach((el) => {
      const key = el.dataset.i18n;
      if (key && dict[key] !== undefined) el.textContent = dict[key];
    });
    document.querySelectorAll('[data-i18n-html]').forEach((el) => {
      const key = el.dataset.i18nHtml;
      if (key && dict[key] !== undefined) el.innerHTML = dict[key];
    });

    // Re-sync dynamic UI labels
    applyPresetMood(activePresetKey, SCENES[activeSceneKey]);
    setShowcaseMode(activeShowcaseKey);
    updateMobileDownloadLabels();

    if (langToggleBtn) {
      langToggleBtn.textContent = currentLang === 'en' ? '中' : 'EN';
      langToggleBtn.setAttribute('aria-label', currentLang === 'en' ? '切换到简体中文' : 'Switch to English');
    }
    try {
      localStorage.setItem('pc-site-lang', currentLang);
    } catch {
      // ignore storage errors
    }
  };

  langToggleBtn?.addEventListener('click', () => {
    applyLanguage(currentLang === 'zh' ? 'en' : 'zh');
    showToast(currentLang === 'en' ? 'Switched to English' : '已切换为简体中文');
  });

  try {
    const savedLang = localStorage.getItem('pc-site-lang');
    if (savedLang === 'en') applyLanguage('en');
  } catch {
    // ignore storage errors
  }
})();

/* ==========================================================================
   Portrait Craft — Visual-First Interactions & Live GitHub Sync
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
     1. Toast & Clipboard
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
     2. Navigation Scroll State, Scroll-Spy & Mobile Drawer
     ------------------------------------------------------------------------ */
  const header = document.getElementById('site-header');
  const mobileToggle = document.getElementById('nav-mobile-toggle');
  const navLinks = document.getElementById('nav-links');

  const updateHeaderScroll = () => {
    if (!header) return;
    header.classList.toggle('is-scrolled', window.scrollY > 18);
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
    navLinks.querySelectorAll('a').forEach((link) => link.addEventListener('click', closeNav));
    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape' && navLinks.classList.contains('is-open')) {
        closeNav();
        mobileToggle.focus();
      }
    });
  }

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
     3. Hero Darkroom Stage (Split Compare + Live Sliders + 200% Pore Loupe)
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
      luma: 72,
      contrast: 52,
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
    const lumaVal = Number(sliderLuma?.value ?? 54);
    const contVal = Number(sliderContrast?.value ?? 52);
    const warmVal = Number(sliderWarmth?.value ?? -4);

    const brightness = (0.92 + (lumaVal / 100) * 0.19).toFixed(3);
    const contrast = (0.93 + (contVal / 100) * 0.2).toFixed(3);
    const saturate = (0.98 + (contVal - 50) * 0.0018 - Math.abs(warmVal) * 0.0015).toFixed(3);
    const sepia = warmVal > 0 ? (warmVal * 0.0026).toFixed(3) : '0';
    const hue = (warmVal * -0.1).toFixed(1);

    currentAfterFilter = `brightness(${brightness}) contrast(${contrast}) saturate(${saturate}) sepia(${sepia}) hue-rotate(${hue}deg)`;
    if (compareImgAfter) compareImgAfter.style.filter = currentAfterFilter;

    const lumaSigned = lumaVal - 38;
    const contSigned = contVal - 40;
    if (valLuma) valLuma.textContent = lumaSigned > 0 ? `+${lumaSigned}` : String(lumaSigned);
    if (valContrast) valContrast.textContent = contSigned > 0 ? `+${contSigned}` : String(contSigned);
    if (valWarmth) valWarmth.textContent = warmVal > 0 ? `+${warmVal}` : String(warmVal);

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
    if (afterLabel) afterLabel.textContent = currentLang === 'en' ? meta.labelEn : meta.labelZh;
    if (telCatchlight) telCatchlight.textContent = currentLang === 'en' ? meta.catchlightEn : meta.catchlightZh;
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
      setSplit(((clientX - rect.left) / rect.width) * 100);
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

      const isRawSide = (x / rect.width) * 100 < splitPercent;
      loupeLens.style.backgroundImage = `url("${compareImgAfter.currentSrc || compareImgAfter.src}")`;
      loupeLens.style.backgroundSize = `${renderW * zoom}px ${renderH * zoom}px`;
      loupeLens.style.backgroundPosition = `${-((x - offsetX) * zoom - loupeSize / 2)}px ${-((y - offsetY) * zoom - loupeSize / 2)}px`;
      loupeLens.style.filter = isRawSide ? RAW_FILTER : currentAfterFilter;
      if (loupeReadout) loupeReadout.textContent = isRawSide ? '200% · RAW' : '200% · PORES';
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
      if (isDragging) updateFromClientX(e.clientX);
    });
    compareStage.addEventListener('pointerleave', () => opticalLoupe?.classList.remove('is-visible'));
    const stopDragging = () => { isDragging = false; };
    compareStage.addEventListener('pointerup', stopDragging);
    compareStage.addEventListener('pointercancel', stopDragging);

    compareStage.addEventListener('keydown', (e) => {
      if (e.key === 'ArrowLeft') { e.preventDefault(); setSplit(splitPercent - 4); }
      else if (e.key === 'ArrowRight') { e.preventDefault(); setSplit(splitPercent + 4); }
    });

    btnLoupeToggle?.addEventListener('click', () => {
      loupeActive = !loupeActive;
      btnLoupeToggle.classList.toggle('is-active', loupeActive);
      btnLoupeToggle.setAttribute('aria-pressed', String(loupeActive));
      compareStage.classList.toggle('loupe-enabled', loupeActive);
      if (!loupeActive) {
        opticalLoupe?.classList.remove('is-visible');
      } else {
        showToast(currentLang === 'en' ? 'Hover portrait to inspect 200% pores' : '移至人像面部即可 200% 检视毛孔细节');
      }
    });

    [sliderLuma, sliderContrast, sliderWarmth].forEach((sl) => sl?.addEventListener('input', buildAfterFilter));
    btnInspectorReset?.addEventListener('click', () => {
      applyPresetMood(activePresetKey);
      showToast(currentLang === 'en' ? 'Reset to preset baseline' : '已复位至预设基准');
    });

    document.querySelectorAll('.mood-btn').forEach((btn) => {
      btn.addEventListener('click', () => applyPresetMood(btn.dataset.preset || 'commercial'));
    });

    document.querySelectorAll('.film-thumb').forEach((btn) => {
      btn.addEventListener('click', () => {
        const sceneKey = btn.dataset.scene;
        const scene = SCENES[sceneKey];
        if (!scene) return;
        activeSceneKey = sceneKey;
        document.querySelectorAll('.film-thumb').forEach((b) => b.classList.toggle('is-active', b === btn));
        if (compareImgBefore) compareImgBefore.src = scene.src;
        if (compareImgAfter) compareImgAfter.src = scene.src;
        if (darkroomFilename) darkroomFilename.textContent = scene.filename;
        applyPresetMood(scene.defaultPreset, scene);
      });
    });

    applyPresetMood('commercial', SCENES.studio);
  }

  /* ------------------------------------------------------------------------
     4. Full-Width Cinema Showcase (Skin / RAW Grade / ID Swap / Safety)
     ------------------------------------------------------------------------ */
  const showcaseTabs = document.querySelectorAll('.showcase-pill');
  const showcaseMediaWrap = document.getElementById('showcase-media-wrap');
  const showcaseImg = document.getElementById('showcase-img');
  const showcaseHeading = document.getElementById('showcase-heading');
  const showcaseCaption = document.getElementById('showcase-caption');

  const SHOWCASE_DATA = {
    skin: {
      src: './assets/portrait-studio.jpg',
      alt: '商业棚拍人像中性灰精修效果预览',
      titleZh: '商业级中性灰磨皮与全身美型',
      titleEn: 'Neutral-Gray Skin & Locked Body Sculpt',
      capZh: '四频纹理分离留住 85%+ 原生毛孔，独立祛痘留痣，支持背景不变形的 3D 骨骼美型。',
      capEn: '4-band frequency separation preserves 85%+ pores while removing blemishes & sculpting posture.',
    },
    raw: {
      src: './assets/portrait-backlit.jpg',
      alt: '逆光外景 RAW 线性转档与 3D AI 追色预览',
      titleZh: '16-bit 极速 RAW 转档与 3D AI 追色',
      titleEn: '16-bit LibRaw Decoding & 3D AI Color Match',
      capZh: '直读索尼、佳能、尼康、富士原片，支持带肤色保护的参考样片追色与 .cube LUT 导出。',
      capEn: 'Native ARW/CR3/NEF/RAF decoding at 60fps with skin-protected 3D LUT color transfer.',
    },
    idphoto: {
      src: './assets/portrait-idphoto.jpg',
      alt: '300 DPI 专业证件照与净色换底实时预览',
      titleZh: '300 DPI 专业证件照与净色换底',
      titleEn: '300 DPI ID Photo Suite & Clean Backdrop Swap',
      capZh: '内置 8 种国标与签证尺寸，瞳孔智能对齐、发丝去污染换底，一键 6 寸相纸排版。',
      capEn: '8 passport & corporate specs with smart pupil alignment and 6-inch print sheet export.',
    },
    safety: {
      src: './assets/portrait-child.jpg',
      alt: '幼童柔护模式自然人像与雀斑保护效果',
      titleZh: '幼童柔护与非破坏原片安全锁',
      titleEn: 'Child-Safe Guard & Zero-Overwrite Architecture',
      capZh: '幼童模式自动锁定形变并严控磨皮上限；PathGuard 物理禁止覆盖源目录原片。',
      capEn: 'child_safe locks liquify and preserves freckles; PathGuard strictly protects source files.',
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
    if (showcaseHeading) showcaseHeading.textContent = currentLang === 'en' ? item.titleEn : item.titleZh;
    if (showcaseCaption) showcaseCaption.textContent = currentLang === 'en' ? item.capEn : item.capZh;

    document.querySelectorAll('.showcase-ctrl').forEach((ctrl) => {
      ctrl.classList.toggle('is-active', ctrl.dataset.ctrl === key);
    });
  };

  showcaseTabs.forEach((tab) => tab.addEventListener('click', () => setShowcaseMode(tab.dataset.showcase || 'skin')));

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

  document.querySelectorAll('.showcase-ctrl[data-ctrl="raw"] .pill-action').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.showcase-ctrl[data-ctrl="raw"] .pill-action').forEach((b) => b.classList.toggle('is-active', b === btn));
      if (showcaseMediaWrap) showcaseMediaWrap.dataset.grade = btn.dataset.grade || 'warm';
    });
  });

  document.querySelectorAll('.showcase-ctrl[data-ctrl="idphoto"] .swatch-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.showcase-ctrl[data-ctrl="idphoto"] .swatch-btn').forEach((b) => b.classList.toggle('is-active', b === btn));
      if (showcaseMediaWrap) showcaseMediaWrap.dataset.bg = btn.dataset.bg || 'blue';
    });
  });

  /* ------------------------------------------------------------------------
     5. Power-User Console Tabs & Copy
     ------------------------------------------------------------------------ */
  const consoleTabs = document.querySelectorAll('#workflow .console-tab');
  const consoleCopyBtn = document.getElementById('console-copy-btn');
  let activeTabKey = 'desktop';
  const COPY_TARGETS = { cli: 'code-cli', mcp: 'code-mcp' };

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
        if (label) label.textContent = currentLang === 'en' ? (target === 'mcp' ? 'Copy JSON' : 'Copy CLI') : (target === 'mcp' ? '复制配置' : '复制命令');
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
      if (label) label.textContent = currentLang === 'en' ? (activeTabKey === 'mcp' ? 'Copy JSON' : 'Copy CLI') : (activeTabKey === 'mcp' ? '复制配置' : '复制命令');
    }, 1800);
  });

  /* ------------------------------------------------------------------------
     6. Visual Preset Lookbook & PC1 Share Code Workbench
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
      coverFilter: 'brightness(1.04) contrast(1.05) saturate(1.02)',
      metaTag: '毛孔保留 95% · 商业棚拍',
      preset: 'commercial_portrait',
      strengths: { skin_smoothing: 0.36, skin_whitening: 0.74, skin_tone_unify: 0.84, preserve_texture: 0.95, blemish_removal: 0.6, jaw_slim: 0.46, allow_liquify: false, allow_face_reshape: true },
    },
    {
      id: 'official-studio',
      name: '影棚高定 · Studio',
      category: '商业精修',
      source: 'official',
      author: 'Portrait Craft',
      cover: './assets/portrait-studio.jpg',
      coverFilter: 'brightness(0.98) contrast(1.1) saturate(0.9) sepia(0.05)',
      metaTag: '毛孔保留 97% · 杂志骨相',
      preset: 'studio_portrait',
      strengths: { skin_smoothing: 0.14, skin_whitening: 0.46, skin_tone_unify: 0.58, preserve_texture: 0.97, blemish_removal: 0.36, jaw_slim: 0.18, allow_liquify: false, allow_face_reshape: true },
    },
    {
      id: 'official-cool-glow',
      name: '清透冷白 · Cool Glow',
      category: '影棚氛围',
      source: 'official',
      author: 'Portrait Craft',
      cover: './assets/portrait-idphoto.jpg',
      coverFilter: 'brightness(1.06) contrast(1.03) saturate(0.95) hue-rotate(4deg)',
      metaTag: '毛孔保留 92% · 证件形象',
      preset: 'cool_glow_portrait',
      strengths: { skin_smoothing: 0.28, skin_whitening: 0.68, skin_tone_unify: 0.72, preserve_texture: 0.92, blemish_removal: 0.55, warmth_shift: -0.08, allow_liquify: false, allow_face_reshape: false },
    },
    {
      id: 'official-natural',
      name: '原生质感 · Natural',
      category: '原生自然',
      source: 'official',
      author: 'Portrait Craft',
      cover: './assets/portrait-backlit.jpg',
      coverFilter: 'brightness(1.01) contrast(1.01) saturate(0.96)',
      metaTag: '毛孔保留 94% · 纪实自然',
      preset: 'natural_portrait',
      strengths: { skin_smoothing: 0.2, preserve_texture: 0.94, blemish_removal: 0.48, under_eye_cleanup: 0.24, shine_removal: 0.3, allow_liquify: false, allow_face_reshape: false },
    },
    {
      id: 'official-backlit',
      name: '暖阳逆光 · Backlit Warm',
      category: '影棚氛围',
      source: 'official',
      author: 'Portrait Craft',
      cover: './assets/portrait-backlit.jpg',
      coverFilter: 'brightness(1.05) contrast(1.04) saturate(1.12) sepia(0.09)',
      metaTag: '毛孔保留 94% · 落日外景',
      preset: 'backlit_warm',
      strengths: { skin_smoothing: 0.26, preserve_texture: 0.94, blemish_removal: 0.5, dodge_burn: 0.46, warmth_shift: 0.18, allow_liquify: false, allow_face_reshape: false },
    },
    {
      id: 'official-child-safe',
      name: '幼童柔护 · Child Safe',
      category: '儿童安全',
      source: 'official',
      author: 'Portrait Craft',
      cover: './assets/portrait-child.jpg',
      coverFilter: 'brightness(1.03) contrast(1.02) saturate(1.02)',
      metaTag: '毛孔保留 96% · 液化锁定',
      preset: 'child_safe',
      strengths: { skin_smoothing: 0.18, preserve_texture: 0.96, blemish_removal: 0.35, dodge_burn: 0.18, allow_liquify: false, allow_face_reshape: false },
    },
  ];

  const utf8ToBase64Url = (str) => {
    const bytes = new TextEncoder().encode(str);
    let binary = '';
    bytes.forEach((b) => { binary += String.fromCharCode(b); });
    return btoa(binary).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
  };

  const base64UrlToUtf8 = (b64url) => {
    let b64 = b64url.replace(/-/g, '+').replace(/_/g, '/');
    while (b64.length % 4) b64 += '=';
    const binary = atob(b64);
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i += 1) bytes[i] = binary.charCodeAt(i);
    return new TextDecoder().decode(bytes);
  };

  const encodeShareCode = (item) => {
    const compact = {
      v: 1,
      n: String(item.name || '未命名预设').slice(0, 48),
      c: String(item.category || '商业精修').slice(0, 24),
      d: String(item.description || item.metaTag || '').slice(0, 140),
      p: String(item.preset || 'commercial_portrait'),
      s: item.strengths && typeof item.strengths === 'object' ? item.strengths : {},
    };
    if (item.adjustments && typeof item.adjustments === 'object') compact.a = item.adjustments;
    return `PC1-${utf8ToBase64Url(JSON.stringify(compact))}`;
  };

  const buildRecipeBundleJson = (item) => {
    const recipe = { version: 1, preset: item.preset || 'commercial_portrait', strength_overrides: item.strengths || {} };
    if (item.adjustments) recipe.adjustments = item.adjustments;
    return JSON.stringify(
      { kind: 'portrait-craft.preset-library', version: 1, includes_local_masks: false, presets: [{ name: item.name || 'Imported Preset', category: item.category || '商业精修', favorite: false, recipe }] },
      null,
      2
    );
  };

  const downloadPresetJson = (item) => {
    const blob = new Blob([buildRecipeBundleJson(item)], { type: 'application/json;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const safeName = (item.name || 'portrait-craft-preset').replace(/[\\/:*?"<>|\s]+/g, '-').replace(/-+/g, '-').replace(/^-|-$/g, '').toLowerCase();
    const a = document.createElement('a');
    a.href = url;
    a.download = `${safeName || 'preset'}.portrait-craft.json`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
    showToast(`已下载「${item.name}」.json 配方`);
  };

  const buildShareUrl = (code) => `${window.location.origin}${window.location.pathname}?preset=${encodeURIComponent(code)}#presets`;

  const parsePresetInput = (rawInput) => {
    const trimmed = String(rawInput || '').trim();
    if (!trimmed) throw new Error('请输入分享码（PC1-…）、分享链接或 JSON 配方。');

    let token = null;
    if (/^https?:\/\//i.test(trimmed)) {
      try {
        const qp = new URL(trimmed).searchParams.get('preset');
        if (qp && qp.startsWith('PC1-')) token = qp.trim();
      } catch { /* fallthrough */ }
    }
    if (!token) {
      const m = trimmed.match(/PC1-[A-Za-z0-9_-]{12,}/);
      if (m) token = m[0];
    }
    if (token) {
      const data = JSON.parse(base64UrlToUtf8(token.slice(4)));
      if (!data || data.v !== 1 || typeof data.p !== 'string') throw new Error('分享码格式无效或版本不受支持。');
      return {
        name: String(data.n || '分享预设').slice(0, 48),
        category: String(data.c || '商业精修').slice(0, 24),
        preset: data.p,
        strengths: data.s && typeof data.s === 'object' ? data.s : {},
        adjustments: data.a && typeof data.a === 'object' ? data.a : undefined,
      };
    }

    const jsonMatch = trimmed.match(/\{[\s\S]*\}/);
    if (!jsonMatch) throw new Error('未识别到有效的 PC1- 分享码或 JSON 配方。');
    const parsed = JSON.parse(jsonMatch[0]);
    if (parsed?.kind === 'portrait-craft.preset-library' && Array.isArray(parsed.presets) && parsed.presets.length > 0) {
      const first = parsed.presets[0];
      const rec = first.recipe || {};
      return {
        name: String(first.name || '导入预设').slice(0, 48),
        category: String(first.category || '商业精修').slice(0, 24),
        preset: String(rec.preset || 'commercial_portrait'),
        strengths: rec.strength_overrides || rec.strengths || {},
        adjustments: rec.adjustments,
      };
    }
    const singleStrengths = parsed?.strength_overrides || parsed?.strengths || null;
    if (parsed && (typeof parsed.preset === 'string' || singleStrengths)) {
      return {
        name: String(parsed.name || parsed.display_name || '自定义配方').slice(0, 48),
        category: String(parsed.category || '商业精修').slice(0, 24),
        preset: String(parsed.preset || 'commercial_portrait'),
        strengths: singleStrengths || {},
        adjustments: parsed.adjustments,
      };
    }
    throw new Error('JSON 缺少 preset 或 strengths 字段。');
  };

  let allPresets = [...OFFICIAL_PRESETS];
  let activePlazaFilter = 'all';
  let currentDecodedPreset = null;
  let currentEncodedCode = '';

  const getTopStrengthEntries = (strengths, limit = 6) => {
    if (!strengths || typeof strengths !== 'object') return [];
    const priority = ['preserve_texture', 'skin_smoothing', 'skin_whitening', 'blemish_removal', 'skin_tone_unify', 'jaw_slim', 'dodge_burn', 'shine_removal', 'warmth_shift'];
    const items = [];
    for (const key of priority) {
      if (typeof strengths[key] === 'number' && strengths[key] !== 0) items.push([key, strengths[key]]);
      if (items.length >= limit) break;
    }
    return items;
  };

  const renderDecodedPreview = (item, highlight = false, openDrawer = false) => {
    currentDecodedPreset = item;
    if (openDrawer) {
      const drawer = document.getElementById('share-workbench-drawer');
      if (drawer) drawer.open = true;
    }
    const box = document.getElementById('decoded-result-box');
    const titleEl = document.getElementById('decoded-title');
    const metaEl = document.getElementById('decoded-meta');
    const barsEl = document.getElementById('decoded-param-bars');
    const actionsEl = document.getElementById('decoded-actions');

    if (titleEl) titleEl.textContent = item.name;
    if (metaEl) metaEl.textContent = `${item.category} · ${item.preset}`;
    if (box) box.classList.toggle('is-highlighted', highlight);

    if (barsEl) {
      const entries = getTopStrengthEntries(item.strengths, 6);
      barsEl.innerHTML = entries
        .map(([key, val]) => {
          const label = PARAM_LABELS[key] || key;
          const pct = Math.min(100, Math.max(4, Math.round(Math.abs(val) * 100)));
          const formatted = key === 'preserve_texture' ? `${Math.round(val * 100)}%` : val.toFixed(2);
          return `<div class="param-bar-item"><div class="param-bar-top"><span>${escapeHtml(label)}</span><strong>${escapeHtml(formatted)}</strong></div><div class="param-bar-track"><div class="param-bar-fill" style="width:${pct}%"></div></div></div>`;
        })
        .join('');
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
      grid.innerHTML = `<div class="surface-panel plaza-empty">当前分类暂无社区投稿，点击右上角「投稿预设」成为第一位分享者。</div>`;
      return;
    }

    grid.innerHTML = filtered
      .map((item) => {
        const isCommunity = item.source === 'community';
        const badgeText = isCommunity ? `@${item.author}` : item.category;
        const coverSrc = item.previewImage || item.cover || CATEGORY_COVER_MAP[item.category] || './assets/portrait-studio.jpg';
        const filterStyle = item.coverFilter ? ` style="filter:${escapeHtml(item.coverFilter)}"` : '';
        const metaLine = item.metaTag || `基准 ${item.preset}`;

        return `
          <article class="preset-card" data-preset-id="${escapeHtml(item.id)}">
            <div class="preset-card-media">
              <img src="${escapeHtml(coverSrc)}" alt="${escapeHtml(item.name)} 调色预览" width="1152" height="864" loading="lazy"${filterStyle} />
              <div class="preset-media-top">
                <span class="preset-source-badge${isCommunity ? ' preset-source-badge--community' : ''}">${escapeHtml(badgeText)}</span>
              </div>
              <div class="preset-media-caption">
                <h3>${escapeHtml(item.name)}</h3>
                <span>${escapeHtml(metaLine)}</span>
              </div>
            </div>
            <div class="preset-card-footer">
              <button type="button" class="card-action-btn card-action-btn--accent" data-action="copy-code" data-id="${escapeHtml(item.id)}">复制分享码</button>
              <button type="button" class="card-action-btn" data-action="download-json" data-id="${escapeHtml(item.id)}">下载 .json</button>
            </div>
          </article>
        `;
      })
      .join('');
  };

  document.getElementById('preset-grid')?.addEventListener('click', (e) => {
    const btn = e.target.closest('button[data-action]');
    if (btn) {
      const item = allPresets.find((p) => p.id === btn.dataset.id);
      if (!item) return;
      if (btn.dataset.action === 'copy-code') {
        copyText(encodeShareCode(item), `已复制「${item.name}」分享码`);
        renderDecodedPreview(item, true, false);
      } else if (btn.dataset.action === 'download-json') {
        downloadPresetJson(item);
      }
      return;
    }
    const card = e.target.closest('.preset-card');
    if (card) {
      const item = allPresets.find((p) => p.id === card.dataset.presetId);
      if (item) {
        renderDecodedPreview(item, true, true);
        showToast(`已展开「${item.name}」完整配方参数`);
      }
    }
  });

  document.querySelectorAll('.plaza-filter-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      activePlazaFilter = btn.dataset.plazaFilter || 'all';
      document.querySelectorAll('.plaza-filter-btn').forEach((b) => b.classList.toggle('is-active', b === btn));
      renderPresetGrid();
    });
  });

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
      renderDecodedPreview(item, true, true);
      showToast(`已解析「${item.name}」`);
    } catch (err) {
      if (decodeError) decodeError.textContent = err instanceof Error ? err.message : '解析失败';
    }
  };

  document.getElementById('btn-decode-run')?.addEventListener('click', () => runDecode(decodeInput?.value || ''));
  document.getElementById('btn-decode-sample')?.addEventListener('click', () => {
    const sample = encodeShareCode(OFFICIAL_PRESETS[0]);
    if (decodeInput) decodeInput.value = sample;
    runDecode(sample);
  });
  document.getElementById('btn-decoded-download')?.addEventListener('click', () => currentDecodedPreset && downloadPresetJson(currentDecodedPreset));
  document.getElementById('btn-decoded-copy-code')?.addEventListener('click', () => currentDecodedPreset && copyText(encodeShareCode(currentDecodedPreset), '已复制分享码'));
  document.getElementById('btn-decoded-copy-url')?.addEventListener('click', () => currentDecodedPreset && copyText(buildShareUrl(encodeShareCode(currentDecodedPreset)), '已复制分享链接'));

  const encodeFile = document.getElementById('encode-file');
  const encodeJson = document.getElementById('encode-json');
  const encodeName = document.getElementById('encode-name');
  const encodeCategory = document.getElementById('encode-category');
  const encodeError = document.getElementById('encode-error');

  encodeFile?.addEventListener('change', (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      if (encodeJson && typeof reader.result === 'string') {
        encodeJson.value = reader.result;
        if (encodeName && !encodeName.value.trim()) encodeName.value = file.name.replace(/\.portrait-craft\.json$|\.json$/i, '');
      }
    };
    reader.readAsText(file);
  });

  document.getElementById('btn-encode-run')?.addEventListener('click', () => {
    if (encodeError) encodeError.textContent = '';
    try {
      const parsed = parsePresetInput(encodeJson?.value || '');
      const finalPreset = { ...parsed, name: (encodeName?.value || '').trim() || parsed.name, category: encodeCategory?.value || parsed.category || '商业精修' };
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
        const params = new URLSearchParams({ template: 'preset-share.yml', labels: 'preset-share', title: `[预设] ${finalPreset.name}`, preset_name: finalPreset.name, category: finalPreset.category, payload: code });
        submitBtn.href = `${NEW_PRESET_ISSUE_BASE}?${params.toString()}`;
      }
      showToast('分享码已生成');
    } catch (err) {
      if (encodeError) encodeError.textContent = err instanceof Error ? err.message : '生成失败';
    }
  });

  document.getElementById('btn-encoded-copy-code')?.addEventListener('click', () => currentEncodedCode && copyText(currentEncodedCode, '已复制分享码'));
  document.getElementById('btn-encoded-copy-url')?.addEventListener('click', () => currentEncodedCode && copyText(buildShareUrl(currentEncodedCode), '已复制分享链接'));

  const parseIssueField = (body, heading) => {
    const escaped = heading.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    const match = body.match(new RegExp(`###\\s*${escaped}\\s*\\r?\\n+([\\s\\S]*?)(?=\\r?\\n###\\s|$)`, 'i'));
    if (!match) return '';
    const val = match[1].trim();
    return val === '_No response_' ? '' : val;
  };

  const extractSafeImageUrl = (text) => {
    if (!text) return '';
    return text.match(/!\[[^\]]*\]\((https:\/\/[^)\s]+)\)/i)?.[1] || text.match(/src=["'](https:\/\/[^"'\s]+)["']/i)?.[1] || '';
  };

  const syncCommunityPresets = async () => {
    const statusEl = document.getElementById('plaza-sync-status');
    try {
      const res = await fetch(PRESET_ISSUES_API, { headers: { Accept: 'application/vnd.github+json' } });
      if (!res.ok) return;
      const issues = await res.json();
      if (!Array.isArray(issues)) return;
      const communityItems = [];
      for (const issue of issues) {
        if (issue.pull_request) continue;
        const body = String(issue.body || '');
        try {
          const decoded = parsePresetInput(parseIssueField(body, '分享码 (PC1-...) 或配方 JSON') || body);
          communityItems.push({
            id: `gh-issue-${issue.number}`,
            name: parseIssueField(body, '预设名称') || String(issue.title || '').replace(/^\[预设\]\s*/, '') || decoded.name,
            category: parseIssueField(body, '风格分类') || decoded.category || '商业精修',
            metaTag: `社区投稿 · #${issue.number}`,
            preset: decoded.preset,
            strengths: decoded.strengths,
            adjustments: decoded.adjustments,
            source: 'community',
            author: issue.user?.login || 'community',
            previewImage: extractSafeImageUrl(parseIssueField(body, '效果对比样张（可选）') || body),
          });
        } catch { /* skip */ }
      }
      allPresets = [...communityItems, ...OFFICIAL_PRESETS];
      renderPresetGrid();
      if (statusEl && communityItems.length > 0) statusEl.textContent = `已同步 ${communityItems.length} 套社区投稿`;
    } catch { /* silent */ }
  };

  renderPresetGrid();
  renderDecodedPreview(OFFICIAL_PRESETS[0], false, false);
  syncCommunityPresets();

  const urlPresetParam = new URLSearchParams(window.location.search).get('preset');
  if (urlPresetParam) {
    if (decodeInput) decodeInput.value = urlPresetParam;
    try {
      renderDecodedPreview(parsePresetInput(urlPresetParam), true, true);
      setTimeout(() => document.getElementById('share-workbench-drawer')?.scrollIntoView({ behavior: 'smooth', block: 'center' }), 300);
    } catch {
      if (decodeError) decodeError.textContent = '链接中的预设分享码无效。';
    }
  }

  /* ------------------------------------------------------------------------
     7. Live GitHub Releases & Repo Stats Sync
     ------------------------------------------------------------------------ */
  const formatBytes = (bytes) => (bytes && bytes > 0 ? `${(bytes / (1024 * 1024)).toFixed(1)} MB` : '');

  const updateMobileDownloadLabels = () => {
    const apkText = document.getElementById('dl-btn-apk-text');
    const mobilePill = document.getElementById('dl-mobile-version-pill');
    if (apkText) {
      const base = currentLang === 'en' ? 'Download Android .apk' : '下载 Android .apk';
      apkText.textContent = syncedApkSizeText ? `${base} (${syncedApkSizeText})` : base;
    }
    if (mobilePill) {
      mobilePill.textContent = currentLang === 'en' ? `${syncedApkTag} · Signed APK` : `${syncedApkTag} · 已签名 APK`;
    }
  };

  const syncGitHubReleases = async () => {
    try {
      const res = await fetch(RELEASES_API, { headers: { Accept: 'application/vnd.github+json' } });
      if (!res.ok) return;
      const releases = await res.json();
      if (!Array.isArray(releases) || releases.length === 0) return;

      const totalDownloads = releases.reduce(
        (sum, rel) => sum + (Array.isArray(rel.assets) ? rel.assets.reduce((s, a) => s + (a.download_count || 0), 0) : 0),
        0
      );
      const dlStat = document.getElementById('stat-downloads');
      if (dlStat) dlStat.textContent = formatNumber(totalDownloads);

      const latest = releases.find((r) => !r.draft) || releases[0];
      const tag = latest.tag_name || 'v0.2.2';
      const assets = Array.isArray(latest.assets) ? latest.assets : [];
      const msiAsset = assets.find((a) => /\.msi$/i.test(a.name));
      const exeAsset = assets.find((a) => /\.exe$/i.test(a.name));
      const shaAsset = assets.find((a) => /sha256/i.test(a.name));

      const apkRelease = releases.find((r) => !r.draft && Array.isArray(r.assets) && r.assets.some((a) => /\.apk$/i.test(a.name))) || latest;
      const apkCandidates = (Array.isArray(apkRelease.assets) ? apkRelease.assets : []).filter((a) => /\.apk$/i.test(a.name));
      const apkAsset = apkCandidates.find((a) => /_\d+\.\d+/i.test(a.name)) || apkCandidates[0];

      const heroVer = document.getElementById('hero-version-text');
      if (heroVer) heroVer.textContent = `${tag} · WebGL2 60fps`;

      const versionPill = document.getElementById('dl-version-pill');
      if (versionPill) versionPill.textContent = currentLang === 'en' ? `${tag} · Offline Build` : `${tag} · 独立离线版`;

      const msiBtn = document.getElementById('dl-btn-msi');
      const msiText = document.getElementById('dl-btn-msi-text');
      if (msiBtn && msiAsset) {
        msiBtn.href = msiAsset.browser_download_url;
        if (msiText) msiText.textContent = `下载 .msi (${formatBytes(msiAsset.size)})`;
      } else if (msiBtn && latest.html_url) msiBtn.href = latest.html_url;

      const exeBtn = document.getElementById('dl-btn-exe');
      const exeText = document.getElementById('dl-btn-exe-text');
      if (exeBtn && exeAsset) {
        exeBtn.href = exeAsset.browser_download_url;
        if (exeText) exeText.textContent = `下载 -setup.exe (${formatBytes(exeAsset.size)})`;
      } else if (exeBtn && latest.html_url) exeBtn.href = latest.html_url;

      const shaLink = document.getElementById('dl-sha-link');
      if (shaLink && shaAsset) {
        shaLink.href = shaAsset.browser_download_url;
        shaLink.textContent = `下载 ${shaAsset.name}`;
      }

      const apkBtn = document.getElementById('dl-btn-apk');
      if (apkBtn) apkBtn.href = apkAsset ? apkAsset.browser_download_url : LATEST_APK_FALLBACK_URL;
      if (apkAsset) {
        syncedApkSizeText = formatBytes(apkAsset.size);
        syncedApkTag = apkRelease.tag_name || tag;
        updateMobileDownloadLabels();
      }
    } catch { /* silent fallback */ }
  };

  const syncRepoStats = async () => {
    try {
      const res = await fetch(REPO_API, { headers: { Accept: 'application/vnd.github+json' } });
      if (!res.ok) return;
      const repo = await res.json();
      if (typeof repo.stargazers_count === 'number' && repo.stargazers_count > 0) {
        const navStar = document.getElementById('nav-star-count');
        if (navStar) navStar.textContent = formatNumber(repo.stargazers_count);
      }
    } catch { /* keep GitHub label */ }
  };

  syncGitHubReleases();
  syncRepoStats();

  document.getElementById('dl-copy-apk-link')?.addEventListener('click', () => {
    const url = document.getElementById('dl-btn-apk')?.getAttribute('href') || LATEST_APK_FALLBACK_URL;
    copyText(url, currentLang === 'en' ? 'Copied Android APK link' : '已复制 Android APK 下载直链');
  });

  /* ------------------------------------------------------------------------
     8. Progressive Scroll Reveal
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
     9. Bilingual ZH / EN Toggle
     ------------------------------------------------------------------------ */
  const I18N_EN = {
    skip_main: 'Skip to main content',
    nav_features: 'Retouching',
    nav_workflow: 'Tethering',
    nav_presets: 'Presets',
    nav_download: 'Download',
    nav_cta: 'Download',
    hero_title: 'Local AI Commercial Portrait Darkroom',
    hero_subtitle: '16-bit LibRaw · Neutral-Gray Pore Retouch · Wired Camera Tethering · 100% Offline & Open Source',
    hero_cta_dl: 'Windows Offline',
    hero_cta_mobile: 'Android QR',
    tool_loupe: '200% Pore Loupe',
    compare_raw: 'RAW Original',
    scene_studio: 'Studio Glamour',
    scene_backlit: 'Backlit Warm',
    scene_idphoto: 'ID & Corporate',
    scene_child: 'Child Safe',
    insp_preset_title: 'Look Preset',
    insp_reset: 'Reset',
    mood_commercial: 'Commercial',
    mood_natural: 'Natural',
    mood_cool: 'Cool Glow',
    insp_sliders_title: 'Live Optics',
    sl_luma: 'Skin Clarity',
    sl_contrast: 'Sculpt Depth',
    sl_warmth: 'Tone Warmth',
    tel_pores_label: 'Pore Retention',
    tel_eye_label: 'Catchlight',
    eng_title: 'Pixel-Level Precision, Live Preview',
    cap_skin_short: 'Neutral-Gray Skin',
    cap_raw_short: 'RAW & AI Match',
    cap_id_short: '300 DPI ID Swap',
    cap_safe_short: 'Child-Safe Guard',
    sc_hold_raw: 'Hold for Original',
    sc_grade_warm: 'Sunset Amber',
    sc_grade_film: 'Clean Film',
    sc_grade_ed: 'Cool Editorial',
    bg_blue: 'Studio Blue',
    bg_white: 'Pure White',
    bg_red: 'ID Red',
    bg_gray: 'Pro Gray',
    sc_safe_badge: 'Liquify Locked · PathGuard Read-Only',
    idspecs_drawer_title: 'View 8 Built-in 300 DPI ID Photo & 6-inch Print Specs',
    th_spec: 'Spec',
    th_mm: 'Physical Size',
    th_px: '300 DPI Pixels',
    th_yield: '6-inch (4R) Yield',
    th_backdrop: 'Backdrops',
    wf_title: 'Desktop Darkroom × Mobile Camera Tether',
    wf_desc: 'Live USB view, batch skin consistency, and encrypted QUIC P2P home GPU tunneling.',
    eco_win_t: 'Desktop Retouch Workstation',
    eco_win_d: 'AI burst & 100% eye-focus culling, 60fps darkroom, session skin matching, and 16-bit layered PSD delivery.',
    eco_c1: 'AI Smart Culling',
    eco_c2: 'Frequency Brushes',
    eco_c3: '17-Model ONNX Hub',
    eco_c4: 'Layered PSD',
    eco_mob_t: 'Field Monitor & Remote Home GPU',
    eco_mob_d: 'USB-C OTG native Sony PTP live view & shoot-and-transfer, plus zero-public-IP QUIC P2P home GPU retouching.',
    eco_m1: 'Sony USB PTP',
    eco_m2: 'Offline RAW',
    eco_m3: 'QUIC P2P GPU',
    eco_mob_doc: 'Setup Guide →',
    power_drawer_title: 'Expand Shortcuts, CLI Batch Commands & MCP Agent Config',
    tab_shortcuts: 'Shortcuts',
    tab_cli: 'CLI Batch',
    tab_mcp: 'MCP Agent',
    sc_k1: 'Hold original',
    sc_k2: 'Pan canvas',
    sc_k3: 'Keep / Reject',
    sc_k4: 'Stars / Colors',
    sc_k5: 'Prev / Next',
    sc_k6: 'Reset slider',
    plaza_title: 'Preset Lookbook',
    pf_all: 'All',
    pf_com: 'Commercial',
    pf_stu: 'Studio',
    pf_nat: 'Natural',
    pf_chi: 'Child Safe',
    pf_comm: 'Community',
    pf_submit: 'Submit Preset',
    wb_drawer_title: 'Expand PC1 Share Code Parser, JSON Exporter & Submission Tool',
    wb_decode: 'Decode Code',
    wb_encode: 'Create & Submit',
    wb_decode_lbl: 'Paste PC1-… code, share URL, or .json recipe',
    wb_btn_parse: 'Parse',
    wb_btn_sample: 'Sample',
    wb_dl_json: 'Download .json',
    wb_copy_code: 'Copy Code',
    wb_copy_url: 'Copy Link',
    wb_name: 'Preset Name',
    wb_cat: 'Category',
    wb_json: 'Paste or choose .json recipe',
    wb_pick_file: 'Pick File',
    wb_btn_gen: 'Generate Code',
    wb_out_title: 'Share Code Output',
    wb_submit_gh: 'Submit',
    dl_title: 'Download Free',
    dl_desc: 'Open-source offline installers—zero runtime setup required.',
    dl_win_title: 'Windows Workstation',
    dl_win_desc: 'Bundles local AI engine, LibRaw RAW decoder, 60fps darkroom, and auto-update checks.',
    dl_android_title: 'Android Field Monitor & Darkroom',
    dl_qr_caption: 'Scan for .apk',
    dl_btn_apk: 'Download Android .apk',
    dl_copy_apk: 'Copy Direct Link',
    dl_qr_tip: 'Scan with camera or browser (in WeChat, tap ··· → Open in Browser).',
    dl_mobile_meta: 'V2/V3 Signed · In-App Auto Update',
    dl_mobile_guide: 'Tether & P2P Guide',
    cl_drawer_title: 'Changelog (Latest v0.2.2 · Unified Icons, Heavy AI Perception & Sony USB PTP)',
    faq_drawer_title: 'FAQ: Offline Privacy, GPU Specs, RAW Formats & Windows SmartScreen',
    faq_q1: 'Are photos uploaded to the cloud?',
    faq_a1: '100% local offline by default. Originals never leave your device; optional BYO Google Cloud GPU endpoints are supported.',
    faq_q2: 'Does it work without a discrete GPU?',
    faq_a2: 'Yes. Core retouching, LibRaw RAW, and 60fps preview run smoothly on CPU/iGPU (16 GB RAM recommended); heavy ONNX models benefit from 8 GB+ VRAM.',
    faq_q3: 'Which RAW formats are supported?',
    faq_a3: 'Built-in LibRaw natively reads Sony .ARW, Canon .CR2/.CR3, Nikon .NEF, Fujifilm .RAF, Leica .DNG, HEIC, and 16-bit TIFF.',
    faq_q4: 'Why does Windows SmartScreen warn?',
    faq_a4: 'Community builds lack a paid EV certificate. Click "More info" → "Run anyway" and verify hashes via SHA256SUMS.txt on GitHub Releases.',
    footer_copy: 'Apache License 2.0 · 100% Local Offline Commercial Portrait Workstation',
    ft_repo: 'GitHub',
    ft_rel: 'Releases',
    ft_docs: 'Docs',
    ft_lic: 'License',
  };

  const I18N_ZH = {};
  document.querySelectorAll('[data-i18n]').forEach((el) => { I18N_ZH[el.dataset.i18n] = el.textContent; });

  const langToggleBtn = document.getElementById('lang-toggle');
  const applyLanguage = (lang) => {
    currentLang = lang === 'en' ? 'en' : 'zh';
    document.documentElement.lang = currentLang === 'en' ? 'en' : 'zh-CN';
    const dict = currentLang === 'en' ? I18N_EN : I18N_ZH;
    document.querySelectorAll('[data-i18n]').forEach((el) => {
      const key = el.dataset.i18n;
      if (key && dict[key] !== undefined) el.textContent = dict[key];
    });
    applyPresetMood(activePresetKey, SCENES[activeSceneKey]);
    setShowcaseMode(activeShowcaseKey);
    updateMobileDownloadLabels();
    if (langToggleBtn) {
      langToggleBtn.textContent = currentLang === 'en' ? '中' : 'EN';
      langToggleBtn.setAttribute('aria-label', currentLang === 'en' ? '切换到简体中文' : 'Switch to English');
    }
    try { localStorage.setItem('pc-site-lang', currentLang); } catch { /* ignore */ }
  };

  langToggleBtn?.addEventListener('click', () => {
    applyLanguage(currentLang === 'zh' ? 'en' : 'zh');
    showToast(currentLang === 'en' ? 'Switched to English' : '已切换为简体中文');
  });

  try { if (localStorage.getItem('pc-site-lang') === 'en') applyLanguage('en'); } catch { /* ignore */ }
})();

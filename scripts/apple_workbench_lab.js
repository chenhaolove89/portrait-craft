// Inject only into the isolated lab WebView at document start. No HTTP mocks:
// all catalog, project, download, image and editor requests go to the app engine.
function installWorkbenchLab(trial, exercise) {
  "use strict";
  const {port, key, tier, photos} = trial;
  const base = "http://127.0.0.1:" + port;
  const callbacks = new Map();
  const events = new Map();
  let next = 0;
  const result = {tier, steps: [], snapshots: [], retries: 0, errors: 0};
  window.addEventListener("error", e => { if (e.message) result.errors++; });
  window.addEventListener("unhandledrejection", () => { result.errors++; });
  window.isTauri = true;
  window.__TAURI_INTERNALS__ = {
    metadata: {currentWindow: {label: "main"}, currentWebview: {label: "main"}},
    transformCallback(fn) {
      callbacks.set(++next, fn);
      return next;
    },
    async invoke(cmd, args) {
      switch (cmd) {
        case "get_backend_status":
          return {url: base, port, session_token: key, starting: false,
            launch_mode: "sidecar", sidecar_found: true, reachable: true, managed_running: true};
        case "get_backend_url": return base;
        case "save_editor_workspace":
        case "load_editor_workspace": return null;
        case "take_pending_deep_links": return [];
        case "plugin:event|listen":
          events.set(args.handler, args.event);
          return args.handler;
        case "plugin:event|unlisten": return null;
        case "mobile_tsnet_status":
        case "mobile_p2p_status": return {running: false};
        default: throw new Error("Unavailable in the isolated WebView");
      }
    }
  };
  window.__TAURI_EVENT_PLUGIN_INTERNALS__ = {
    unregisterListener(_event, id) { events.delete(id); callbacks.delete(id); },
  };

  // Associate the displayed fixture URL with the editor's exact request. Keep
  // the body in this trial only. Never copy headers or request URLs into logs.
  const edits = new Map();
  const send = XMLHttpRequest.prototype.send;
  XMLHttpRequest.prototype.send = function(body) {
    if (typeof body === "string" && body.includes('"input_path"')) {
      this.addEventListener("load", () => {
        try {
          const url = new URL(this.responseURL);
          if (url.origin !== base || !/^\/(api\/)?edit\/preview$/.test(url.pathname)) return;
          const payload = JSON.parse(body);
          if (payload.input_path !== photos[0]) return;
          delete payload.input_path;
          const response = JSON.parse(this.responseText);
          const frame = new URL(response.after, base);
          if (frame.origin === base) {
            edits.set(frame.pathname, {payload, size: response.source_size, faces: response.faces});
          }
        } catch { /* Ignore non-preview responses. */ }
      });
    }
    return send.call(this, body);
  };
  const delay = ms => new Promise(resolve => setTimeout(resolve, ms));
  const read = el => (el?.textContent ?? "").replace(/\s+/g, " ").trim();
  const find = sel => document.querySelector(sel);
  const all = sel => Array.from(document.querySelectorAll(sel));
  const label = sel => read(find(sel));
  const check = test => { if (!test) throw Error("unexpected state"); };
  const start = performance.now();
  const time = () => Math.round(performance.now() - start);
  function step(name) {
    result.steps.push({name, ms: time()});
  }
  async function wait(name, get, timeout = 45000) {
    step(name);
    const end = time() + timeout;
    do {
      const value = get();
      if (value) return value;
      await delay(180);
    } while (time() < end);
    throw Error("timeout");
  }
  async function shot(name) {
    await delay(450);
    await window.webkit.messageHandlers.snapshot.postMessage(name);
    result.snapshots.push(name);
  }
  async function click(name, get, double = false) {
    const node = await wait(name, () => {
      const x = get();
      return x && !x.disabled && x.getBoundingClientRect().width > 0 ? x : null;
    });
    node.scrollIntoView({behavior: "instant", block: "center", inline: "nearest"});
    await wait("hit-" + name, () => {
      const r = node.getBoundingClientRect();
      return node.contains(document.elementFromPoint(r.x + r.width / 2, r.y + r.height / 2));
    }, 5000);
    if (double) {
      node.click();
      node.click();
      node.dispatchEvent(new MouseEvent("dblclick", {bubbles: true, detail: 2}));
    } else {
      node.click();
    }
  }
  const code = tier === "pro" ? "T2" : "T4";
  const ready = () => label(".ai-ready-btn").startsWith(code)
      && label("#ai-tab-capabilities .ai-tab-pill") === "14/14";
  const tierButtons = '[aria-label="AI 引擎性能档位"] button';
  const tierButton = () => all(tierButtons).find(b => read(b.querySelector(".ai-tier-pill-code")) === code);
  async function models() {
    check(location.href === "tauri://localhost/" && navigator.platform.startsWith("Mac"));
    await wait("start", () => find(".first-run-model-dialog[open]") || find('[aria-label="AI 模型加速中心"]'), 90000);
    if (tier === "pro") {
      await wait("first", () => find(".first-run-model-dialog[open]"));
      result.first = [label(".first-run-tier-pill"), label(".first-run-hw-gpu"), label(".first-run-backend-pill")];
      await shot("first");
      check(result.first[0].startsWith("T0") && result.first[1].includes("统一内存") && result.first[2] === "Apple Silicon");
      await click("details", () => find(".first-run-footer-left button"));
    } else {
      await click("center", () => find('[aria-label="AI 模型加速中心"]'));
    }
    await wait("hardware", () => label(".ai-gpu-meta").includes("统一内存"));
    result.initial = label(".ai-tier-badge.active");
    check(result.initial.startsWith(tier === "pro" ? "T0" : "T2"));
    await click("settings", () => find("#ai-tab-settings"));
    await wait("profiles", tierButton);
    result.profiles = all(tierButtons).slice(1, 6).map(b => read(b.querySelector(".ai-tier-pill-hint")));
    const quality = () => all('[aria-label="质量与效率"] button').find(b => read(b) === "质量优先");
    if (quality()?.getAttribute("aria-pressed") !== "true") await click("quality", quality);
    await wait("quality-on", () => quality()?.getAttribute("aria-pressed") === "true");
    result.execution = label('.ai-exec-section [aria-pressed="true"] .ai-tier-pill-name');
    check(result.execution === "严格串行");
    await click("choose-" + code, tierButton);
    await wait("chosen", () => tierButton()?.getAttribute("aria-pressed") === "true"
      && label(".ai-tier-badge.active").startsWith(code) && !tierButton()?.disabled);
    await shot("settings");
    await click("capabilities", () => find("#ai-tab-capabilities"));
    const cta = () => find(".ai-hardware-cta button");
    await wait("pack", () => read(cta()).startsWith("一键下载 " + code));
    result.cta = read(cta());
    result.before_pack = label(".ai-readiness-headline");
    check(result.before_pack === (tier === "pro" ? "推荐模型已安装 0 / 14" : "推荐模型已安装 9 / 14"));
    const before = time();
    await click("download", cta);
    const deadline = time() + 1200000;
    const seen = new Set();
    while (!ready()) {
      check(time() < deadline);
      seen.add(label("#ai-tab-capabilities .ai-tab-pill"));
      const retry = all(".ai-download-tray-block.is-failed button").find(b => read(b) === "重试失败项");
      if (retry && !retry.disabled && !find(".ai-download-queue-row") && result.retries < 2) {
        ++result.retries;
        await click("retry", () => retry);
        await delay(4000);
      }
      await delay(800);
    }
    result.download_ms = time() - before;
    result.progress = Array.from(seen);
    await wait("applied", () => all(".ai-capability-row.is-applied").length === 14);
    result.rows = all(".ai-capability-row.is-applied").length;
    result.ready = label(".ai-readiness-headline");
    result.selected = label(".ai-tier-badge.active");
    await shot("ready");
    await click("close", () => find('[aria-label="关闭模型中心"]'));
  }
  async function editor() {
    const drag = "tauri://drag-drop";
    const handlers = () => Array.from(events.keys()).filter(k => events.get(k) === drag);
    await wait("drop", () => handlers().length === 1 && !find("dialog[open]"));
    const id = handlers()[0];
    callbacks.get(id)({event: drag, id, payload: {paths: photos, position: {x: 620, y: 320}}});
    const cards = () => all(".library-thumbnail");
    await wait("import", () => cards().length === photos.length, 120000);
    await wait("thumbnails", () => cards().every(b => b.querySelector("img")?.naturalWidth > 0));
    result.imported = cards().length;
    await shot("gallery");
    await click("edit", () => cards().find(b => b.getAttribute("aria-label")?.includes("01 原图")), true);
    const opened = time();
    const source = await wait("source", () => all('img[alt="原图预览"]').find(img => {
      if (!img.complete || !img.naturalWidth || !img.getBoundingClientRect().width) return false;
      const url = new URL(img.src);
      return url.origin === base && url.pathname.endsWith("/files/preview")
        && url.searchParams.get("path") === photos[0] && url.searchParams.get("max_edge") === "1200"
        && !find('[data-testid="retouch-loading-mask"]') && label(".viewer-render-state") === "原图 · 正在精修…";
    }), 90000);
    await source.decode();
    result.source_ms = time() - opened;
    result.source_size = [source.naturalWidth, source.naturalHeight];
    await shot("source");
    const image = await wait("render", () => all('img[alt="精修效果预览"]').find(img =>
      img.src.startsWith(base + "/api/preview/frame/") && img.complete && img.naturalWidth > 0), 1050000);
    await image.decode();
    check(!find('[data-testid="retouch-loading-mask"]') && !label(".viewer-render-state").includes("原图"));
    result.preview_ms = time() - opened;
    result.size = [image.naturalWidth, image.naturalHeight];
    result.route = image.src.slice(base.length);
    const render = edits.get(new URL(image.src).pathname);
    check(render?.payload);
    result.payload = render.payload;
    result.original_size = render.size;
    result.faces = render.faces;
    await delay(2600);
    await shot("preview");
    if (exercise) {
      await exercise({all, base, check, click, delay, edits, find, label, read, result, step, time, wait});
    }
    step("done");
  }
  window.runWorkbenchLab = async () => {
    try {
      await models();
      await editor();
      result.completed = true;
    } catch {
      result.completed = false;
      try { await shot("failure"); } catch { /* No snapshot available. */ }
    }
    return result;
  };
}

// Separate a visible, local WebGL adjustment from the later full engine render.
// Observe the product transport without changing requests, timing or responses.
async function exerciseLiveRetouch({all, base, check, click, delay, edits, find, frameState, label, result, step, time, wait}) {
  const live = result.live = {gestures: [], extra: [], repeat: [], shots: [], requests: [], frames: {}, blocked: false};
  const output = result.live_frames = {};
  const toggle = () => find('button[aria-label="实时预览"]');
  const refresh = () => find('button[aria-label="刷新预览"]');
  const on = () => toggle().getAttribute("aria-pressed") === "true";
  const canvas = () => find("canvas.viewer-webgl-layer");
  const active = () => canvas()?.dataset.webglDarkroom === "active" && getComputedStyle(canvas()).opacity === "1";
  const image = () => all('img[alt="精修效果预览"]').find(i => i.complete && i.naturalWidth &&
    i.getBoundingClientRect().width && i.src.startsWith(base + "/api/preview/frame/"));
  const values = payload => [payload.strength_overrides.skin_whitening, payload.strength_overrides.skin_smoothing];
  const labels = {
    white: "皮肤美白", smooth: "水润磨皮", gray: "中性灰磨皮", texture: "原生肤质保留",
    warmth: "肤色冷暖", highlight: "面部控光", shadow: "暗部提亮", unify: "肤色统一"
  };
  const range = key => find('input[type="range"][aria-label="' + labels[key] + '"]');
  const watch = (url, body) => {
    if (typeof body !== "string" || !body.includes('"strength_overrides"')) return;
    const route = new URL(url, base);
    if (route.origin !== base || !/^\/(api\/)?edit\/(preview|semantic-mask)$/.test(route.pathname)) return;
    const entry = {path: route.pathname.split("/").at(-1), ms: time(), values: values(JSON.parse(body))};
    live.requests.push(entry);
    return entry;
  };
  const open = XMLHttpRequest.prototype.open, send = XMLHttpRequest.prototype.send, get = window.fetch;
  const urls = new WeakMap();
  XMLHttpRequest.prototype.open = function(method, url, ...args) {
    urls.set(this, url);
    return open.call(this, method, url, ...args);
  };
  XMLHttpRequest.prototype.send = function(body) {
    const entry = watch(urls.get(this), body);
    if (entry) this.addEventListener("loadend", () => {entry.end = time(); entry.status = this.status;});
    return send.call(this, body);
  };
  window.fetch = async function(input, init) {
    const entry = watch(typeof input === "string" ? input : input.url, init?.body);
    const response = await get.call(this, input, init);
    if (entry) {entry.end = time(); entry.status = response.status;}
    return response;
  };
  async function snapshot(name) {
    await delay(360);
    const view = image();
    check(view);
    const rect = view.getBoundingClientRect();
    live.shots.push({name, ms: time(), canvas: frameState(), on: on(), active: Boolean(active()), status: label(".viewer-render-state"),
      box: [rect.x, rect.y, rect.width, rect.height], requests: live.requests.length});
    await window.webkit.messageHandlers.snapshot.postMessage(name);
  }
  async function settled(name, expected, previous) {
    const view = await wait("settled-" + name, () => {
      const img = image();
      if (!img || img.src === previous || refresh().disabled) return;
      const info = edits.get(new URL(img.src).pathname);
      if (info && JSON.stringify(values(info.payload)) === JSON.stringify(expected)) return img;
    }, 720000);
    await view.decode();
    const route = new URL(view.src).pathname;
    check(view.isConnected && edits.get(route).faces > 0);
    live.frames[name] = {ms: time(), values: expected, size: [view.naturalWidth, view.naturalHeight]};
    output[name] = route;
    await snapshot(name);
    return view.src;
  }
  async function drag(name, key, target, record = live.gestures) {
    const el = await wait("range-" + name, () => {
      const n = range(key);
      return n && !n.disabled && n.getBoundingClientRect().width > 40 && n;
    });
    const min = Number(el.min), max = Number(el.max);
    check(max > min && (target === min || target === max));
    el.scrollIntoView({block: "center", behavior: "instant"});
    await delay(300);
    const r = el.getBoundingClientRect(), cy = r.y + r.height / 2;
    const begin = r.x + 7 + (r.width - 14) * (Number(el.value) - min) / (max - min);
    const end = r.x + 1 + (r.width - 2) * (target - min) / (max - min);
    check(document.elementFromPoint(begin, cy) === el && document.elementFromPoint(end, cy) === el);
    const g = {name, canvas: frameState(), from: Number(el.value), inputs: [], moves: 0, alreadyActive: Boolean(active())};
    record.push(g);
    const observe = event => {
      if (!event.isTrusted) return;
      if (event.type === "input") g.inputs.push([Number(el.value), time()]);
      if (event.type === "pointermove" && g.pointerdown && !g.pointerup) ++g.moves;
      if (event.type === "pointerdown" || event.type === "pointerup") g[event.type] = time();
    };
    // Record the actual WebKit lifecycle on the automatic drag. Never override
    // the native event or use the observer to decide whether rendering is due.
    const trace = event => {
      if (event.isTrusted && g.events.length < 32) g.events.push({
        type: event.type, ms: time(), pointer: event.pointerType, button: event.button, buttons: event.buttons,
        id: event.pointerId, primary: event.isPrimary, range: event.target === el,
        captured: el.hasPointerCapture(event.pointerId), active: el.matches(":active")
      });
    };
    const tracked = on() ? ["pointerdown", "pointermove", "pointerup", "pointercancel", "lostpointercapture"] : [];
    if (tracked.length) g.events = [];
    for (const type of tracked) window.addEventListener(type, trace, true);
    const types = ["input", "pointerdown", "pointermove", "pointerup"];
    for (const type of types) el.addEventListener(type, observe);
    let timer;
    const tick = () => {
      if (g.inputs.length && active() && !g.active) g.active = time();
      if (find('[data-testid="retouch-loading-mask"]')) live.blocked = true;
      timer = requestAnimationFrame(tick);
    };
    tick();
    try {
      step("drag-" + name);
      const bridge = window.webkit.messageHandlers;
      const points = [begin, cy, end, cy];
      const automatic = on(), before = image().src, count = live.requests.length;
      await bridge.hold.postMessage(points);
      try {
        await wait("held-" + name, () => g.pointerdown && g.inputs.at(-1)?.[0] === target, 5000);
        // Pause beyond the automatic render delay while the real range still has capture.
        await delay(automatic ? 750 : 300);
        const box = image().getBoundingClientRect();
        g.held = {ms: time(), canvas: frameState(), requests: live.requests.length, active: Boolean(active()),
          box: [box.x, box.y, box.width, box.height]};
        check(!g.pointerup && on() === automatic && live.requests.length === count && image().src === before);
        await bridge.snapshot.postMessage(name + "-held");
        g.held.end = time();
        check(!g.pointerup && image().src === before && live.requests.length === count && Number(el.value) === target);
      } finally {
        await bridge.release.postMessage(true);
      }
      await wait("release-" + name, () => g.pointerup, 5000);
      await delay(650);
    } finally {
      cancelAnimationFrame(timer);
      for (const type of types) el.removeEventListener(type, observe);
      for (const type of tracked) window.removeEventListener(type, trace, true);
    }
    check(g.pointerdown <= g.pointerup && g.moves > 0 && g.inputs.length >= 2 &&
      g.inputs.at(-1)[0] === target && Number(el.value) === target);
  }
  try {
    await click("portrait", () => find('.atelier-rail-btn[aria-label="人像美化"]'));
    await wait("all-faces", () => find('.face-card-all[aria-pressed="true"]') && range("white") && range("smooth"));
    const initial = live.initial = [Number(range("white").value), Number(range("smooth").value)];
    check(on() && initial.every(v => v > 0 && v < 1));
    const original = await settled("portrait-base", initial);
    await click("manual", toggle);
    await wait("manual-ready", () => !on());
    // Test each extra control in isolation, including skin tone unification.
    for (const key of ["gray", "texture", "warmth", "highlight", "shadow", "unify"]) {
      const first = Number(range(key).value);
      await drag(key + "-low", key, Number(range(key).min), live.extra);
      await drag(key + "-high", key, Number(range(key).max), live.extra);
      await click("reset-" + key, () => range(key).closest(".pc-optical-range").querySelector(".range-label-wrap"), true);
      await wait("restored-" + key, () => Number(range(key).value) === first);
      await delay(400);
      check(!live.requests.length && !on() && image().src === original);
    }
    for (const [name, key, value] of [["white-low", "white", 0], ["white-high", "white", 1],
         ["smooth-low", "smooth", 0], ["smooth-high", "smooth", 1]]) {
      await drag(name, key, value);
      await snapshot(name);
      check(image().src === original && !on() && !live.requests.length);
    }
    await click("reset-smooth", () => range("smooth").closest(".pc-optical-range").querySelector(".range-label-wrap"), true);
    await wait("smooth-reset", () => Number(range("smooth").value) === initial[1]);
    check(!live.requests.length);
    await click("manual-refresh", refresh);
    const after = await settled("white-final", [1, initial[1]], original);
    await click("automatic", toggle);
    await wait("automatic-ready", on);
    await drag("auto-low", "white", 0);
    const refreshed = await settled("white-auto", [0, initial[1]], after);
    await click("manual-again", toggle);
    await wait("manual-again-ready", () => !on());
    const count = live.requests.length;
    await drag("repeat-high", "white", 1, live.repeat);
    check(image().src === refreshed && count === live.requests.length);
    check(!live.blocked && !find('[data-testid="retouch-loading-mask"]'));
  } finally {
    XMLHttpRequest.prototype.open = open;
    XMLHttpRequest.prototype.send = send;
    window.fetch = get;
  }
}

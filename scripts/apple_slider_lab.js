// Drive the actual range inputs using mouse events routed only to the lab
// window. A React state change alone cannot pass: require trusted input events,
// matching decoded frames and independent pixel checks in apple_slider_lab.py.
async function exerciseSliders({all, base, check, click, delay, edits, find, label, read, result, step, time, wait}) {
  const stats = result.sliders = {drags: [], displayed: {}, shots: [], masks: {}};
  const frames = result.slider_frames = {};
  const range = name => find('input[type="range"][aria-label="' + name + '"]');
  const dialog = "dialog.cleanup-dialog[open]";
  const button = text => all(dialog + " footer button").find(b => read(b) === text);
  const canvas = () => find(dialog + " .cleanup-image canvas");
  async function capture(name) {
    await delay(220);
    await window.webkit.messageHandlers.snapshot.postMessage(name);
    stats.shots.push(name);
  }
  async function gesture(node, name, xy) {
    step("drag-" + name);
    const log = {name, down: 0, up: 0, moves: 0, inputs: []};
    stats.drags.push(log);
    const record = e => {
      if (!e.isTrusted) return;
      if (e.type === "pointerdown") ++log.down;
      if (e.type === "pointerup") ++log.up;
      if (e.type === "pointermove" && log.down && !log.up) ++log.moves;
      if (e.type === "input") log.inputs.push(Number(node.value));
    };
    const types = ["pointerdown", "pointermove", "pointerup", "input"];
    const hit = e => {
      if (!e.isTrusted) return;
      const box = node.getBoundingClientRect();
      log[e.type] = [Math.round(e.clientX - box.left), Math.round(e.clientY - box.top),
        e.target === node, e.buttons];
    };
    const mouse = ["mousedown", "mouseup", "pointerdown", "pointerup"];
    for (const t of mouse) document.addEventListener(t, hit, true);
    for (const t of types) node.addEventListener(t, record);
    try {
      await window.webkit.messageHandlers.drag.postMessage(xy);
      await wait("release-" + name, () => log.up, 3500);
      await delay(180);
      check(log.down === 1 && log.up === 1 && log.moves >= 1);
    } finally {
      for (const t of types) node.removeEventListener(t, record);
      for (const t of mouse) document.removeEventListener(t, hit, true);
    }
    return log;
  }
  async function slide(name, control, fraction, expected) {
    const node = await wait("range-" + name, () => {
      const el = range(control);
      return el && !el.disabled && el.getBoundingClientRect().width > 40 && el;
    });
    node.scrollIntoView({block: "nearest", behavior: "instant"});
    await delay(180);
    const {x, y, width, height} = node.getBoundingClientRect();
    const cy = y + height / 2;
    const start = (Number(node.value) - Number(node.min)) / (Number(node.max) - Number(node.min));
    const from = x + 7 + (width - 14) * start;
    const to = x + 1 + (width - 2) * fraction;
    check(document.elementFromPoint(from, cy) === node && document.elementFromPoint(to, cy) === node);
    const log = await gesture(node, name, [from, cy, to, cy]);
    log.value = Number(node.value);
    check(node.isConnected && log.inputs.length >= 2 && log.inputs.at(-1) === log.value);
    if (expected != null) check(log.value === expected);
    return log.value;
  }
  function state(a) {
    return [
      a.restore.mode === "denoise" ? a.restore.strength : null,
      a.ai_skin ?? null, a.ai_color?.strength ?? null, !!a.cleanup_id,
    ];
  }
  async function display(name, values, snapshot = false) {
    const start = time();
    const shown = await wait("display-" + name, () => {
      const img = all('img[alt="精修效果预览"]').find(el =>
        el.complete && el.naturalWidth && el.getBoundingClientRect().width && el.src.startsWith(base + "/api/preview/frame/"));
      if (!img) return;
      const route = new URL(img.src).pathname;
      const data = edits.get(route);
      if (!data || JSON.stringify(state(data.payload.adjustments)) !== JSON.stringify(values)) return;
      return {img, route, ...data};
    }, 720000);
    await shown.img.decode();
    check(shown.img.isConnected && new URL(shown.img.src).pathname === shown.route && shown.faces >= 1);
    frames[name] = {route: shown.route, payload: shown.payload};
    stats.displayed[name] = {ms: time() - start, values, width: shown.img.naturalWidth, height: shown.img.naturalHeight};
    if (snapshot) await capture(name);
  }
  const neutral = [null, null, null, false];
  await click("ai-tools", () => find('.atelier-rail-btn[aria-label="AI 工具"]'));
  await wait("three-tools", () => all('.ai-quick-row [role="switch"]').length === 3);
  await display("baseline", neutral);
  const controls = [["denoise", "AI 降噪", 40], ["skin", "AI 肤质优化", 40], ["color", "AI 调色", 65]];
  for (const [i, [key, title, initial]] of controls.entries()) {
    const toggle = () => find('.ai-quick-row [role="switch"][aria-label="' + title + '"]');
    const switchRow = () => toggle()?.closest("label");
    const control = title + "强度";
    const show = async (suffix, value, snapshot = false) => {
      await wait(key + "-value-" + suffix, () => range(control)?.value === String(value)
        && range(control).getAttribute("aria-valuetext") === value + "%"
        && read(range(control).closest(".pc-optical-range").querySelector("output")) === value + "%", 10000);
      const values = [...neutral];
      values[i] = value;
      await display(key + "-" + suffix, values, snapshot);
    };
    check(!toggle().checked && !range(control));
    await click("enable-" + key, switchRow);
    await wait("enabled-" + key, () => toggle().checked && range(control), 120000);
    await show("default", initial);
    for (const value of [0, 100]) {
      await slide(key + "-" + value, control, value / 100, value);
      await show(value, value, true);
    }
    await click("reset-" + key, () => range(control).closest(".pc-optical-range").querySelector(".range-label-wrap"), true);
    await show("reset", initial);
    await click("disable-" + key, switchRow);
    await wait("hidden-" + key, () => !toggle().checked && !range(control));
    await display(key + "-off", neutral);
  }

  function area() {
    const c = canvas();
    const bytes = c.getContext("2d").getImageData(0, 0, c.width, c.height).data;
    let total = 0;
    for (let i = 3; i < bytes.length; i += 4) total += bytes[i];
    return Math.round(total / 255);
  }
  async function paint(name) {
    const c = canvas();
    const {x, y, width, height} = c.getBoundingClientRect();
    const cy = y + height * 44 / 960;
    await gesture(c, name, [x + width * 48 / 720, cy, x + width * 72 / 720, cy]);
    await wait("painted-" + name, () => range("选区外扩") && area() > 0, 10000);
    return area();
  }
  await click("cleanup", () => find(".cleanup-panel button.btn-accent"));
  await wait("cleanup-ready", () => canvas()?.width === 720 && canvas().height === 960
    && !find(dialog + " .cleanup-busy") && !find(dialog + " [role=alert]"), 120000);
  check(range("笔刷大小").value === "6" && !range("选区外扩"));
  const masks = stats.masks;
  masks.smallSize = await slide("brush-small", "笔刷大小", .15);
  masks.small = await paint("paint-small");
  await capture("brush-small");
  masks.largeSize = await slide("brush-large", "笔刷大小", .25);
  masks.afterResize = area();
  await click("undo", () => button("撤销"));
  await wait("undone", () => !range("选区外扩") && area() === 0, 10000);
  masks.large = await paint("paint-large");
  await capture("brush-large");
  await slide("expand", "选区外扩", 1, 30);
  check(range("选区外扩").getAttribute("aria-valuetext") === "3.0%");
  masks.expanded = area();
  await capture("expanded");
  await slide("contract", "选区外扩", 0, 0);
  masks.contracted = area();
  await slide("expand-again", "选区外扩", 1, 30);
  masks.repeated = area();
  await click("run-cleanup", () => button("预览消除"));
  const removed = await wait("cleanup-preview", () => {
    check(!find(dialog + " [role=alert]"));
    const img = find(dialog + ' img[alt="消除后"]');
    return img?.complete && img.naturalWidth && !find(dialog + " .cleanup-busy") && img;
  }, 720000);
  await removed.decode();
  const match = label(dialog + " header span").match(/^([a-zA-Z0-9_.-]+) · ([0-9.]+)%$/);
  check(match);
  masks.model = match[1];
  masks.percent = Number(match[2]);
  await capture("removed");
  await click("apply-cleanup", () => button("应用到精修"));
  await wait("layer-added", () => !find(dialog) && label(".cleanup-panel .btn-accent") === "继续消除", 120000);
  await display("applied", [null, null, null, true], true);
  await click("remove-layer", () => all(".cleanup-panel button").find(b => read(b) === "移除消除图层"));
  await wait("layer-removed", () => label(".cleanup-panel .btn-accent") === "选择路人或杂物", 120000);
  await display("cleared", neutral, true);
  check(!find(".ai-quick-panel [role=alert]") && !find(".cleanup-panel [role=alert]"));
}

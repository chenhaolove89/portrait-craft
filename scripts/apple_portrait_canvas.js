// Observe only this lab page's renderer calls. Do not create a second context,
// request any additional diagnostics from the GPU or retain photo/URL strings.
function observePortraitCanvas(exercise) {
  const start = performance.now();
  const ms = () => Math.round(performance.now() - start);
  const states = new WeakMap();
  const contexts = new WeakSet();
  const diagnostics = {contexts: [], images: [], observerErrors: []};
  const current = () => document.querySelector("canvas.viewer-webgl-layer");
  const frameState = () => {
    const c = current(), entry = states.get(c);
    return c ? {id: entry?.id ?? null, size: [c.width, c.height], state: c.dataset.webglDarkroom,
      draws: entry?.draws ?? 0, attached: c.isConnected} : null;
  };
  function monitor(gl, rec) {
    if (contexts.has(gl)) return;
    contexts.add(gl);
    for (const name of ["getShaderParameter", "getProgramParameter", "texImage2D", "drawArrays", "getError", "isContextLost"]) {
      const original = gl[name];
      if (typeof original !== "function") continue;
      try {
        gl[name] = function(...args) {
          let value;
          try {
            value = original.apply(this, args);
          } catch (e) {
            rec.failures.push([ms(), name, e.name]);
            throw e;
          }
          if (name === "drawArrays") rec.draws++;
          if (name === "texImage2D" && args.length === 6 && args[5] instanceof HTMLImageElement) {
            rec.uploads.push([ms(), args[5].naturalWidth, args[5].naturalHeight]);
          }
          if ((name === "getShaderParameter" && args[1] === gl.COMPILE_STATUS && !value) ||
              (name === "getProgramParameter" && args[1] === gl.LINK_STATUS && !value) ||
              (name === "isContextLost" && value) || (name === "getError" && value !== gl.NO_ERROR)) {
            rec.failures.push([ms(), name, value]);
          }
          return value;
        };
      } catch { diagnostics.observerErrors.push(name); }
    }
  }
  const proto = HTMLCanvasElement.prototype;
  const get = proto.getContext;
  proto.getContext = function(kind, ...args) {
    if (kind !== "webgl2" || !this.classList.contains("viewer-webgl-layer")) return get.call(this, kind, ...args);
    let rec = states.get(this);
    if (!rec) {
      rec = {id: diagnostics.contexts.length, created: ms(), attempts: [], events: [], draws: 0, failures: [], uploads: []};
      states.set(this, rec);
      diagnostics.contexts.push(rec);
      for (const event of ["webglcontextlost", "webglcontextrestored", "webglcontextcreationerror"]) {
        this.addEventListener(event, () => rec.events.push([ms(), event]));
      }
    }
    let gl;
    try {
      gl = get.call(this, kind, ...args);
    } catch (e) {
      rec.failures.push([ms(), "getContext", e.name]);
      throw e;
    } finally {
      rec.attempts.push([ms(), Boolean(gl)]);
    }
    if (gl) monitor(gl, rec);
    return gl;
  };
  // The renderer uses detached Image objects, whose error events do not reach document.
  const images = HTMLImageElement.prototype;
  const src = Object.getOwnPropertyDescriptor(images, "src");
  if (src?.configurable && src.set) {
    Object.defineProperty(images, "src", {...src, set(url) {
      if (this.crossOrigin === "anonymous" && typeof url === "string" &&
          (url.includes("/preview/frame/") || url.startsWith("data:image/"))) {
        const row = {ms: ms(), inline: url.startsWith("data:"), attached: this.isConnected};
        diagnostics.images.push(row);
        const observe = event => {
          row.result = event.type;
          row.end = ms();
          row.size = [this.naturalWidth, this.naturalHeight];
          this.removeEventListener("error", observe);
          this.removeEventListener("load", observe);
        };
        this.addEventListener("load", observe);
        this.addEventListener("error", observe);
      }
      return src.set.call(this, url);
    }});
  } else diagnostics.observerErrors.push("src");
  return ctx => {
    ctx.result.canvasTrace = diagnostics;
    return exercise({...ctx, frameState});
  };
}

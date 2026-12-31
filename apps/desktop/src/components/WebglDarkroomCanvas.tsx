import { useEffect, useRef, useState } from "react";
import type { CSSProperties } from "react";
import { createWebglDarkroomRenderer, decodeLut3dRgba17B64 } from "../services/webglDarkroom";
import type { DarkroomGpuDelta, WebglDarkroomRenderer } from "../services/webglDarkroom";

export interface WebglDarkroomCanvasProps {
  baseSrc: string | null;
  beforeSrc?: string | null;
  semanticMaskSrc?: string | null;
  localMaskSrc?: string | null;
  localMaskInRoi?: boolean;
  creativeLut3dB64?: string | null;
  colorMatchLut3dB64?: string | null;
  delta: DarkroomGpuDelta | null;
  uvRect?: [number, number, number, number];
  refSize?: [number, number];
  className?: string;
  style?: CSSProperties;
  onActiveChange?: (active: boolean) => void;
}

// A WebKit image decode can fail while the WebView is restoring its GPU
// process. Retry the same frame once, without requesting a new engine render.
function loadPreviewTexture(src: string, accept: (image: HTMLImageElement) => void, fail: () => void) {
  let pending: HTMLImageElement;
  let retry: number | undefined;
  function load() {
    const image = new Image();
    pending = image;
    image.crossOrigin = "anonymous";
    image.onload = () => {
      if ((image.naturalWidth || image.width) > 0 && (image.naturalHeight || image.height) > 0) {
        accept(image);
      } else {
        failed();
      }
    };
    image.onerror = failed;
    image.src = src;
  }
  function failed() {
    if (retry === undefined) retry = window.setTimeout(load, 250);
    else fail();
  }
  load();
  return () => {
    window.clearTimeout(retry);
    pending.onload = null;
    pending.onerror = null;
  };
}

export function WebglDarkroomCanvas({
  baseSrc,
  beforeSrc = null,
  semanticMaskSrc = null,
  localMaskSrc = null,
  localMaskInRoi = false,
  creativeLut3dB64 = null,
  colorMatchLut3dB64 = null,
  delta,
  uvRect,
  refSize,
  className = "viewer-photo viewer-webgl-layer",
  style,
  onActiveChange,
}: WebglDarkroomCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const rendererRef = useRef<WebglDarkroomRenderer | null>(null);
  const [rendererAttempt, setRendererAttempt] = useState(0);
  const [supported, setSupported] = useState<boolean>(true);
  const [contextLost, setContextLost] = useState<boolean>(false);
  const [contextGeneration, setContextGeneration] = useState<number>(0);
  const [readySrc, setReadySrc] = useState<string | null>(null);
  const [readyBeforeSrc, setReadyBeforeSrc] = useState<string | null>(null);
  const [readyMaskSrc, setReadyMaskSrc] = useState<string | null>(null);
  const [readyLocalMaskSrc, setReadyLocalMaskSrc] = useState<string | null>(null);
  const [drawnKey, setDrawnKey] = useState<string | null>(null);
  const uv0 = uvRect?.[0] ?? 0;
  const uv1 = uvRect?.[1] ?? 0;
  const uv2 = uvRect?.[2] ?? 1;
  const uv3 = uvRect?.[3] ?? 1;
  const refW = refSize?.[0];
  const refH = refSize?.[1];

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const initRenderer = () => {
      rendererRef.current?.dispose();
      rendererRef.current = null;
      const renderer = createWebglDarkroomRenderer(canvas);
      if (!renderer) {
        setSupported(false);
        setDrawnKey(null);
        return false;
      }
      rendererRef.current = renderer;
      setSupported(true);
      return true;
    };

    if (!initRenderer()) return;

    const handleContextLost = (event: Event) => {
      event.preventDefault();
      rendererRef.current = null;
      setContextLost(true);
      setDrawnKey(null);
      setReadySrc(null);
      setReadyBeforeSrc(null);
      setReadyMaskSrc(null);
      setReadyLocalMaskSrc(null);
    };
    const handleContextRestored = () => {
      if (initRenderer()) {
        setContextLost(false);
        setContextGeneration((g) => g + 1);
      }
    };
    canvas.addEventListener("webglcontextlost", handleContextLost);
    canvas.addEventListener("webglcontextrestored", handleContextRestored);

    return () => {
      canvas.removeEventListener("webglcontextlost", handleContextLost);
      canvas.removeEventListener("webglcontextrestored", handleContextRestored);
      rendererRef.current?.dispose();
      rendererRef.current = null;
    };
  }, [rendererAttempt]);

  // Keep the precise image visible while recovering. Limit retries even
  // when WebGL is permanently unavailable or the shader cannot compile.
  useEffect(() => {
    if (supported || contextLost || !baseSrc || rendererAttempt >= 2) return;
    const timer = window.setTimeout(() => setRendererAttempt(n => n + 1), rendererAttempt ? 1200 : 300);
    return () => window.clearTimeout(timer);
  }, [supported, contextLost, baseSrc, rendererAttempt]);

  const glReady = supported && !contextLost;

  useEffect(() => {
    if (!glReady || !baseSrc) {
      setReadySrc(null);
      setDrawnKey(null);
      return;
    }
    return loadPreviewTexture(baseSrc, img => {
      const renderer = rendererRef.current;
      if (!renderer) return;
      const uploaded = renderer.uploadBaseImage(img, img.naturalWidth || img.width, img.naturalHeight || img.height);
      if (uploaded === false) {
        setReadySrc(null);
        setDrawnKey(null);
        setSupported(false);
        return;
      }
      setReadySrc(baseSrc);
    }, () => {
      setReadySrc(null);
      setDrawnKey(null);
    });
  }, [baseSrc, contextGeneration, glReady]);

  useEffect(() => {
    if (!glReady || !beforeSrc) {
      rendererRef.current?.uploadBeforeImage(null);
      setReadyBeforeSrc(null);
      return;
    }
    return loadPreviewTexture(beforeSrc, img => {
      if (!rendererRef.current) return;
      rendererRef.current.uploadBeforeImage(img);
      setReadyBeforeSrc(beforeSrc);
    }, () => {
      rendererRef.current?.uploadBeforeImage(null);
      setReadyBeforeSrc(null);
    });
  }, [beforeSrc, contextGeneration, glReady]);

  useEffect(() => {
    if (!glReady || !semanticMaskSrc) {
      rendererRef.current?.uploadSemanticMask(null);
      setReadyMaskSrc(null);
      return;
    }
    return loadPreviewTexture(semanticMaskSrc, img => {
      if (!rendererRef.current) return;
      rendererRef.current.uploadSemanticMask(img);
      setReadyMaskSrc(semanticMaskSrc);
    }, () => {
      rendererRef.current?.uploadSemanticMask(null);
      setReadyMaskSrc(null);
    });
  }, [contextGeneration, glReady, semanticMaskSrc]);

  useEffect(() => {
    if (!glReady || !localMaskSrc) {
      rendererRef.current?.uploadLocalMask(null);
      setReadyLocalMaskSrc(null);
      return;
    }
    return loadPreviewTexture(localMaskSrc, img => {
      if (!rendererRef.current) return;
      rendererRef.current.uploadLocalMask(img);
      setReadyLocalMaskSrc(localMaskSrc);
    }, () => {
      rendererRef.current?.uploadLocalMask(null);
      setReadyLocalMaskSrc(null);
    });
  }, [contextGeneration, glReady, localMaskSrc]);

  useEffect(() => {
    if (!glReady || !rendererRef.current?.uploadCreativeLut3D) return;
    rendererRef.current.uploadCreativeLut3D(decodeLut3dRgba17B64(creativeLut3dB64));
  }, [contextGeneration, creativeLut3dB64, glReady]);

  useEffect(() => {
    if (!glReady || !rendererRef.current?.uploadColorMatchLut3D) return;
    rendererRef.current.uploadColorMatchLut3D(decodeLut3dRgba17B64(colorMatchLut3dB64));
  }, [colorMatchLut3dB64, contextGeneration, glReady]);

  const beforeSatisfied = !delta?.needsBeforeImage || Boolean(beforeSrc && readyBeforeSrc === beforeSrc);
  const maskSatisfied = !delta?.needsSemanticMask || Boolean(semanticMaskSrc && readyMaskSrc === semanticMaskSrc);
  const localMaskSatisfied = !delta?.needsLocalMask || Boolean(localMaskSrc && readyLocalMaskSrc === localMaskSrc);
  const active = Boolean(
    glReady &&
    delta !== null &&
    baseSrc &&
    readySrc === baseSrc &&
    beforeSatisfied &&
    maskSatisfied &&
    localMaskSatisfied,
  );

  const wasActiveRef = useRef(false);
  const lastDrawnKeyRef = useRef<string | null>(null);
  const activeKey = active ? `${contextGeneration}:${readySrc ?? ""}` : null;
  const visible = Boolean(active && activeKey !== null && drawnKey === activeKey);

  useEffect(() => {
    onActiveChange?.(visible);
  }, [visible, onActiveChange]);

  useEffect(() => () => {
    onActiveChange?.(false);
  }, [onActiveChange]);

  useEffect(() => {
    if (!active || !delta || !rendererRef.current) {
      wasActiveRef.current = false;
      setDrawnKey(null);
      return;
    }
    let rafId = 0;
    const draw = () => {
      const ok = rendererRef.current?.render(
        delta,
        [uv0, uv1, uv2, uv3],
        refW && refH ? [refW, refH] : undefined,
        localMaskInRoi,
      );
      if (ok === false) {
        wasActiveRef.current = false;
        lastDrawnKeyRef.current = null;
        setDrawnKey(null);
        setSupported(false);
        return;
      }
      lastDrawnKeyRef.current = activeKey;
      setDrawnKey(activeKey);
    };
    const needsSyncDraw = !wasActiveRef.current || lastDrawnKeyRef.current !== activeKey;
    wasActiveRef.current = true;
    if (needsSyncDraw || typeof window === "undefined" || typeof window.requestAnimationFrame !== "function") {
      draw();
      return undefined;
    }
    rafId = window.requestAnimationFrame(draw);
    return () => window.cancelAnimationFrame(rafId);
  }, [
    active,
    activeKey,
    colorMatchLut3dB64,
    contextGeneration,
    creativeLut3dB64,
    delta,
    localMaskInRoi,
    readyBeforeSrc,
    readyLocalMaskSrc,
    readyMaskSrc,
    readySrc,
    refH,
    refW,
    uv0,
    uv1,
    uv2,
    uv3,
  ]);

  return (
    <canvas
      ref={canvasRef}
      className={className}
      aria-hidden="true"
      data-webgl-darkroom={visible ? "active" : "idle"}
      style={{
        ...style,
        opacity: visible ? 1 : 0,
      }}
    />
  );
}

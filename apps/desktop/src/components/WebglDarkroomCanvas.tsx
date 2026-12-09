import { useEffect, useRef, useState } from "react";
import type { CSSProperties } from "react";
import { createWebglDarkroomRenderer } from "../services/webglDarkroom";
import type { DarkroomGpuDelta, WebglDarkroomRenderer } from "../services/webglDarkroom";

export interface WebglDarkroomCanvasProps {
  baseSrc: string | null;
  semanticMaskSrc?: string | null;
  delta: DarkroomGpuDelta | null;
  uvRect?: [number, number, number, number];
  className?: string;
  style?: CSSProperties;
  onActiveChange?: (active: boolean) => void;
}

export function WebglDarkroomCanvas({
  baseSrc,
  semanticMaskSrc = null,
  delta,
  uvRect,
  className = "viewer-photo viewer-webgl-layer",
  style,
  onActiveChange,
}: WebglDarkroomCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const rendererRef = useRef<WebglDarkroomRenderer | null>(null);
  const [supported, setSupported] = useState<boolean>(true);
  const [readySrc, setReadySrc] = useState<string | null>(null);
  const [readyMaskSrc, setReadyMaskSrc] = useState<string | null>(null);
  const uv0 = uvRect?.[0] ?? 0;
  const uv1 = uvRect?.[1] ?? 0;
  const uv2 = uvRect?.[2] ?? 1;
  const uv3 = uvRect?.[3] ?? 1;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const renderer = createWebglDarkroomRenderer(canvas);
    if (!renderer) {
      setSupported(false);
      return;
    }
    rendererRef.current = renderer;
    setSupported(true);

    const handleContextLost = (event: Event) => {
      event.preventDefault();
      setSupported(false);
    };
    canvas.addEventListener("webglcontextlost", handleContextLost);

    return () => {
      canvas.removeEventListener("webglcontextlost", handleContextLost);
      renderer.dispose();
      rendererRef.current = null;
    };
  }, []);

  useEffect(() => {
    if (!supported || !baseSrc) {
      setReadySrc(null);
      return;
    }
    let cancelled = false;
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      if (cancelled || !rendererRef.current) return;
      const w = img.naturalWidth || img.width;
      const h = img.naturalHeight || img.height;
      if (w > 0 && h > 0) {
        rendererRef.current.uploadBaseImage(img, w, h);
        setReadySrc(baseSrc);
      }
    };
    img.onerror = () => {
      if (!cancelled) setReadySrc(null);
    };
    img.src = baseSrc;
    return () => {
      cancelled = true;
    };
  }, [baseSrc, supported]);

  useEffect(() => {
    if (!supported || !semanticMaskSrc) {
      rendererRef.current?.uploadSemanticMask(null);
      setReadyMaskSrc(null);
      return;
    }
    let cancelled = false;
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      if (cancelled || !rendererRef.current) return;
      if ((img.naturalWidth || img.width) > 0) {
        rendererRef.current.uploadSemanticMask(img);
        setReadyMaskSrc(semanticMaskSrc);
      }
    };
    img.onerror = () => {
      if (!cancelled) {
        rendererRef.current?.uploadSemanticMask(null);
        setReadyMaskSrc(null);
      }
    };
    img.src = semanticMaskSrc;
    return () => {
      cancelled = true;
    };
  }, [semanticMaskSrc, supported]);

  const maskSatisfied = !delta?.needsSemanticMask || Boolean(semanticMaskSrc && readyMaskSrc === semanticMaskSrc);
  const active = Boolean(supported && delta !== null && baseSrc && readySrc === baseSrc && maskSatisfied);

  useEffect(() => {
    onActiveChange?.(active);
  }, [active, onActiveChange]);

  useEffect(() => {
    if (!active || !delta || !rendererRef.current) return;
    let rafId = 0;
    const draw = () => {
      rendererRef.current?.render(delta, [uv0, uv1, uv2, uv3]);
    };
    if (typeof window !== "undefined" && typeof window.requestAnimationFrame === "function") {
      rafId = window.requestAnimationFrame(draw);
      return () => window.cancelAnimationFrame(rafId);
    }
    draw();
    return undefined;
  }, [active, delta, uv0, uv1, uv2, uv3]);

  if (!supported) return null;

  return (
    <canvas
      ref={canvasRef}
      className={className}
      aria-hidden="true"
      data-webgl-darkroom={active ? "active" : "idle"}
      style={{
        ...style,
        opacity: active ? 1 : 0,
      }}
    />
  );
}

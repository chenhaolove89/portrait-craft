import { t } from "../i18n";
import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  Camera,
  Columns2,
  CopyCheck,
  ImagePlus,
  Loader2,
} from "lucide-react";
import { MobileWebglRenderer } from "../services/mobileWebgl";
import { ROI_ZOOM_THRESHOLD } from "../services/viewportAdaptive";
import type {
  MobileColorRecipe,
  MobileComputeSource,
  MobilePhotoSource,
} from "../types/mobile";
import type { ControlTab } from "./MobileBottomControls";

const PRESET_SAMPLE_URL = "/assets/sample-portrait.jpg";

interface MobileCanvasStageProps {
  activeTab: ControlTab;
  photo: MobilePhotoSource | null;
  photoCount: number;
  recipe: MobileColorRecipe;
  computeSource: MobileComputeSource;
  isRenderingRemote: boolean;
  isRenderingRoi: boolean;
  statusMessage: string | null;
  zoom: number;
  pan: { x: number; y: number };
  onViewportChange: (zoom: number, pan: { x: number; y: number }) => void;
  onStageMeasure: (size: { stageW: number; stageH: number; mediaW: number; mediaH: number }) => void;
  onSyncToOthers: () => void;
  onConnectCamera: () => void;
  onPickLocalPhoto: () => void;
}

function clamp(v: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, v));
}

export const MobileCanvasStage: React.FC<MobileCanvasStageProps> = ({
  activeTab: _activeTab,
  photo,
  photoCount,
  recipe,
  computeSource,
  isRenderingRemote,
  isRenderingRoi,
  statusMessage,
  zoom,
  pan,
  onViewportChange,
  onStageMeasure,
  onSyncToOthers,
  onConnectCamera,
  onPickLocalPhoto,
}) => {
  const frameRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const rendererRef = useRef<MobileWebglRenderer | null>(null);
  const rendererCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const loadedImageRef = useRef<HTMLImageElement | null>(null);
  const pointersRef = useRef<Map<number, { x: number; y: number }>>(new Map());
  const pinchStartRef = useRef<{ dist: number; zoom: number } | null>(null);
  const dragLastRef = useRef<{ x: number; y: number } | null>(null);
  const longPressTimerRef = useRef<number | null>(null);

  const [imageReadySeq, setImageReadySeq] = useState(0);
  const [holdingBefore, setHoldingBefore] = useState(false);

  // Show the real studio sample consistently while project has no photos yet
  const isSampleMode = !photo;
  const effectivePreviewUrl = photo
    ? photo.localPreviewUrl || photo.remoteAfterUrl
    : isSampleMode
      ? PRESET_SAMPLE_URL
      : null;

  const useDirectRemoteImage =
    Boolean(photo) && computeSource === "home_rig" && Boolean(photo?.remoteAfterUrl);

  const activeRemoteUrl = useMemo(() => {
    if (!photo || !useDirectRemoteImage) return null;
    return holdingBefore
      ? photo.remoteBeforeUrl || photo.localPreviewUrl || photo.remoteAfterUrl
      : photo.remoteAfterUrl;
  }, [photo, useDirectRemoteImage, holdingBefore]);

  const reportStageMetrics = (mediaW: number, mediaH: number) => {
    const rect = frameRef.current?.getBoundingClientRect();
    if (rect && rect.width > 0 && rect.height > 0 && mediaW > 0 && mediaH > 0) {
      onStageMeasure({ stageW: rect.width, stageH: rect.height, mediaW, mediaH });
    }
  };

  const bindCanvasRenderer = (canvas: HTMLCanvasElement, img: HTMLImageElement) => {
    const maxSide = 1440;
    const scale = Math.min(1, maxSide / Math.max(img.naturalWidth || 1, img.naturalHeight || 1));
    const nextW = Math.max(1, Math.round((img.naturalWidth || 960) * scale));
    const nextH = Math.max(1, Math.round((img.naturalHeight || 1280) * scale));
    if (canvas.width !== nextW || canvas.height !== nextH) {
      canvas.width = nextW;
      canvas.height = nextH;
    }
    if (!rendererRef.current || rendererCanvasRef.current !== canvas) {
      rendererRef.current?.dispose();
      rendererRef.current = new MobileWebglRenderer(canvas);
      rendererCanvasRef.current = canvas;
    }
    rendererRef.current.setSource(img);
    reportStageMetrics(canvas.width, canvas.height);
  };

  useEffect(() => {
    if (useDirectRemoteImage || !effectivePreviewUrl) {
      loadedImageRef.current = null;
      rendererRef.current?.dispose();
      rendererRef.current = null;
      rendererCanvasRef.current = null;
      return;
    }
    let cancelled = false;
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      if (cancelled) return;
      loadedImageRef.current = img;
      const canvas = canvasRef.current;
      if (canvas) {
        bindCanvasRenderer(canvas, img);
      }
      setImageReadySeq((v) => v + 1);
    };
    img.src = effectivePreviewUrl;
    return () => {
      cancelled = true;
    };
  }, [effectivePreviewUrl, useDirectRemoteImage]);

  useEffect(() => {
    return () => {
      rendererRef.current?.dispose();
      rendererRef.current = null;
      rendererCanvasRef.current = null;
      if (longPressTimerRef.current !== null) {
        window.clearTimeout(longPressTimerRef.current);
      }
    };
  }, []);

  useEffect(() => {
    if (useDirectRemoteImage || !loadedImageRef.current || !canvasRef.current) return;
    const canvas = canvasRef.current;
    if (!rendererRef.current || rendererCanvasRef.current !== canvas) {
      bindCanvasRenderer(canvas, loadedImageRef.current);
    }
    const activeRecipe: MobileColorRecipe = holdingBefore
      ? {
          ...recipe,
          exposure: 0,
          contrast: 0,
          highlights: 0,
          shadows: 0,
          whites: 0,
          blacks: 0,
          temperature: 0,
          tint: 0,
          vibrance: 0,
          saturation: 0,
          vignette: 0,
          hsl: {
            red: { hue: 0, saturation: 0, lightness: 0 },
            orange: { hue: 0, saturation: 0, lightness: 0 },
            yellow: { hue: 0, saturation: 0, lightness: 0 },
            green: { hue: 0, saturation: 0, lightness: 0 },
            aqua: { hue: 0, saturation: 0, lightness: 0 },
            blue: { hue: 0, saturation: 0, lightness: 0 },
            purple: { hue: 0, saturation: 0, lightness: 0 },
            magenta: { hue: 0, saturation: 0, lightness: 0 },
          },
        }
      : recipe;

    rendererRef.current?.render(activeRecipe);
  }, [recipe, holdingBefore, imageReadySeq, useDirectRemoteImage]);

  const clearLongPress = () => {
    if (longPressTimerRef.current !== null) {
      window.clearTimeout(longPressTimerRef.current);
      longPressTimerRef.current = null;
    }
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    e.currentTarget.setPointerCapture?.(e.pointerId);
    pointersRef.current.set(e.pointerId, { x: e.clientX, y: e.clientY });

    if (pointersRef.current.size === 2) {
      clearLongPress();
      setHoldingBefore(false);
      const pts = Array.from(pointersRef.current.values());
      const dist = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y);
      pinchStartRef.current = { dist: Math.max(1, dist), zoom };
      return;
    }

    if (zoom > 1.05) {
      dragLastRef.current = { x: e.clientX, y: e.clientY };
    } else if (effectivePreviewUrl) {
      clearLongPress();
      longPressTimerRef.current = window.setTimeout(() => {
        setHoldingBefore(true);
      }, 170);
    }
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!pointersRef.current.has(e.pointerId)) return;
    pointersRef.current.set(e.pointerId, { x: e.clientX, y: e.clientY });

    if (pointersRef.current.size === 2 && pinchStartRef.current) {
      const pts = Array.from(pointersRef.current.values());
      const dist = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y);
      const nextZoom = clamp(
        (pinchStartRef.current.zoom * dist) / pinchStartRef.current.dist,
        1,
        4,
      );
      onViewportChange(
        Number(nextZoom.toFixed(2)),
        nextZoom <= 1.02 ? { x: 0, y: 0 } : pan,
      );
      return;
    }

    if (zoom > 1.05 && dragLastRef.current) {
      const dx = e.clientX - dragLastRef.current.x;
      const dy = e.clientY - dragLastRef.current.y;
      dragLastRef.current = { x: e.clientX, y: e.clientY };
      const limit = 260 * zoom;
      onViewportChange(zoom, {
        x: clamp(pan.x + dx, -limit, limit),
        y: clamp(pan.y + dy, -limit, limit),
      });
    }
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
    pointersRef.current.delete(e.pointerId);
    clearLongPress();
    setHoldingBefore(false);
    if (pointersRef.current.size < 2) {
      pinchStartRef.current = null;
    }
    if (pointersRef.current.size === 0) {
      dragLastRef.current = null;
    }
  };

  const roiOverlayStyle = useMemo<React.CSSProperties | null>(() => {
    if (
      !useDirectRemoteImage ||
      holdingBefore ||
      zoom < ROI_ZOOM_THRESHOLD ||
      !photo?.remoteRoiUrl ||
      !photo.remoteRoiBox ||
      !photo.remoteFramedSize
    ) {
      return null;
    }
    const [rx, ry, rw, rh] = photo.remoteRoiBox;
    const [fw, fh] = photo.remoteFramedSize;
    if (fw <= 0 || fh <= 0 || rw <= 0 || rh <= 0) return null;
    return {
      left: `${(rx / fw) * 100}%`,
      top: `${(ry / fh) * 100}%`,
      width: `${(rw / fw) * 100}%`,
      height: `${(rh / fh) * 100}%`,
    };
  }, [useDirectRemoteImage, holdingBefore, zoom, photo]);

  return (
    <section className="pc-stage pc-stage-immersive" aria-label={t("canvas.preview")}>
      {!effectivePreviewUrl ? (
        <div className="pc-canvas-empty">
          <div className="pc-canvas-empty-actions">
            <button type="button" className="pc-btn pc-btn-yellow pc-btn-sm" onClick={onConnectCamera}>
              <Camera size={14} />
              <span>{t("camera.connect")}</span>
            </button>
            <button type="button" className="pc-btn pc-btn-secondary pc-btn-sm" onClick={onPickLocalPhoto}>
              <ImagePlus size={14} />
              <span>{t("photo.import")}</span>
            </button>
          </div>
        </div>
      ) : (
        <div
          ref={frameRef}
          className="pc-canvas-frame"
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          onPointerCancel={handlePointerUp}
          onDoubleClick={() => {
            if (zoom > 1.2) {
              onViewportChange(1, { x: 0, y: 0 });
            } else {
              onViewportChange(2.5, { x: 0, y: 0 });
            }
          }}
        >
          <div
            className="pc-media-transform"
            style={{
              transform: `translate3d(${pan.x}px, ${pan.y}px, 0) scale(${zoom})`,
            }}
          >
            {useDirectRemoteImage && activeRemoteUrl ? (
              <img
                src={activeRemoteUrl}
                alt={photo?.name ?? ""}
                className="pc-stage-media"
                draggable={false}
                onLoad={(e) => {
                  const img = e.currentTarget;
                  reportStageMetrics(img.naturalWidth || 1280, img.naturalHeight || 960);
                }}
              />
            ) : (
              <canvas ref={canvasRef} className="pc-stage-media" />
            )}

            {roiOverlayStyle && photo?.remoteRoiUrl && (
              <img
                src={photo.remoteRoiUrl}
                alt=""
                className="pc-roi-patch"
                style={roiOverlayStyle}
                draggable={false}
              />
            )}
          </div>

          {holdingBefore && (
            <div className="pc-before-badge">
              <span>{t("photo.original")}</span>
            </div>
          )}

          {(isRenderingRemote || isRenderingRoi) && (
            <div className="pc-stage-loading-mask" role="status" aria-live="polite">
              <div className="pc-stage-loading-card">
                <Loader2 size={18} className="pc-spin" />
                <span>{isRenderingRoi ? t("canvas.hd") : t("canvas.processing")}</span>
              </div>
            </div>
          )}

          {statusMessage && !isRenderingRemote && !isRenderingRoi && (
            <div className="pc-stage-toast" role="status">
              {statusMessage}
            </div>
          )}
        </div>
      )}

      {/* Reference Image 1 Action Row Below Photo: ⑤ "同步到其他" + Hold-Compare Icon */}
      <div className="pc-stage-action-bar">
        <button
          type="button"
          className="pc-sync-others-btn"
          disabled={photoCount === 0}
          onClick={onSyncToOthers}
        >
          <CopyCheck size={14} />
          <span>{t("canvas.sync")}</span>
        </button>

        {isSampleMode && <span className="pc-sample-hint">{t("canvas.sample")}</span>}

        <button
          type="button"
          className={`pc-compare-icon-btn ${holdingBefore ? "is-holding" : ""}`}
          disabled={!effectivePreviewUrl}
          aria-label={t("canvas.compare")}
          title={t("canvas.compare")}
          onPointerDown={(ev) => {
            ev.stopPropagation();
            setHoldingBefore(true);
          }}
          onPointerUp={(ev) => {
            ev.stopPropagation();
            setHoldingBefore(false);
          }}
          onPointerLeave={() => setHoldingBefore(false)}
          onPointerCancel={() => setHoldingBefore(false)}
        >
          <Columns2 size={15} />
        </button>
      </div>
    </section>
  );
};

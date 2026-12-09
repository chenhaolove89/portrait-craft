import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  Cpu,
  Eye,
  FolderOpen,
  ImagePlus,
  Loader2,
  Server,
  Sparkles,
  WifiOff,
} from "lucide-react";
import {
  computeCanvasHistogramRgb,
  MobileWebglRenderer,
} from "../services/mobileWebgl";
import { formatRawExifBadge } from "../services/rawLocalDecoder";
import type {
  HomeRigConnection,
  MobileColorRecipe,
  MobileComputeSource,
  MobileHistogramRgb,
  MobilePhotoSource,
} from "../types/mobile";

interface MobileCanvasStageProps {
  photo: MobilePhotoSource | null;
  recipe: MobileColorRecipe;
  computeSource: MobileComputeSource;
  homeRig: HomeRigConnection;
  remoteHistogram: MobileHistogramRgb | null;
  isRenderingRemote: boolean;
  statusMessage: string | null;
  onPickLocalPhoto: () => void;
  onOpenHomeRigSheet: () => void;
  onLoadSamplePortrait: () => void;
}

function buildHistogramPolyline(bins: number[], width: number, height: number): string {
  if (!bins || bins.length === 0) return "";
  const step = Math.max(1, Math.floor(bins.length / 64));
  const reduced: number[] = [];
  let maxVal = 1;
  for (let i = 0; i < bins.length; i += step) {
    let sum = 0;
    for (let j = i; j < Math.min(bins.length, i + step); j++) {
      sum += bins[j];
    }
    reduced.push(sum);
    if (sum > maxVal) maxVal = sum;
  }
  return reduced
    .map((val, idx) => {
      const x = (idx / Math.max(1, reduced.length - 1)) * width;
      const y = height - (val / maxVal) * (height - 2);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");
}

export const MobileCanvasStage: React.FC<MobileCanvasStageProps> = ({
  photo,
  recipe,
  computeSource,
  homeRig,
  remoteHistogram,
  isRenderingRemote,
  statusMessage,
  onPickLocalPhoto,
  onOpenHomeRigSheet,
  onLoadSamplePortrait,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const rendererRef = useRef<MobileWebglRenderer | null>(null);
  const loadedImageRef = useRef<HTMLImageElement | null>(null);
  const [imageReadySeq, setImageReadySeq] = useState(0);
  const [holdingBefore, setHoldingBefore] = useState(false);
  const [localHistogram, setLocalHistogram] = useState<MobileHistogramRgb | null>(null);

  const activeVisualUrl = useMemo(() => {
    if (!photo) return null;
    if (computeSource === "home_rig" && photo.remoteAfterUrl) {
      return holdingBefore ? (photo.remoteBeforeUrl || photo.localPreviewUrl || photo.remoteAfterUrl) : photo.remoteAfterUrl;
    }
    return photo.localPreviewUrl || photo.remoteAfterUrl;
  }, [photo, computeSource, holdingBefore]);

  // Decide whether canvas renders via on-device WebGL2 or displays home-rig WebP directly.
  const useDirectRemoteImage =
    computeSource === "home_rig" && Boolean(photo?.remoteAfterUrl);

  useEffect(() => {
    if (useDirectRemoteImage || !photo?.localPreviewUrl) {
      loadedImageRef.current = null;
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
        const maxSide = 1440;
        const scale = Math.min(1, maxSide / Math.max(img.naturalWidth || 1, img.naturalHeight || 1));
        canvas.width = Math.max(1, Math.round((img.naturalWidth || 960) * scale));
        canvas.height = Math.max(1, Math.round((img.naturalHeight || 1280) * scale));
        if (!rendererRef.current) {
          rendererRef.current = new MobileWebglRenderer(canvas);
        }
        rendererRef.current.setSource(img);
      }
      setImageReadySeq((v) => v + 1);
    };
    img.src = photo.localPreviewUrl;
    return () => {
      cancelled = true;
    };
  }, [photo?.localPreviewUrl, useDirectRemoteImage]);

  useEffect(() => {
    return () => {
      rendererRef.current?.dispose();
      rendererRef.current = null;
    };
  }, []);

  useEffect(() => {
    if (useDirectRemoteImage || !loadedImageRef.current || !canvasRef.current) return;
    const canvas = canvasRef.current;
    if (!rendererRef.current) {
      rendererRef.current = new MobileWebglRenderer(canvas);
      rendererRef.current.setSource(loadedImageRef.current);
    }
    const neutralRecipe: MobileColorRecipe = holdingBefore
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

    rendererRef.current.render(neutralRecipe);
    const hist = computeCanvasHistogramRgb(canvas);
    if (hist) {
      setLocalHistogram(hist);
    }
  }, [recipe, holdingBefore, imageReadySeq, useDirectRemoteImage]);

  const activeHistogram = useDirectRemoteImage ? remoteHistogram : localHistogram;

  if (!photo) {
    return (
      <section className="pc-stage pc-stage-empty" aria-label="暗房画布">
        <div className="pc-empty-card">
          <div className="pc-empty-badge">
            <Sparkles size={14} />
            <span>端侧 WebGL2 离线 + 家庭 PC 私有算力</span>
          </div>
          <h1>Portrait Craft Mobile</h1>
          <p>
            断网即可在手机端 60fps 实时调色与导出；连回家里电脑即可调用独立显卡跑全套人像 AI 精修，原片永不上传第三方云端。
          </p>

          <div className="pc-empty-actions">
            <button type="button" className="pc-btn pc-btn-primary" onClick={onPickLocalPhoto}>
              <ImagePlus size={18} />
              <span>打开照片 / 相机 RAW 原片 (.ARW)</span>
            </button>
            <button type="button" className="pc-btn pc-btn-secondary" onClick={onOpenHomeRigSheet}>
              <Server size={18} />
              <span>{homeRig.connected ? "浏览家里电脑原片" : "配对家里电脑算力"}</span>
            </button>
            <button type="button" className="pc-btn pc-btn-ghost" onClick={onLoadSamplePortrait}>
              <FolderOpen size={16} />
              <span>载入内置人像样张体验</span>
            </button>
          </div>
        </div>
      </section>
    );
  }

  return (
    <section
      className="pc-stage"
      aria-label="暗房预览画布"
      onPointerDown={() => setHoldingBefore(true)}
      onPointerUp={() => setHoldingBefore(false)}
      onPointerLeave={() => setHoldingBefore(false)}
      onPointerCancel={() => setHoldingBefore(false)}
    >
      {/* Top Floating Telemetry Pills */}
      <div className="pc-stage-hud">
        <button
          type="button"
          className={`pc-compute-pill ${computeSource === "home_rig" ? "is-remote" : "is-local"}`}
          onPointerDown={(e) => e.stopPropagation()}
          onClick={onOpenHomeRigSheet}
        >
          {computeSource === "home_rig" ? (
            <>
              <Server size={13} />
              <span>
                家庭算力 · {homeRig.nodeInfo?.gpu_name ?? "已连接"}
                {homeRig.latencyMs ? ` · ${homeRig.latencyMs}ms` : ""}
              </span>
            </>
          ) : (
            <>
              {homeRig.connected ? <Cpu size={13} /> : <WifiOff size={13} />}
              <span>端侧 WebGL2 · 60fps 离线</span>
            </>
          )}
        </button>

        {activeHistogram && (
          <div className="pc-mini-histogram" aria-label="RGB 直方图">
            <svg viewBox="0 0 96 30" preserveAspectRatio="none">
              <rect x="54" y="0" width="26" height="30" fill="rgba(251, 191, 36, 0.12)" />
              <polyline
                fill="none"
                stroke="rgba(248, 113, 113, 0.78)"
                strokeWidth="1.2"
                points={buildHistogramPolyline(activeHistogram.r, 96, 30)}
              />
              <polyline
                fill="none"
                stroke="rgba(74, 222, 128, 0.78)"
                strokeWidth="1.2"
                points={buildHistogramPolyline(activeHistogram.g, 96, 30)}
              />
              <polyline
                fill="none"
                stroke="rgba(96, 165, 250, 0.82)"
                strokeWidth="1.2"
                points={buildHistogramPolyline(activeHistogram.b, 96, 30)}
              />
            </svg>
          </div>
        )}
      </div>

      {/* Main Viewport */}
      <div className="pc-canvas-frame">
        {useDirectRemoteImage && activeVisualUrl ? (
          <img
            src={activeVisualUrl}
            alt={photo.name}
            className="pc-stage-media"
            draggable={false}
          />
        ) : (
          <canvas ref={canvasRef} className="pc-stage-media" />
        )}

        {holdingBefore && (
          <div className="pc-before-badge">
            <Eye size={13} />
            <span>原图对比中</span>
          </div>
        )}

        {isRenderingRemote && (
          <div className="pc-rendering-pill">
            <Loader2 size={14} className="pc-spin" />
            <span>家庭电脑 AI 精修渲染中…</span>
          </div>
        )}
      </div>

      <div className="pc-stage-caption">
        <div className="pc-file-meta">
          {photo.isRaw && <span className="pc-raw-badge">RAW</span>}
          <span className="pc-file-chip" title={photo.remotePath ?? photo.name}>
            {photo.isRaw && photo.rawExif ? formatRawExifBadge(photo.rawExif) : photo.name}
          </span>
        </div>
        <span className="pc-hint-text">
          {statusMessage || "长按画面随时对比原图"}
        </span>
      </div>
    </section>
  );
};

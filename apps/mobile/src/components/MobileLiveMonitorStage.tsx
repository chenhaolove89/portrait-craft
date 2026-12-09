import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  Camera,
  FlipHorizontal2,
  Grid3X3,
  HelpCircle,
  RefreshCw,
  ScanEye,
  Sun,
  X,
} from "lucide-react";
import {
  computeCanvasHistogramRgb,
  MobileWebglRenderer,
} from "../services/mobileWebgl";
import {
  captureVideoFrameDataUrl,
  enumerateUvcCameras,
  openUvcCameraStream,
  renderSimulatedZve10Frame,
} from "../services/uvcCameraMonitor";
import {
  createDefaultMonitorAssist,
  type MobileColorRecipe,
  type MobileHistogramRgb,
  type MonitorAssistSettings,
  type UvcCameraDevice,
} from "../types/mobile";

const SIMULATED_DEVICE_ID = "__sim_sony_zve10__";

interface MobileLiveMonitorStageProps {
  recipe: MobileColorRecipe;
  activePresetLabel: string | null;
  onCaptureFrame: (dataUrl: string, name: string) => void;
  onExitMonitor: () => void;
}

function buildHistogramPath(bins: number[], width: number, height: number): string {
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

export const MobileLiveMonitorStage: React.FC<MobileLiveMonitorStageProps> = ({
  recipe,
  activePresetLabel,
  onCaptureFrame,
  onExitMonitor,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const simCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const rendererRef = useRef<MobileWebglRenderer | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const recipeRef = useRef<MobileColorRecipe>(recipe);
  const assistRef = useRef<MonitorAssistSettings>(createDefaultMonitorAssist());

  const [devices, setDevices] = useState<UvcCameraDevice[]>([]);
  const [selectedDeviceId, setSelectedDeviceId] = useState<string>(SIMULATED_DEVICE_ID);
  const [streamSpec, setStreamSpec] = useState<string>("1280×720 · 30fps");
  const [assist, setAssist] = useState<MonitorAssistSettings>(() => createDefaultMonitorAssist());
  const [histogram, setHistogram] = useState<MobileHistogramRgb | null>(null);
  const [showGuide, setShowGuide] = useState(false);
  const [shutterFlash, setShutterFlash] = useState(false);
  const [errorText, setErrorText] = useState<string | null>(null);

  recipeRef.current = recipe;
  assistRef.current = assist;

  const stopActiveStream = useCallback(() => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
  }, []);

  const refreshDevices = useCallback(async () => {
    setErrorText(null);
    const list = await enumerateUvcCameras();
    setDevices(list);
    // Auto-select Sony ZV-E10 or external USB UVC device when plugged in.
    const preferred = list.find((d) => d.isSonyCamera) ?? list.find((d) => d.isExternalUvc);
    if (preferred) {
      setSelectedDeviceId(preferred.deviceId);
    }
  }, []);

  useEffect(() => {
    refreshDevices().catch(() => {
      // Fallback gracefully to simulated Sony ZV-E10 feed.
    });
    return () => {
      stopActiveStream();
      rendererRef.current?.dispose();
      rendererRef.current = null;
    };
  }, [refreshDevices, stopActiveStream]);

  // Connect selected physical UVC stream or simulated ZV-E10 feed.
  useEffect(() => {
    let cancelled = false;
    stopActiveStream();
    setErrorText(null);

    if (selectedDeviceId === SIMULATED_DEVICE_ID) {
      setStreamSpec("模拟 ZV-E10 · 1280×720 · 60fps");
      return;
    }

    openUvcCameraStream(selectedDeviceId)
      .then((opened) => {
        if (cancelled) {
          opened.stream.getTracks().forEach((t) => t.stop());
          return;
        }
        streamRef.current = opened.stream;
        setStreamSpec(`${opened.width}×${opened.height} · ${opened.fps}fps`);
        const video = videoRef.current;
        if (video) {
          video.srcObject = opened.stream;
          video.play().catch(() => {});
        }
      })
      .catch((err) => {
        if (cancelled) return;
        setErrorText(err instanceof Error ? err.message : "无法打开选中的相机/UVC 视频流");
        setSelectedDeviceId(SIMULATED_DEVICE_ID);
      });

    return () => {
      cancelled = true;
      stopActiveStream();
    };
  }, [selectedDeviceId, stopActiveStream]);

  // 60fps WebGL2 live rendering loop (applies active color recipe + focus peaking + zebra).
  useEffect(() => {
    let rafId = 0;
    let frameCount = 0;

    if (!simCanvasRef.current && typeof document !== "undefined") {
      const sim = document.createElement("canvas");
      sim.width = 1280;
      sim.height = 720;
      simCanvasRef.current = sim;
    }

    const tick = (now: number) => {
      const canvas = canvasRef.current;
      if (canvas) {
        if (!rendererRef.current) {
          rendererRef.current = new MobileWebglRenderer(canvas);
        }
        let source: HTMLVideoElement | HTMLCanvasElement | null = null;
        let srcW = 1280;
        let srcH = 720;

        if (selectedDeviceId === SIMULATED_DEVICE_ID) {
          const sim = simCanvasRef.current;
          if (sim) {
            renderSimulatedZve10Frame(sim, now);
            source = sim;
            srcW = sim.width;
            srcH = sim.height;
          }
        } else {
          const video = videoRef.current;
          if (video && video.readyState >= 2 && video.videoWidth > 0) {
            source = video;
            srcW = video.videoWidth;
            srcH = video.videoHeight;
          }
        }

        if (source) {
          if (canvas.width !== srcW || canvas.height !== srcH) {
            canvas.width = srcW;
            canvas.height = srcH;
          }
          rendererRef.current.setSource(source);
          rendererRef.current.render(recipeRef.current, {
            focusPeaking: assistRef.current.focusPeaking,
            zebra: assistRef.current.zebra,
          });
          frameCount += 1;
          if (frameCount % 12 === 0) {
            const hist = computeCanvasHistogramRgb(canvas);
            if (hist) setHistogram(hist);
          }
        }
      }
      rafId = window.requestAnimationFrame(tick);
    };

    rafId = window.requestAnimationFrame(tick);
    return () => {
      window.cancelAnimationFrame(rafId);
    };
  }, [selectedDeviceId]);

  const handleCapture = () => {
    const source =
      selectedDeviceId === SIMULATED_DEVICE_ID ? simCanvasRef.current : videoRef.current;
    if (!source) return;
    try {
      const { dataUrl } = captureVideoFrameDataUrl(source);
      const stamp = new Date().toTimeString().slice(0, 8).replace(/:/g, "");
      const prefix = selectedDeviceId === SIMULATED_DEVICE_ID ? "ZVE10_Sim" : "ZVE10_Live";
      onCaptureFrame(dataUrl, `${prefix}_${stamp}.jpg`);
      setShutterFlash(true);
      window.setTimeout(() => setShutterFlash(false), 180);
    } catch (err) {
      setErrorText(err instanceof Error ? err.message : "定格抓拍失败");
    }
  };

  const toggleAssist = (key: keyof MonitorAssistSettings) => {
    setAssist((prev) => ({ ...prev, [key]: !prev[key] }));
  };

  return (
    <section className="pc-stage pc-monitor-stage" aria-label="相机实时取景监视器">
      <video ref={videoRef} playsInline muted autoPlay className="pc-hidden-input" />

      {/* Top Live Monitor Telemetry Bar */}
      <div className="pc-monitor-topbar">
        <div className="pc-monitor-source">
          <span className="pc-live-dot" />
          <select
            aria-label="选择相机或 UVC 视频源"
            className="pc-monitor-select"
            value={selectedDeviceId}
            onChange={(e) => setSelectedDeviceId(e.target.value)}
          >
            {devices.map((dev) => (
              <option key={dev.deviceId} value={dev.deviceId}>
                {dev.isSonyCamera ? "[Sony] " : dev.isExternalUvc ? "[UVC] " : ""}
                {dev.label}
              </option>
            ))}
            <option value={SIMULATED_DEVICE_ID}>模拟索尼 ZV-E10 测试信号</option>
          </select>
          <button
            type="button"
            className="pc-icon-btn pc-icon-sm"
            onClick={() => refreshDevices()}
            title="重新扫描 USB UVC 相机"
            aria-label="重新扫描相机"
          >
            <RefreshCw size={14} />
          </button>
        </div>

        <div className="pc-monitor-right">
          {histogram && (
            <div className="pc-mini-histogram" aria-label="实时 RGB 直方图">
              <svg viewBox="0 0 96 30" preserveAspectRatio="none">
                <polyline
                  fill="none"
                  stroke="rgba(248, 113, 113, 0.8)"
                  strokeWidth="1.2"
                  points={buildHistogramPath(histogram.r, 96, 30)}
                />
                <polyline
                  fill="none"
                  stroke="rgba(74, 222, 128, 0.8)"
                  strokeWidth="1.2"
                  points={buildHistogramPath(histogram.g, 96, 30)}
                />
                <polyline
                  fill="none"
                  stroke="rgba(96, 165, 250, 0.85)"
                  strokeWidth="1.2"
                  points={buildHistogramPath(histogram.b, 96, 30)}
                />
              </svg>
            </div>
          )}
          <button
            type="button"
            className="pc-icon-btn pc-icon-sm"
            onClick={onExitMonitor}
            title="退出相机取景"
            aria-label="退出相机取景"
          >
            <X size={16} />
          </button>
        </div>
      </div>

      {/* Live WebGL2 Canvas Viewport */}
      <div className="pc-canvas-frame pc-monitor-frame">
        <canvas
          ref={canvasRef}
          className={`pc-stage-media ${assist.mirror ? "is-mirrored" : ""}`}
        />

        {assist.grid && (
          <div className="pc-grid-overlay" aria-hidden="true">
            <span className="pc-grid-v pc-grid-v1" />
            <span className="pc-grid-v pc-grid-v2" />
            <span className="pc-grid-h pc-grid-h1" />
            <span className="pc-grid-h pc-grid-h2" />
          </div>
        )}

        {shutterFlash && <div className="pc-shutter-flash" aria-hidden="true" />}

        <div className="pc-monitor-badge">
          <span>{streamSpec}</span>
          {activePresetLabel && <span>· {activePresetLabel}</span>}
        </div>
      </div>

      {errorText && <div className="pc-monitor-error">{errorText}</div>}

      {showGuide && (
        <div className="pc-zve10-guide">
          <strong>索尼 ZV-E10 接线提示：</strong>
          <span>① 单根 C 线：转盘拨到视频档 → MENU 打开「USB 流式传输」→ C 线插手机。</span>
          <span>② 拍照档通用：相机 Micro-HDMI 接微型 C 口采集头插手机（全档位 1080p）。</span>
        </div>
      )}

      {/* Assist Controls + Shutter Freeze Capture */}
      <div className="pc-monitor-controls">
        <div className="pc-assist-group">
          <button
            type="button"
            className={`pc-assist-chip ${assist.focusPeaking ? "is-on" : ""}`}
            onClick={() => toggleAssist("focusPeaking")}
          >
            <ScanEye size={13} />
            <span>峰值对焦</span>
          </button>
          <button
            type="button"
            className={`pc-assist-chip ${assist.zebra ? "is-on" : ""}`}
            onClick={() => toggleAssist("zebra")}
          >
            <Sun size={13} />
            <span>斑马纹</span>
          </button>
          <button
            type="button"
            className={`pc-assist-chip ${assist.grid ? "is-on" : ""}`}
            onClick={() => toggleAssist("grid")}
          >
            <Grid3X3 size={13} />
            <span>九宫格</span>
          </button>
          <button
            type="button"
            className={`pc-assist-chip ${assist.mirror ? "is-on" : ""}`}
            onClick={() => toggleAssist("mirror")}
          >
            <FlipHorizontal2 size={13} />
            <span>镜像</span>
          </button>
        </div>

        <div className="pc-monitor-actions">
          <button
            type="button"
            className="pc-shutter-btn"
            onClick={handleCapture}
            title="定格抓拍当前画面并加入胶片条"
          >
            <Camera size={16} />
            <span>定格抓拍</span>
          </button>
          <button
            type="button"
            className={`pc-icon-btn pc-icon-sm ${showGuide ? "is-connected" : ""}`}
            onClick={() => setShowGuide((v) => !v)}
            title="ZV-E10 接线说明"
            aria-label="ZV-E10 接线说明"
          >
            <HelpCircle size={15} />
          </button>
        </div>
      </div>
    </section>
  );
};

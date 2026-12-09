import React, { useEffect, useRef, useState } from "react";
import { Camera, ImagePlus, Loader2, X } from "lucide-react";

interface BarcodeDetectorLike {
  detect(source: ImageBitmapSource): Promise<Array<{ rawValue?: string }>>;
}

interface BarcodeDetectorCtor {
  new (options?: { formats?: string[] }): BarcodeDetectorLike;
}

function getBarcodeDetectorCtor(): BarcodeDetectorCtor | null {
  if (typeof window === "undefined") return null;
  const candidate = (window as unknown as { BarcodeDetector?: BarcodeDetectorCtor })
    .BarcodeDetector;
  return typeof candidate === "function" ? candidate : null;
}

function extractPairingCode(raw: string): string | null {
  const trimmed = raw.trim();
  if (trimmed.startsWith("PCM2:") || trimmed.startsWith("PCM1:")) {
    return trimmed;
  }
  return null;
}

interface QrPairingScannerProps {
  onDetected: (code: string) => void;
  onCancel: () => void;
}

export const QrPairingScanner: React.FC<QrPairingScannerProps> = ({
  onDetected,
  onCancel,
}) => {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [statusText, setStatusText] = useState("正在启动后置摄像头扫码…");
  const [errorText, setErrorText] = useState<string | null>(null);
  const [cameraReady, setCameraReady] = useState(false);

  const detectorCtor = getBarcodeDetectorCtor();

  useEffect(() => {
    if (!detectorCtor) {
      setErrorText("当前 WebView/浏览器未内置 BarcodeDetector，请直接复制粘贴电脑端 PCM2 配对码。");
      setStatusText("不支持实时摄像头扫码");
      return;
    }
    if (typeof navigator === "undefined" || !navigator.mediaDevices?.getUserMedia) {
      setErrorText("无法访问手机摄像头权限，请检查系统相机授权或直接粘贴配对码。");
      return;
    }

    let cancelled = false;
    let stream: MediaStream | null = null;
    let timerId: number | null = null;
    const detector = new detectorCtor({ formats: ["qr_code"] });

    const stopAll = () => {
      if (timerId !== null) {
        window.clearInterval(timerId);
        timerId = null;
      }
      if (stream) {
        for (const track of stream.getTracks()) {
          track.stop();
        }
        stream = null;
      }
    };

    navigator.mediaDevices
      .getUserMedia({
        video: { facingMode: { ideal: "environment" }, width: { ideal: 1280 } },
        audio: false,
      })
      .then(async (mediaStream) => {
        if (cancelled) {
          for (const t of mediaStream.getTracks()) t.stop();
          return;
        }
        stream = mediaStream;
        const video = videoRef.current;
        if (!video) return;
        video.srcObject = mediaStream;
        await video.play();
        if (cancelled) return;
        setCameraReady(true);
        setStatusText("请对准家庭电脑上的 PCM2 / PCM1 二维码");

        timerId = window.setInterval(async () => {
          if (cancelled || !videoRef.current || videoRef.current.readyState < 2) return;
          try {
            const results = await detector.detect(videoRef.current);
            for (const item of results) {
              if (!item.rawValue) continue;
              const matched = extractPairingCode(item.rawValue);
              if (matched) {
                cancelled = true;
                stopAll();
                onDetected(matched);
                return;
              }
            }
          } catch {
            // Ignore transient frame decoding errors.
          }
        }, 280);
      })
      .catch((err) => {
        if (cancelled) return;
        const msg = err instanceof Error ? err.message : String(err);
        setErrorText(`启动摄像头失败：${msg}`);
      });

    return () => {
      cancelled = true;
      stopAll();
    };
  }, [detectorCtor, onDetected]);

  const handlePickQrImage = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;
    if (!detectorCtor) {
      setErrorText("当前运行环境不支持图像二维码识别，请直接粘贴 PCM2 配对码。");
      return;
    }
    setErrorText(null);
    setStatusText("正在识别截图中的配对二维码…");
    try {
      const detector = new detectorCtor({ formats: ["qr_code"] });
      const bitmap = await createImageBitmap(file);
      try {
        const results = await detector.detect(bitmap);
        for (const item of results) {
          if (!item.rawValue) continue;
          const matched = extractPairingCode(item.rawValue);
          if (matched) {
            onDetected(matched);
            return;
          }
        }
        setErrorText("图片中未识别到有效的 PCM2 / PCM1 配对二维码。");
      } finally {
        bitmap.close();
      }
    } catch (err) {
      setErrorText(`识别图片二维码失败：${err instanceof Error ? err.message : String(err)}`);
    }
  };

  return (
    <div className="pc-qr-scanner">
      <div className="pc-qr-head">
        <span className="pc-qr-title">
          <Camera size={14} />
          <span>{statusText}</span>
        </span>
        <button type="button" className="pc-icon-btn pc-icon-btn-sm" onClick={onCancel} aria-label="取消扫码">
          <X size={15} />
        </button>
      </div>

      {detectorCtor && !errorText && (
        <div className="pc-qr-viewport">
          <video ref={videoRef} playsInline muted className="pc-qr-video" />
          <div className="pc-qr-reticle" aria-hidden="true" />
          {!cameraReady && (
            <div className="pc-qr-loading">
              <Loader2 size={18} className="pc-spin" />
              <span>唤醒摄像头中…</span>
            </div>
          )}
        </div>
      )}

      {errorText && <div className="pc-feedback pc-feedback-error">{errorText}</div>}

      <div className="pc-qr-actions">
        <button
          type="button"
          className="pc-btn pc-btn-secondary pc-btn-sm"
          onClick={() => fileInputRef.current?.click()}
          disabled={!detectorCtor}
        >
          <ImagePlus size={14} />
          <span>从相册选二维码图</span>
        </button>
        <input
          ref={fileInputRef}
          type="file"
          accept="image/*"
          style={{ display: "none" }}
          onChange={handlePickQrImage}
        />
      </div>
    </div>
  );
};

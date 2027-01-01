import { t } from "../i18n";
/** USB UVC camera discovery (Sony ZV-E10 / HDMI capture cards) & live monitor helpers. */

import type { UvcCameraDevice } from "../types/mobile";

const SONY_CAMERA_RE = /zv-?e10|sony|alpha|ilce|imaging/i;
const EXTERNAL_UVC_RE =
  /usb|uvc|hdmi|capture|cam\s*link|elgato|ms2109|ms2130|zv-?e10|sony|canon|nikon|fuji/i;

export function classifyVideoDevice(
  device: Pick<MediaDeviceInfo, "deviceId" | "label">,
  index: number,
): UvcCameraDevice {
  const rawLabel = (device.label || "").trim();
  const label = rawLabel || t("uvc.device", { index: index + 1 });
  const isSonyCamera = SONY_CAMERA_RE.test(rawLabel);
  const isExternalUvc = isSonyCamera || EXTERNAL_UVC_RE.test(rawLabel);
  return {
    deviceId: device.deviceId,
    label,
    isExternalUvc,
    isSonyCamera,
  };
}

/** Rank Sony cameras first, then generic USB/HDMI UVC capture devices, then built-in cameras. */
export function sortUvcDevicesFirst(devices: UvcCameraDevice[]): UvcCameraDevice[] {
  return [...devices].sort((a, b) => {
    const score = (item: UvcCameraDevice) =>
      (item.isSonyCamera ? 2 : 0) + (item.isExternalUvc ? 1 : 0);
    const diff = score(b) - score(a);
    if (diff !== 0) return diff;
    return a.label.localeCompare(b.label);
  });
}

/** Enumerate available video inputs, prioritizing Sony ZV-E10 and USB UVC capture cards. */
export async function enumerateUvcCameras(): Promise<UvcCameraDevice[]> {
  if (typeof navigator === "undefined" || !navigator.mediaDevices?.enumerateDevices) {
    return [];
  }

  // Request a transient stream once so browsers reveal full USB device labels (e.g. "ZV-E10").
  if (navigator.mediaDevices.getUserMedia) {
    try {
      const probe = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
      probe.getTracks().forEach((track) => track.stop());
    } catch {
      // Permission denied or no physical camera attached; fall through to whatever labels exist.
    }
  }

  const all = await navigator.mediaDevices.enumerateDevices();
  const videos = all
    .filter((item) => item.kind === "videoinput")
    .map((item, idx) => classifyVideoDevice(item, idx));
  return sortUvcDevicesFirst(videos);
}

export interface OpenedUvcStream {
  stream: MediaStream;
  width: number;
  height: number;
  fps: number;
  label: string;
}

/** Open a UVC / camera stream preferring 1080p60 while gracefully negotiating down (e.g. ZV-E10 720p30). */
export async function openUvcCameraStream(deviceId?: string): Promise<OpenedUvcStream> {
  if (typeof navigator === "undefined" || !navigator.mediaDevices?.getUserMedia) {
    throw new Error(t("uvc.unsupported"));
  }

  const videoConstraints: MediaTrackConstraints = {
    ...(deviceId ? { deviceId: { exact: deviceId } } : {}),
    width: { ideal: 1920 },
    height: { ideal: 1080 },
    frameRate: { ideal: 60 },
  };

  const stream = await navigator.mediaDevices.getUserMedia({
    video: videoConstraints,
    audio: false,
  });
  const track = stream.getVideoTracks()[0];
  const settings = track?.getSettings?.() ?? {};
  return {
    stream,
    width: settings.width ?? 1280,
    height: settings.height ?? 720,
    fps: Math.round(settings.frameRate ?? 30),
    label: track?.label || t("uvc.camera"),
  };
}

/** Capture one full-quality JPEG still frame from the live monitor source into the filmstrip. */
export function captureVideoFrameDataUrl(
  source: HTMLVideoElement | HTMLCanvasElement,
): { dataUrl: string; width: number; height: number } {
  const width =
    "videoWidth" in source ? source.videoWidth || 1280 : source.width || 1280;
  const height =
    "videoHeight" in source ? source.videoHeight || 720 : source.height || 720;

  const offscreen = document.createElement("canvas");
  offscreen.width = Math.max(1, width);
  offscreen.height = Math.max(1, height);
  const ctx = offscreen.getContext("2d");
  if (!ctx) {
    throw new Error(t("uvc.canvas"));
  }
  ctx.drawImage(source, 0, 0, offscreen.width, offscreen.height);
  return {
    dataUrl: offscreen.toDataURL("image/jpeg", 0.94),
    width: offscreen.width,
    height: offscreen.height,
  };
}

let simPortraitImg: HTMLImageElement | null = null;
let simPortraitRequested = false;

function getSimulatedPortraitImage(): HTMLImageElement | null {
  if (typeof Image === "undefined") return null;
  if (!simPortraitRequested) {
    simPortraitRequested = true;
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      simPortraitImg = img;
    };
    img.src = "/assets/sample-portrait.jpg";
  }
  return simPortraitImg && simPortraitImg.complete && simPortraitImg.naturalWidth > 0
    ? simPortraitImg
    : null;
}

/**
 * Draw an animated studio portrait live-monitor preview when no physical camera is plugged in.
 * Uses the real studio portrait sample with gentle handheld breathing motion, softbox specular
 * highlight (for zebra check), and crisp optical corner marks (for focus peaking).
 */
export function renderSimulatedZve10Frame(canvas: HTMLCanvasElement, tickMs: number): void {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const w = canvas.width;
  const h = canvas.height;
  const phase = tickMs * 0.0011;
  const driftX = Math.sin(phase) * (w * 0.011);
  const driftY = Math.cos(phase * 0.72) * (h * 0.009);

  // Neutral darkroom obsidian backdrop.
  ctx.fillStyle = "#0b0c0e";
  ctx.fillRect(0, 0, w, h);

  const portrait = getSimulatedPortraitImage();
  if (portrait) {
    const scale = Math.max((w * 1.06) / portrait.naturalWidth, (h * 1.06) / portrait.naturalHeight);
    const drawW = portrait.naturalWidth * scale;
    const drawH = portrait.naturalHeight * scale;
    const dx = (w - drawW) / 2 + driftX;
    const dy = (h - drawH) * 0.32 + driftY;
    ctx.drawImage(portrait, dx, dy, drawW, drawH);

    // Subtle studio vignette framing.
    const vig = ctx.createRadialGradient(w * 0.5, h * 0.45, Math.min(w, h) * 0.25, w * 0.5, h * 0.5, Math.max(w, h) * 0.68);
    vig.addColorStop(0, "rgba(0, 0, 0, 0)");
    vig.addColorStop(1, "rgba(6, 7, 9, 0.36)");
    ctx.fillStyle = vig;
    ctx.fillRect(0, 0, w, h);
  } else {
    // Clean darkroom optical reticle fallback while the portrait asset decodes.
    const bg = ctx.createRadialGradient(w * 0.5, h * 0.45, 20, w * 0.5, h * 0.5, Math.max(w, h) * 0.65);
    bg.addColorStop(0, "#1c1e24");
    bg.addColorStop(1, "#0a0b0d");
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, w, h);

    ctx.strokeStyle = "rgba(214, 184, 141, 0.42)";
    ctx.lineWidth = 1.5;
    const r = Math.min(w, h) * 0.14;
    ctx.beginPath();
    ctx.arc(w * 0.5 + driftX, h * 0.5 + driftY, r, 0, Math.PI * 2);
    ctx.stroke();
  }

  // Subtle top-left studio key-light specular spot (reaches >95% luma at core for Zebra testing).
  const keyX = w * 0.14 + driftX * 0.6;
  const keyY = h * 0.18 + driftY * 0.6;
  const softbox = ctx.createRadialGradient(keyX, keyY, 4, keyX, keyY, Math.min(w, h) * 0.12);
  softbox.addColorStop(0, "rgba(255, 252, 245, 0.98)");
  softbox.addColorStop(0.28, "rgba(234, 210, 171, 0.48)");
  softbox.addColorStop(1, "rgba(214, 184, 141, 0)");
  ctx.fillStyle = softbox;
  ctx.fillRect(0, 0, w, h);

  // Subtle Sony-style optical eye-AF corner brackets in warm champagne.
  const afW = Math.min(w, h) * 0.24;
  const afH = afW * 1.12;
  const afX = w * 0.5 - afW * 0.5 + driftX;
  const afY = h * 0.36 - afH * 0.45 + driftY;
  const corner = Math.max(10, afW * 0.14);
  ctx.strokeStyle = "rgba(234, 210, 171, 0.72)";
  ctx.lineWidth = 1.75;
  ctx.beginPath();
  ctx.moveTo(afX, afY + corner); ctx.lineTo(afX, afY); ctx.lineTo(afX + corner, afY);
  ctx.moveTo(afX + afW - corner, afY); ctx.lineTo(afX + afW, afY); ctx.lineTo(afX + afW, afY + corner);
  ctx.moveTo(afX, afY + afH - corner); ctx.lineTo(afX, afY + afH); ctx.lineTo(afX + corner, afY + afH);
  ctx.moveTo(afX + afW - corner, afY + afH); ctx.lineTo(afX + afW, afY + afH); ctx.lineTo(afX + afW, afY + afH - corner);
  ctx.stroke();
}

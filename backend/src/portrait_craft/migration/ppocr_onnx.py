"""Pure ONNX Runtime (CUDA / CPU) Chinese+English PP-OCRv4 engine for retouch panel screenshots.

Runs Apache-2.0 PaddleOCR PP-OCRv4 (`ch_PP-OCRv4_det_infer.onnx` + `ch_PP-OCRv4_rec_infer.onnx`)
directly on Portrait Craft's existing `onnxruntime-gpu` / `onnxruntime` runtime with zero extra
third-party Python dependencies (never overwrites `onnxruntime-gpu` or `opencv-contrib-python`).
"""

from __future__ import annotations

import hashlib
import math
import os
import threading
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from portrait_craft.ai_runtime.cuda_loader import preload_nvidia_cuda_runtime

PPOCR_DET_FILENAME = "ch_PP-OCRv4_det_infer.onnx"
PPOCR_DET_SHA256 = "d2a7720d45a54257208b1e13e36a8479894cb74155a5efe29462512d42f49da9"
PPOCR_DET_URLS: tuple[str, ...] = (
    "https://huggingface.co/SWHL/RapidOCR/resolve/main/PP-OCRv4/ch_PP-OCRv4_det_infer.onnx",
    "https://hf-mirror.com/SWHL/RapidOCR/resolve/main/PP-OCRv4/ch_PP-OCRv4_det_infer.onnx",
)

PPOCR_REC_FILENAME = "ch_PP-OCRv4_rec_infer.onnx"
PPOCR_REC_SHA256 = "48fc40f24f6d2a207a2b1091d3437eb3cc3eb6b676dc3ef9c37384005483683b"
PPOCR_REC_URLS: tuple[str, ...] = (
    "https://huggingface.co/SWHL/RapidOCR/resolve/main/PP-OCRv4/ch_PP-OCRv4_rec_infer.onnx",
    "https://hf-mirror.com/SWHL/RapidOCR/resolve/main/PP-OCRv4/ch_PP-OCRv4_rec_infer.onnx",
)


@dataclass(slots=True)
class OcrTextSpan:
    text: str
    confidence: float
    box: tuple[int, int, int, int]  # (x0, y0, x1, y1)


def _default_ppocr_cache_dir() -> Path:
    explicit = os.environ.get("PORTRAIT_CRAFT_MODELS_DIR", "").strip()
    if explicit:
        return Path(explicit).expanduser() / "ppocr_v4"
    if os.name == "nt":
        local_app = os.environ.get("LOCALAPPDATA", "").strip()
        if local_app:
            return Path(local_app) / "PortraitCraft" / "models" / "ppocr_v4"
    return Path.home() / ".cache" / "portrait-craft" / "models" / "ppocr_v4"


def _verify_sha256(path: Path, expected: str) -> bool:
    if not path.is_file():
        return False
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return digest == expected.lower()


def ensure_ppocr_v4_weights(
    cache_dir: Path | None = None,
    *,
    allow_download: bool = True,
    timeout: float = 25.0,
) -> tuple[Path, Path] | None:
    """Locate or download SHA-256 verified Apache-2.0 PP-OCRv4 det+rec ONNX weights (~14.9 MB total)."""
    target_dir = Path(cache_dir) if cache_dir is not None else _default_ppocr_cache_dir()
    det_path = target_dir / PPOCR_DET_FILENAME
    rec_path = target_dir / PPOCR_REC_FILENAME

    if _verify_sha256(det_path, PPOCR_DET_SHA256) and _verify_sha256(rec_path, PPOCR_REC_SHA256):
        return det_path, rec_path
    if not allow_download:
        return None

    target_dir.mkdir(parents=True, exist_ok=True)
    for dest, expected_sha, urls in (
        (det_path, PPOCR_DET_SHA256, PPOCR_DET_URLS),
        (rec_path, PPOCR_REC_SHA256, PPOCR_REC_URLS),
    ):
        if _verify_sha256(dest, expected_sha):
            continue
        downloaded = False
        for url in urls:
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "PortraitCraft/0.3"})
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    blob = resp.read()
                if hashlib.sha256(blob).hexdigest() == expected_sha:
                    tmp = dest.with_suffix(".tmp")
                    tmp.write_bytes(blob)
                    tmp.replace(dest)
                    downloaded = True
                    break
            except Exception:
                continue
        if not downloaded:
            return None
    return det_path, rec_path


class NativePpOcrV4Engine:
    """Thread-safe native ONNX Runtime (CUDA/CPU) PP-OCRv4 text detector & recognizer."""

    def __init__(self, cache_dir: Path | None = None) -> None:
        self._cache_dir = cache_dir
        self._lock = threading.Lock()
        self._det_sess: Any = None
        self._rec_sess: Any = None
        self._det_input: str = ""
        self._rec_input: str = ""
        self._vocab: list[str] = []
        self._provider: str = "CPUExecutionProvider"

    def _ensure_loaded(self, *, allow_download: bool) -> bool:
        if self._det_sess is not None and self._rec_sess is not None:
            return True
        paths = ensure_ppocr_v4_weights(self._cache_dir, allow_download=allow_download)
        if paths is None:
            return False
        det_path, rec_path = paths
        preload_nvidia_cuda_runtime()
        import onnxruntime as ort

        avail = ort.get_available_providers()
        providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in avail] or [
            "CPUExecutionProvider"
        ]
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        det_s = ort.InferenceSession(str(det_path), sess_options=opts, providers=providers)
        rec_s = ort.InferenceSession(str(rec_path), sess_options=opts, providers=providers)

        raw_chars = rec_s.get_modelmeta().custom_metadata_map.get("character", "")
        char_lines = raw_chars.splitlines()
        if len(char_lines) < 1000:
            return False
        # Index 0 is CTC blank; 1..N are dictionary chars; N+1 is space ' '
        self._vocab = ["", *char_lines, " "]
        self._det_sess = det_s
        self._rec_sess = rec_s
        self._det_input = det_s.get_inputs()[0].name
        self._rec_input = rec_s.get_inputs()[0].name
        active_p = det_s.get_providers()
        self._provider = active_p[0] if active_p else "CPUExecutionProvider"
        return True

    @property
    def provider(self) -> str:
        return self._provider

    def recognize(
        self,
        rgb: NDArray[np.uint8],
        *,
        allow_download: bool = True,
    ) -> tuple[str, list[OcrTextSpan]] | None:
        """Detect and recognize horizontal UI panel text lines sorted into row-aligned pairs."""
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.size == 0:
            return None
        with self._lock:
            if not self._ensure_loaded(allow_download=allow_download):
                return None
            det_sess = self._det_sess
            rec_sess = self._rec_sess
            det_in = self._det_input
            rec_in = self._rec_input
            vocab = self._vocab

        h, w = rgb.shape[:2]
        # PaddleOCR DBNet expects BGR normalized by ImageNet mean/std on 32-aligned dimensions
        max_side = 1280
        scale = min(1.0, max_side / float(max(h, w))) if max(h, w) > max_side else 1.0
        nh = max(32, int(round((h * scale) / 32.0)) * 32)
        nw = max(32, int(round((w * scale) / 32.0)) * 32)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)

        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)
        det_tensor = ((resized.astype(np.float32) / 255.0 - mean) / std).transpose(2, 0, 1)[None, ...]
        det_tensor = np.ascontiguousarray(det_tensor, dtype=np.float32)

        prob_map = np.asarray(det_sess.run(None, {det_in: det_tensor})[0], dtype=np.float32)[0, 0]
        bit_mask = (prob_map >= 0.28).astype(np.uint8) * 255
        contours, _ = cv2.findContours(bit_mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

        sx = w / float(nw)
        sy = h / float(nh)
        raw_boxes: list[tuple[int, int, int, int]] = []
        for cnt in contours:
            if len(cnt) < 4:
                continue
            bx, by, bw, bh = cv2.boundingRect(cnt)
            if bw < 5 or bh < 5:
                continue
            mean_score = float(prob_map[by : by + bh, bx : bx + bw].mean())
            if mean_score < 0.42:
                continue
            # Unclip DBNet shrunken text core proportionally to box height
            pad_y = max(2, int(round(bh * 0.42)))
            pad_x = max(3, int(round(bh * 0.55)))
            x0 = max(0, int(math.floor((bx - pad_x) * sx)))
            y0 = max(0, int(math.floor((by - pad_y) * sy)))
            x1 = min(w, int(math.ceil((bx + bw + pad_x) * sx)))
            y1 = min(h, int(math.ceil((by + bh + pad_y) * sy)))
            if (x1 - x0) >= 6 and (y1 - y0) >= 6:
                raw_boxes.append((x0, y0, x1, y1))

        if not raw_boxes:
            return "", []

        spans: list[OcrTextSpan] = []
        for x0, y0, x1, y1 in raw_boxes:
            crop_bgr = bgr[y0:y1, x0:x1]
            ch, cw = crop_bgr.shape[:2]
            if ch > cw * 1.6 and ch >= 24:
                crop_bgr = cv2.rotate(crop_bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
                ch, cw = crop_bgr.shape[:2]
            target_h = 48
            target_w = max(32, min(960, int(math.ceil(target_h * (cw / float(max(1, ch)))))))
            rec_img = cv2.resize(crop_bgr, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
            rec_tensor = ((rec_img.astype(np.float32) / 255.0 - 0.5) / 0.5).transpose(2, 0, 1)[None, ...]
            rec_tensor = np.ascontiguousarray(rec_tensor, dtype=np.float32)

            probs = np.asarray(rec_sess.run(None, {rec_in: rec_tensor})[0], dtype=np.float32)[0]
            best_ids = np.argmax(probs, axis=-1)
            best_probs = np.max(probs, axis=-1)

            chars: list[str] = []
            confs: list[float] = []
            prev = 0
            for cid, cprob in zip(best_ids.tolist(), best_probs.tolist(), strict=False):
                if cid > 0 and cid != prev and cid < len(vocab):
                    chars.append(vocab[cid])
                    confs.append(float(cprob))
                prev = cid
            txt = "".join(chars).strip()
            avg_conf = float(sum(confs) / len(confs)) if confs else 0.0
            if txt and avg_conf >= 0.48:
                spans.append(OcrTextSpan(text=txt, confidence=round(avg_conf, 3), box=(x0, y0, x1, y1)))

        if not spans:
            return "", []

        # Group spans on the same horizontal UI row (vertical center within 0.55 * median box height)
        med_h = float(np.median([s.box[3] - s.box[1] for s in spans]))
        row_tol = max(8.0, med_h * 0.58)
        spans_sorted_y = sorted(spans, key=lambda s: (0.5 * (s.box[1] + s.box[3]), s.box[0]))
        rows: list[list[OcrTextSpan]] = []
        for sp in spans_sorted_y:
            cy = 0.5 * (sp.box[1] + sp.box[3])
            if rows:
                prev_cy = float(np.mean([0.5 * (it.box[1] + it.box[3]) for it in rows[-1]]))
                if abs(cy - prev_cy) <= row_tol:
                    rows[-1].append(sp)
                    continue
            rows.append([sp])

        lines: list[str] = []
        ordered_spans: list[OcrTextSpan] = []
        for row in rows:
            row.sort(key=lambda s: s.box[0])
            ordered_spans.extend(row)
            lines.append(" ".join(it.text for it in row))

        return "\n".join(lines), ordered_spans


_GLOBAL_PPOCR_ENGINE: NativePpOcrV4Engine | None = None
_GLOBAL_PPOCR_LOCK = threading.Lock()


def get_native_ppocr_engine() -> NativePpOcrV4Engine:
    global _GLOBAL_PPOCR_ENGINE
    with _GLOBAL_PPOCR_LOCK:
        if _GLOBAL_PPOCR_ENGINE is None:
            _GLOBAL_PPOCR_ENGINE = NativePpOcrV4Engine()
        return _GLOBAL_PPOCR_ENGINE

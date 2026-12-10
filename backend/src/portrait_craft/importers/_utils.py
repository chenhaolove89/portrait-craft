"""Security-hardened XML parser, PCHIP curve resampler, and shared math helpers."""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

try:  # Optional hardened XML library; we enforce strict DTD/entity rejection either way.
    import defusedxml.ElementTree as _defused_et  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - fallback guarded by explicit DTD/entity ban below
    _defused_et = None

try:
    from scipy.interpolate import PchipInterpolator as _PchipInterpolator
except ImportError:  # pragma: no cover - pure-numpy fallback available below
    _PchipInterpolator = None

MAX_XML_BYTES = 4_000_000
MAX_XML_DEPTH = 64
MAX_XML_ELEMENTS = 50_000

_FORBIDDEN_XML_DECL = re.compile(
    rb"<!\s*(DOCTYPE|ENTITY|ELEMENT|ATTLIST)\b",
    re.IGNORECASE,
)

# Physical Mired temperature conversion aligned identically with frontend kelvinScale.ts
_MIRED_REF = 1.0 / 5500.0
_MIRED_WARM = 1.0 / 9500.0
_MIRED_SPAN = _MIRED_REF - _MIRED_WARM
_SCALE_AT_WARM = 0.85

IDENTITY_CURVE: tuple[float, float, float, float, float] = (0.0, 0.25, 0.5, 0.75, 1.0)


def utc_now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def clamp(value: float, low: float, high: float) -> float:
    if not math.isfinite(value):
        return low
    return max(low, min(high, value))


def round4(value: float) -> float:
    return round(float(value), 4)


def kelvin_to_relative_temp(kelvin: float) -> float:
    """Convert absolute Kelvin (2000K..50000K) to normalized [-0.85, +0.85] relative temp."""
    k = clamp(kelvin, 2000.0, 50000.0)
    norm = (_MIRED_REF - 1.0 / k) / _MIRED_SPAN
    return round4(clamp(norm * _SCALE_AT_WARM, -0.85, 0.85))


def clean_preset_name(raw: str | None, fallback_filename: str | None, default: str) -> str:
    """Derive a clean, length-bounded preset name from metadata or filename."""
    if raw and raw.strip():
        cleaned = " ".join(raw.strip().split())
        if cleaned:
            return cleaned[:60]
    if fallback_filename:
        stem = Path(fallback_filename.replace("\\", "/")).stem.strip()
        if stem:
            return stem[:60]
    return default[:60]


def safe_source_filename(filename: str | None) -> str | None:
    if not filename:
        return None
    base = Path(filename.replace("\\", "/")).name.strip()
    return base[:160] if base else None


def safe_parse_xml(data: bytes | str, *, max_bytes: int = MAX_XML_BYTES) -> ET.Element:
    """Parse XML while strictly blocking XXE, external entities, DTDs, and XML bombs."""
    raw = data.encode("utf-8", errors="strict") if isinstance(data, str) else bytes(data)
    if not raw or not raw.strip():
        raise ValueError("XML 预设文件内容为空。")
    if len(raw) > max_bytes:
        raise ValueError(f"XML 预设文件超过 {max_bytes // 1_000_000} MB 安全限制。")

    # Strip UTF-8 BOM if present
    if raw.startswith(b"\xef\xbb\xbf"):
        raw = raw[3:]

    if _FORBIDDEN_XML_DECL.search(raw):
        raise ValueError("出于安全防护，已拦截包含 DOCTYPE 或实体声明（XXE 风险）的 XML 文件。")

    try:
        root = _defused_et.fromstring(raw) if _defused_et is not None else ET.fromstring(raw)
    except Exception as exc:
        raise ValueError(f"XML 语法无法解析：{exc}") from exc

    # Verify element count & nesting depth to guard against malformed deep trees
    total = 0
    stack: list[tuple[ET.Element, int]] = [(root, 1)]
    while stack:
        elem, depth = stack.pop()
        total += 1
        if depth > MAX_XML_DEPTH:
            raise ValueError("XML 嵌套层级过深，已出于安全限制拒绝解析。")
        if total > MAX_XML_ELEMENTS:
            raise ValueError("XML 节点数量超过安全上限，已拒绝解析。")
        for child in elem:
            stack.append((child, depth + 1))

    return root


def _pchip_fallback_eval(
    xs: np.ndarray, ys: np.ndarray, sample_xs: np.ndarray
) -> np.ndarray:
    """Fritsch-Carlson monotone piecewise cubic Hermite interpolation (pure NumPy fallback)."""
    n = len(xs)
    if n == 2:
        return np.interp(sample_xs, xs, ys)
    h = np.diff(xs)
    delta = np.diff(ys) / h
    d = np.zeros(n, dtype=np.float64)
    for k in range(1, n - 1):
        if delta[k - 1] * delta[k] > 0:
            w1 = 2.0 * h[k] + h[k - 1]
            w2 = h[k] + 2.0 * h[k - 1]
            d[k] = (w1 + w2) / (w1 / delta[k - 1] + w2 / delta[k])
        else:
            d[k] = 0.0
    # Endpoints
    d0 = ((2.0 * h[0] + h[1]) * delta[0] - h[0] * delta[1]) / (h[0] + h[1])
    if d0 * delta[0] <= 0:
        d0 = 0.0
    elif delta[0] * delta[1] < 0 and abs(d0) > abs(3.0 * delta[0]):
        d0 = 3.0 * delta[0]
    d[0] = d0

    dn = ((2.0 * h[-1] + h[-2]) * delta[-1] - h[-1] * delta[-2]) / (h[-1] + h[-2])
    if dn * delta[-1] <= 0:
        dn = 0.0
    elif delta[-1] * delta[-2] < 0 and abs(dn) > abs(3.0 * delta[-1]):
        dn = 3.0 * delta[-1]
    d[-1] = dn

    out = np.empty_like(sample_xs, dtype=np.float64)
    for idx, x in enumerate(sample_xs):
        if x <= xs[0]:
            out[idx] = ys[0]
            continue
        if x >= xs[-1]:
            out[idx] = ys[-1]
            continue
        k = int(np.searchsorted(xs, x, side="right")) - 1
        k = max(0, min(k, n - 2))
        t = (x - xs[k]) / h[k]
        h00 = (2.0 * t**3) - (3.0 * t**2) + 1.0
        h10 = (t**3) - (2.0 * t**2) + t
        h01 = (-2.0 * t**3) + (3.0 * t**2)
        h11 = (t**3) - (t**2)
        out[idx] = h00 * ys[k] + h10 * h[k] * d[k] + h01 * ys[k + 1] + h11 * h[k] * d[k + 1]
    return out


def resample_curve_pchip(
    points: list[tuple[float, float]],
    *,
    domain_max: float = 255.0,
) -> tuple[float, float, float, float, float]:
    """Resample an arbitrary curve anchor list to Portrait Craft's 5-point curve via PCHIP."""
    if len(points) < 2:
        raise ValueError("曲线锚点少于 2 个，无法插值。")
    if domain_max <= 0:
        raise ValueError("曲线域上限必须大于 0。")

    normalized = [
        (clamp(x / domain_max, 0.0, 1.0), clamp(y / domain_max, 0.0, 1.0))
        for x, y in points
        if math.isfinite(x) and math.isfinite(y)
    ]
    if len(normalized) < 2:
        raise ValueError("有效曲线锚点少于 2 个。")

    normalized.sort(key=lambda item: item[0])

    # Merge duplicate / near-duplicate x coordinates to keep x strictly increasing for PCHIP
    xs_clean: list[float] = []
    ys_clean: list[float] = []
    for x, y in normalized:
        if xs_clean and abs(x - xs_clean[-1]) < 1e-6:
            ys_clean[-1] = (ys_clean[-1] + y) * 0.5
        else:
            xs_clean.append(x)
            ys_clean.append(y)

    if len(xs_clean) < 2:
        val = round4(clamp(ys_clean[0], 0.0, 1.0))
        return (val, val, val, val, val)

    xs_arr = np.asarray(xs_clean, dtype=np.float64)
    ys_arr = np.asarray(ys_clean, dtype=np.float64)
    targets = np.asarray([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float64)

    if len(xs_clean) == 2:
        sampled = np.interp(targets, xs_arr, ys_arr)
    elif _PchipInterpolator is not None:
        interp = _PchipInterpolator(xs_arr, ys_arr, extrapolate=False)
        sampled = interp(targets)
        # Clamp endpoints outside original anchor span to endpoint y values
        sampled = np.where(targets <= xs_arr[0], ys_arr[0], sampled)
        sampled = np.where(targets >= xs_arr[-1], ys_arr[-1], sampled)
    else:
        sampled = _pchip_fallback_eval(xs_arr, ys_arr, targets)

    clipped = [round4(clamp(float(v), 0.0, 1.0)) for v in sampled]
    return (clipped[0], clipped[1], clipped[2], clipped[3], clipped[4])


def is_identity_curve(curve: tuple[float, float, float, float, float], eps: float = 0.002) -> bool:
    return all(abs(a - b) <= eps for a, b in zip(curve, IDENTITY_CURVE, strict=True))

"""Map image framing, straightening, perspective homography, and facial proof coordinates."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from portrait_craft.core.edit_settings import Framing

_ROTATIONS = {
    90: Image.Transpose.ROTATE_270,
    180: Image.Transpose.ROTATE_180,
    270: Image.Transpose.ROTATE_90,
}


def _translation(tx: float, ty: float) -> NDArray[np.float64]:
    return np.array(
        [[1.0, 0.0, tx], [0.0, 1.0, ty], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def _aspect_ratio_value(aspect_ratio: str, base_w: float, base_h: float) -> float | None:
    if aspect_ratio == "free":
        return None
    if aspect_ratio == "original":
        return base_w / max(1e-6, base_h)
    x, y = map(int, aspect_ratio.split(":"))
    return x / y


def _build_rectification_homography(
    ow: int,
    oh: int,
    straighten_angle: float,
    perspective_horizontal: float,
    perspective_vertical: float,
) -> NDArray[np.float64]:
    """Build a resolution-invariant centered 3x3 homography in oriented pixel coordinates."""
    cx = ow * 0.5
    cy = oh * 0.5
    focal = 1.65 * max(ow, oh)
    k = np.array([[focal, 0.0, cx], [0.0, focal, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    k_inv = np.array(
        [[1.0 / focal, 0.0, -cx / focal], [0.0, 1.0 / focal, -cy / focal], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )

    pitch = math.radians(perspective_vertical * 0.22)
    yaw = math.radians(perspective_horizontal * 0.22)
    roll = math.radians(straighten_angle)

    cos_p, sin_p = math.cos(pitch), math.sin(pitch)
    cos_y, sin_y = math.cos(yaw), math.sin(yaw)
    cos_r, sin_r = math.cos(roll), math.sin(roll)

    rx = np.array(
        [[1.0, 0.0, 0.0], [0.0, cos_p, -sin_p], [0.0, sin_p, cos_p]],
        dtype=np.float64,
    )
    ry = np.array(
        [[cos_y, 0.0, sin_y], [0.0, 1.0, 0.0], [-sin_y, 0.0, cos_y]],
        dtype=np.float64,
    )
    h_persp = k @ ry @ rx @ k_inv

    center_proj = h_persp @ np.array([cx, cy, 1.0], dtype=np.float64)
    px = center_proj[0] / center_proj[2]
    py = center_proj[1] / center_proj[2]
    t_center = _translation(cx - px, cy - py)

    h_roll = np.array(
        [
            [cos_r, -sin_r, cx * (1.0 - cos_r) + cy * sin_r],
            [sin_r, cos_r, cy * (1.0 - cos_r) - cx * sin_r],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return h_roll @ t_center @ h_persp


def _project_points(h: NDArray[np.float64], points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    arr = np.array([[x, y, 1.0] for x, y in points], dtype=np.float64).T
    proj = h @ arr
    return [(float(proj[0, i] / proj[2, i]), float(proj[1, i] / proj[2, i])) for i in range(len(points))]


def _safe_inscribed_box(
    ow: int,
    oh: int,
    h_o2r: NDArray[np.float64],
) -> tuple[float, float, float, float]:
    """Find the largest centered aspect-preserving box inside the warped convex quad (zero black borders)."""
    eps = 0.5 if min(ow, oh) > 4 else 0.0
    corners = [
        (eps, eps),
        (ow - eps, eps),
        (ow - eps, oh - eps),
        (eps, oh - eps),
    ]
    quad = _project_points(h_o2r, corners)
    cx, cy = ow * 0.5, oh * 0.5
    half_w, half_h = ow * 0.5, oh * 0.5

    # Build inward half-plane inequalities A*x + B*y + C >= 0 for the convex quad edges.
    lines: list[tuple[float, float, float]] = []
    for idx in range(4):
        x1, y1 = quad[idx]
        x2, y2 = quad[(idx + 1) % 4]
        a = y1 - y2
        b = x2 - x1
        c = x1 * y2 - x2 * y1
        if a * cx + b * cy + c < 0:
            a, b, c = -a, -b, -c
        lines.append((a, b, c))

    s_max = 1.0
    for sx, sy in ((-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)):
        dx = sx * half_w
        dy = sy * half_h
        for a, b, c in lines:
            center_val = a * cx + b * cy + c
            slope = a * dx + b * dy
            if slope < -1e-12:
                s_max = min(s_max, max(0.0, center_val) / (-slope))

    s_safe = max(0.05, min(1.0, s_max * 0.9985))
    return (
        cx - s_safe * half_w,
        cy - s_safe * half_h,
        cx + s_safe * half_w,
        cy + s_safe * half_h,
    )


@dataclass(frozen=True)
class Frame:
    size: tuple[int, int]
    settings: Framing
    oriented_size: tuple[int, int]
    box: tuple[int, int, int, int]
    framed_size_wh: tuple[int, int]
    has_warp: bool
    homography: NDArray[np.float64]
    inv_homography: NDArray[np.float64]
    safe_box: tuple[float, float, float, float]

    @classmethod
    def create(cls, size: tuple[int, int], settings: Framing) -> Frame:
        width, height = size[::-1] if settings.rotation in (90, 270) else size
        has_warp = (
            abs(settings.straighten_angle) > 1e-4
            or abs(settings.perspective_horizontal) > 1e-4
            or abs(settings.perspective_vertical) > 1e-4
        )

        if has_warp:
            h_o2r = _build_rectification_homography(
                width,
                height,
                settings.straighten_angle,
                settings.perspective_horizontal,
                settings.perspective_vertical,
            )
            safe_box = _safe_inscribed_box(width, height, h_o2r)
        else:
            h_o2r = np.eye(3, dtype=np.float64)
            safe_box = (0.0, 0.0, float(width), float(height))

        sx0, sy0, sx1, sy1 = safe_box
        safe_w = max(1.0, sx1 - sx0)
        safe_h = max(1.0, sy1 - sy0)
        target_ratio = _aspect_ratio_value(settings.aspect_ratio, float(width), float(height))

        if settings.crop_box is None and not has_warp:
            crop_width, crop_height = width, height
            if settings.aspect_ratio not in ("original", "free"):
                ax, ay = map(int, settings.aspect_ratio.split(":"))
                crop_width = max(1, min(width, round(height * ax / ay)))
                crop_height = max(1, min(height, round(width * ay / ax)))
            left, top = (width - crop_width) // 2, (height - crop_height) // 2
            box = (left, top, left + crop_width, top + crop_height)
            h_o2f = _translation(-float(left), -float(top))
            h_f2o = _translation(float(left), float(top))
            return cls(
                size=size,
                settings=settings,
                oriented_size=(width, height),
                box=box,
                framed_size_wh=(crop_width, crop_height),
                has_warp=False,
                homography=h_o2f,
                inv_homography=h_f2o,
                safe_box=safe_box,
            )

        if settings.crop_box is not None:
            nx1, ny1, nx2, ny2 = settings.crop_box
            rx0 = sx0 + nx1 * safe_w
            ry0 = sy0 + ny1 * safe_h
            rx1 = sx0 + nx2 * safe_w
            ry1 = sy0 + ny2 * safe_h
        else:
            rx0, ry0, rx1, ry1 = sx0, sy0, sx1, sy1

        rw = max(1.0, rx1 - rx0)
        rh = max(1.0, ry1 - ry0)
        if target_ratio is not None:
            cur_ratio = rw / rh
            if abs(cur_ratio - target_ratio) / max(1e-6, target_ratio) > 1e-3:
                rcx = (rx0 + rx1) * 0.5
                rcy = (ry0 + ry1) * 0.5
                cw = min(rw, rh * target_ratio)
                ch = min(rh, rw / target_ratio)
                rx0, rx1 = rcx - cw * 0.5, rcx + cw * 0.5
                ry0, ry1 = rcy - ch * 0.5, rcy + ch * 0.5
                rw, rh = max(1.0, rx1 - rx0), max(1.0, ry1 - ry0)

        if not has_warp:
            left = max(0, min(width - 1, round(rx0)))
            top = max(0, min(height - 1, round(ry0)))
            crop_w = max(1, min(width - left, round(rw)))
            crop_h = max(1, min(height - top, round(rh)))
            box = (left, top, left + crop_w, top + crop_h)
            h_o2f = _translation(-float(left), -float(top))
            h_f2o = _translation(float(left), float(top))
            return cls(
                size=size,
                settings=settings,
                oriented_size=(width, height),
                box=box,
                framed_size_wh=(crop_w, crop_h),
                has_warp=False,
                homography=h_o2f,
                inv_homography=h_f2o,
                safe_box=safe_box,
            )

        out_w = max(1, round(rw))
        out_h = max(1, round(rh))
        sx_scale = out_w / rw
        sy_scale = out_h / rh
        t_crop = np.array(
            [
                [sx_scale, 0.0, -rx0 * sx_scale],
                [0.0, sy_scale, -ry0 * sy_scale],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        h_o2f = t_crop @ h_o2r
        h_f2o = np.linalg.inv(h_o2f)
        int_box = (
            max(0, min(width - 1, math.floor(rx0))),
            max(0, min(height - 1, math.floor(ry0))),
            max(1, min(width, math.ceil(rx1))),
            max(1, min(height, math.ceil(ry1))),
        )
        return cls(
            size=size,
            settings=settings,
            oriented_size=(width, height),
            box=int_box,
            framed_size_wh=(out_w, out_h),
            has_warp=True,
            homography=h_o2f,
            inv_homography=h_f2o,
            safe_box=safe_box,
        )

    def apply(self, image: Image.Image) -> Image.Image:
        oriented = self.apply_oriented_only(image)
        if not self.has_warp:
            if self.box != (0, 0, *self.oriented_size):
                return oriented.crop(self.box)
            return oriented
        arr = np.ascontiguousarray(np.asarray(oriented))
        warped = cv2.warpPerspective(
            arr,
            self.inv_homography,
            self.framed_size_wh,
            flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        return Image.fromarray(warped, mode=oriented.mode)

    def apply_oriented_only(self, image: Image.Image) -> Image.Image:
        """Apply rotation and horizontal/vertical flip without cropping or perspective warp."""
        if self.settings.rotation:
            image = image.transpose(_ROTATIONS[self.settings.rotation])
        if self.settings.flip_horizontal:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if self.settings.flip_vertical:
            image = image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        return image

    def apply_to_roi(
        self,
        patch: Image.Image,
        framed_box: tuple[int, int, int, int],
        source_patch_box: tuple[int, int, int, int],
    ) -> Image.Image:
        """Apply oriented transform + exact ROI sub-homography to a pre-cropped source patch."""
        oriented = self.apply_oriented_only(patch)
        if not self.has_warp:
            return oriented
        ox0_act, oy0_act, _, _ = self._oriented_box_from_source(source_patch_box)
        fx0, fy0, fx1, fy1 = framed_box
        t_src = _translation(-float(ox0_act), -float(oy0_act))
        t_dst = _translation(float(fx0), float(fy0))
        m_roi_f2o = t_src @ self.inv_homography @ t_dst
        arr = np.ascontiguousarray(np.asarray(oriented))
        warped = cv2.warpPerspective(
            arr,
            m_roi_f2o,
            (max(1, fx1 - fx0), max(1, fy1 - fy0)),
            flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        return Image.fromarray(warped, mode=oriented.mode)

    @property
    def framed_size(self) -> tuple[int, int]:
        return self.framed_size_wh

    def _oriented_box_from_source(
        self, source_box: tuple[int, int, int, int],
    ) -> tuple[int, int, int, int]:
        sx0, sy0, sx1, sy1 = source_box
        width, height = self.size
        ow, oh = self.oriented_size
        match self.settings.rotation:
            case 90:
                ox0, oy0, ox1, oy1 = height - sy1, sx0, height - sy0, sx1
            case 180:
                ox0, oy0, ox1, oy1 = width - sx1, height - sy1, width - sx0, height - sy0
            case 270:
                ox0, oy0, ox1, oy1 = sy0, width - sx1, sy1, width - sx0
            case _:
                ox0, oy0, ox1, oy1 = sx0, sy0, sx1, sy1
        if self.settings.flip_horizontal:
            ox0, ox1 = ow - ox1, ow - ox0
        if self.settings.flip_vertical:
            oy0, oy1 = oh - oy1, oh - oy0
        return ox0, oy0, ox1, oy1

    def unmap_framed_box(
        self,
        framed_box: tuple[int, int, int, int],
    ) -> tuple[int, int, int, int]:
        """Map a (left, top, right, bottom) rectangle in framed space back to source pixel bounds."""
        fw, fh = self.framed_size_wh
        fx0 = max(0, min(fw - 1, framed_box[0]))
        fy0 = max(0, min(fh - 1, framed_box[1]))
        fx1 = max(fx0 + 1, min(fw, framed_box[2]))
        fy1 = max(fy0 + 1, min(fh, framed_box[3]))

        ow, oh = self.oriented_size
        if not self.has_warp:
            f_left, f_top, _, _ = self.box
            ox0, oy0, ox1, oy1 = f_left + fx0, f_top + fy0, f_left + fx1, f_top + fy1
        else:
            projected = _project_points(
                self.inv_homography,
                [(float(fx0), float(fy0)), (float(fx1), float(fy0)), (float(fx1), float(fy1)), (float(fx0), float(fy1))],
            )
            pad = 6
            ox0 = max(0, min(ow - 1, math.floor(min(x for x, _ in projected)) - pad))
            oy0 = max(0, min(oh - 1, math.floor(min(y for _, y in projected)) - pad))
            ox1 = max(ox0 + 1, min(ow, math.ceil(max(x for x, _ in projected)) + pad))
            oy1 = max(oy0 + 1, min(oh, math.ceil(max(y for _, y in projected)) + pad))

        if self.settings.flip_vertical:
            oy0, oy1 = oh - oy1, oh - oy0
        if self.settings.flip_horizontal:
            ox0, ox1 = ow - ox1, ow - ox0

        width, height = self.size
        match self.settings.rotation:
            case 90:
                sx0, sy0, sx1, sy1 = oy0, height - ox1, oy1, height - ox0
            case 180:
                sx0, sy0, sx1, sy1 = width - ox1, height - oy1, width - ox0, height - oy0
            case 270:
                sx0, sy0, sx1, sy1 = width - oy1, ox0, width - oy0, ox1
            case _:
                sx0, sy0, sx1, sy1 = ox0, oy0, ox1, oy1

        sx0 = max(0, min(width - 1, sx0))
        sy0 = max(0, min(height - 1, sy0))
        sx1 = max(sx0 + 1, min(width, sx1))
        sy1 = max(sy0 + 1, min(height, sy1))
        return sx0, sy0, sx1, sy1

    def _orient(self, x: float, y: float) -> tuple[float, float]:
        width, height = self.size
        match self.settings.rotation:
            case 90:
                x, y = height - y, x
            case 180:
                x, y = width - x, height - y
            case 270:
                x, y = y, width - x
        if self.settings.flip_horizontal:
            x = self.oriented_size[0] - x
        if self.settings.flip_vertical:
            y = self.oriented_size[1] - y
        return x, y

    def source_to_framed(self, x: float, y: float) -> tuple[float, float]:
        """Map a continuous source pixel coordinate into framed pixel space."""
        ox, oy = self._orient(x, y)
        if not self.has_warp:
            f_left, f_top, _, _ = self.box
            return ox - f_left, oy - f_top
        proj = self.homography @ np.array([ox, oy, 1.0], dtype=np.float64)
        return float(proj[0] / proj[2]), float(proj[1] / proj[2])

    def framed_to_source_norm(self, fx_norm: float, fy_norm: float) -> tuple[float, float]:
        """Map a normalized (0..1) framed point back into normalized (0..1) source coordinates."""
        fw, fh = self.framed_size_wh
        fx = max(0.0, min(1.0, fx_norm)) * max(1, fw - 1)
        fy = max(0.0, min(1.0, fy_norm)) * max(1, fh - 1)
        if not self.has_warp:
            f_left, f_top, _, _ = self.box
            ox, oy = f_left + fx, f_top + fy
        else:
            proj = self.inv_homography @ np.array([fx, fy, 1.0], dtype=np.float64)
            ox = float(proj[0] / proj[2])
            oy = float(proj[1] / proj[2])

        ow, oh = self.oriented_size
        if self.settings.flip_vertical:
            oy = oh - 1 - oy
        if self.settings.flip_horizontal:
            ox = ow - 1 - ox

        width, height = self.size
        match self.settings.rotation:
            case 90:
                sx, sy = oy, height - 1 - ox
            case 180:
                sx, sy = width - 1 - ox, height - 1 - oy
            case 270:
                sx, sy = width - 1 - oy, ox
            case _:
                sx, sy = ox, oy
        nx = max(0.0, min(1.0, sx / max(1, width - 1)))
        ny = max(0.0, min(1.0, sy / max(1, height - 1)))
        return nx, ny

    def regions(self, regions: list[dict[str, int]]) -> list[dict[str, int]]:
        fw, fh = self.framed_size_wh
        framed = []
        for region in regions:
            x, y = float(region.get("x", 0)), float(region.get("y", 0))
            rw, rh = float(region.get("width", 1)), float(region.get("height", 1))
            pts = [
                self.source_to_framed(x, y),
                self.source_to_framed(x + rw, y),
                self.source_to_framed(x + rw, y + rh),
                self.source_to_framed(x, y + rh),
            ]
            x0 = max(0, round(min(px for px, _ in pts)))
            y0 = max(0, round(min(py for _, py in pts)))
            x1 = min(fw, round(max(px for px, _ in pts)))
            y1 = min(fh, round(max(py for _, py in pts)))
            if x1 > x0 and y1 > y0:
                framed.append({"x": x0, "y": y0, "width": x1 - x0, "height": y1 - y0})
        return framed

"""Map image framing and facial proof coordinates together."""

from __future__ import annotations

from dataclasses import dataclass

from PIL import Image

from portrait_craft.core.edit_settings import Framing

_ROTATIONS = {
    90: Image.Transpose.ROTATE_270,
    180: Image.Transpose.ROTATE_180,
    270: Image.Transpose.ROTATE_90,
}


@dataclass(frozen=True)
class Frame:
    size: tuple[int, int]
    settings: Framing
    oriented_size: tuple[int, int]
    box: tuple[int, int, int, int]

    @classmethod
    def create(cls, size: tuple[int, int], settings: Framing) -> Frame:
        width, height = size[::-1] if settings.rotation in (90, 270) else size
        crop_width, crop_height = width, height
        if settings.aspect_ratio != "original":
            x, y = map(int, settings.aspect_ratio.split(":"))
            crop_width = max(1, min(width, round(height * x / y)))
            crop_height = max(1, min(height, round(width * y / x)))
        left, top = (width - crop_width) // 2, (height - crop_height) // 2
        return cls(size, settings, (width, height), (left, top, left + crop_width, top + crop_height))

    def apply(self, image: Image.Image) -> Image.Image:
        if self.settings.rotation:
            image = image.transpose(_ROTATIONS[self.settings.rotation])
        if self.settings.flip_horizontal:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if self.box != (0, 0, *self.oriented_size):
            image = image.crop(self.box)
        return image

    def _orient(self, x: int, y: int) -> tuple[int, int]:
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
        return x, y

    def regions(self, regions: list[dict[str, int]]) -> list[dict[str, int]]:
        left, top, right, bottom = self.box
        framed = []
        for region in regions:
            x, y = region.get("x", 0), region.get("y", 0)
            a, b = self._orient(x, y)
            c, d = self._orient(x + region.get("width", 1), y + region.get("height", 1))
            x0, y0 = max(min(a, c), left), max(min(b, d), top)
            x1, y1 = min(max(a, c), right), min(max(b, d), bottom)
            if x1 > x0 and y1 > y0:
                framed.append({"x": x0 - left, "y": y0 - top, "width": x1 - x0, "height": y1 - y0})
        return framed

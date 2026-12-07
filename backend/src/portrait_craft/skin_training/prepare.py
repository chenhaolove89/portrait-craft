"""Pair same-grid exports and build native-resolution evidence for held-out photos."""

import argparse
import hashlib
import json
import tempfile
from contextlib import closing
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageCms

from portrait_craft.core.color import read_srgb
from portrait_craft.retouch.face import FACE_OVAL, LandmarkSkinMaskBuilder, MediaPipeFaceAnalyzer
from portrait_craft.skin_training.workspace import file_hash, private_dir, write_json

SIZE = 512


def pair_files(shoot: Path) -> dict[str, tuple[Path, Path]]:
    def indexed(folder, endings):
        files = {}
        for path in sorted((shoot / folder).iterdir()):
            for ending in endings:
                if path.is_file() and path.name.lower().endswith(ending):
                    key = path.name[: -len(ending)].casefold()
                    if key in files:
                        raise ValueError(f"Duplicate photo key in {folder}: {key}")
                    files[key] = path
        return files

    bases = indexed("02_darktable_tiff", ("-base16.tif", "-base16.tiff"))
    finals = indexed("04_final", ("-final.jpg", "-final.jpeg"))
    if not bases or bases.keys() != finals.keys():
        raise ValueError(f"Unpaired or empty input: {sorted(bases.keys() ^ finals.keys())}")
    return {key: (bases[key], finals[key]) for key in sorted(bases)}


def validation_photos(keys, count: int, seed: int) -> set[str]:
    if not 0 < count < len(keys):
        raise ValueError("Both splits need at least one source photo")
    order = sorted(keys, key=lambda key: hashlib.sha256(f"{seed}/{key}".encode()).digest())
    return set(order[:count])


def read_base(path: Path) -> np.ndarray:
    # Preserve the TIFF samples. OpenCV does not perform ICC conversion on RGB16.
    with Image.open(path) as header:
        icc = header.info.get("icc_profile")
        if not icc:
            raise ValueError(f"Export a tagged sRGB base16 TIFF: {path.name}")
        profile = ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(BytesIO(icc)))
        if profile.strip().casefold() not in {"srgb", "srgb iec61966-2.1"}:
            raise ValueError(f"Export the base16 TIFF in standard sRGB: {path.name}")
        if header.getexif().get(274, 1) != 1:
            raise ValueError(f"Bake the TIFF orientation before pairing: {path.name}")
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None or image.dtype != np.uint16 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected 3-channel RGB16 TIFF: {path.name}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def u8(image: np.ndarray) -> np.ndarray:
    return cv2.convertScaleAbs(image, alpha=1 / 257) if image.dtype == np.uint16 else image


def detect_faces(
    base: np.ndarray, analyzer: MediaPipeFaceAnalyzer, regions=None
) -> list[np.ndarray]:
    height, width = base.shape[:2]
    scale = min(1.0, 1200 / max(height, width))
    preview = u8(
        cv2.resize(
            base, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA
        )
    )
    h, w = preview.shape[:2]
    ycc = cv2.cvtColor(preview, cv2.COLOR_RGB2YCrCb)
    ycc[:, :, 0] = cv2.createCLAHE(clipLimit=2.0).apply(ycc[:, :, 0])
    enhanced = cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB)
    candidates, boxes, scores = [], [], []
    windows = []
    for view, fraction, count in (
        (preview, 1, 1),
        (preview, 0.5, 3),
        (enhanced, 0.36, 5),
        (enhanced, 0.24, 8),
    ):
        th, tw = max(1, int(h * fraction)), max(1, int(w * fraction))
        for y in np.linspace(0, h - th, count).astype(int):
            for x in np.linspace(0, w - tw, count).astype(int):
                windows.append((view, x, y, tw, th))
    for x0, y0, x1, y1 in regions or ():
        if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
            raise ValueError("Invalid normalized face region")
        cx, cy = round((x0 + x1) * w / 2), round((y0 + y1) * h / 2)
        for factor in (1, 1.4, 1.9):
            radius = round(max((x1 - x0) * w, (y1 - y0) * h) * factor / 2)
            x, y = max(0, cx - radius), max(0, cy - radius)
            for view in (preview, enhanced):
                windows.append((view, x, y, min(w, cx + radius) - x, min(h, cy + radius) - y))
    for view, x, y, tw, th in windows:
        for face in analyzer.analyze(view[y : y + th, x : x + tw]):
            x0, y0, x1, y1 = face.bounds
            if min(x0, y0, tw - x1, th - y1) <= 1:
                continue
            points = face.landmarks + np.float32([x, y])
            candidates.append(points * np.float32([width / w, height / h]))
            boxes.append([int(x + x0), int(y + y0), x1 - x0, y1 - y0])
            scores.append(float((x1 - x0) * (y1 - y0) / (tw * th)))
    keep = cv2.dnn.NMSBoxes(boxes, scores, 0.0, 0.35)
    faces = [candidates[int(i)] for i in np.asarray(keep).flatten()]
    if regions is None:
        return sorted(faces, key=lambda p: float(p[1, 0]))
    # Optional retoucher-marked ROIs disambiguate small or side-on subjects in groups.
    # They never supply landmark coordinates or define the skin mask.
    selected = []
    for x0, y0, x1, y1 in regions:
        center = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
        choices = []
        for idx, points in enumerate(faces):
            nose = points[1] / [width, height]
            if x0 <= nose[0] <= x1 and y0 <= nose[1] <= y1:
                choices.append((np.linalg.norm((nose - center) / [x1 - x0, y1 - y0]), idx))
        if not choices:
            raise ValueError(f"No FaceMesh detection in annotated region {[x0, y0, x1, y1]}")
        _, idx = min(choices)
        if idx in selected:
            raise ValueError("Two annotated regions resolved to the same face")
        selected.append(idx)
    return [faces[i] for i in selected]


def aligned_geometry(points: np.ndarray, shape: tuple[int, ...]):
    left = points[[33, 133]].mean(axis=0)
    right = points[[362, 263]].mean(axis=0)
    axis = right - left
    span = np.linalg.norm(axis)
    if span < 8:
        raise ValueError("Eye anchors too close for a reliable crop")
    axis = axis / span
    basis = np.array([axis, [-axis[1], axis[0]]], dtype=np.float32)
    oval = points[list(FACE_OVAL)]
    rotated = oval @ basis.T
    low, high = rotated.min(axis=0), rotated.max(axis=0)
    scale = (SIZE - 1) / (1.30 * max(high - low))
    transform = np.column_stack((basis * scale, (SIZE - 1) / 2 - scale * (low + high) / 2))
    corners = cv2.transform(
        np.float32([[[0, 0], [SIZE - 1, 0], [0, SIZE - 1], [SIZE - 1, SIZE - 1]]]),
        cv2.invertAffineTransform(transform),
    )[0]
    h, w = shape[:2]
    x0, y0 = np.maximum(0, np.floor(corners.min(axis=0)).astype(int) - 1)
    x1, y1 = np.minimum([w, h], np.ceil(corners.max(axis=0)).astype(int) + 2)
    transform[:, 2] += transform[:, :2] @ np.float32([x0, y0])
    return (int(x0), int(y0), int(x1), int(y1)), transform


def warp(image, matrix, *, mask=False):
    return cv2.warpAffine(
        image,
        matrix,
        (SIZE, SIZE),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT if mask else cv2.BORDER_REFLECT_101,
    )


def registration(source, target):
    # Translation check on aligned, windowed face detail, insensitive to exposure changes.
    def detail(image):
        gray = cv2.cvtColor(u8(image), cv2.COLOR_RGB2GRAY).astype(np.float32)
        return gray - cv2.GaussianBlur(gray, (0, 0), 2)

    window = cv2.createHanningWindow((SIZE, SIZE), cv2.CV_32F)
    (dx, dy), response = cv2.phaseCorrelate(detail(source), detail(target), window)
    if not np.all(np.isfinite([dx, dy, response])) or np.hypot(dx, dy) > 2 or response < 0.15:
        raise ValueError(
            f"Base and final do not register: shift=({dx:.2f},{dy:.2f}), "
            f"response={response:.3f}. Check orientation, crop and geometry."
        )
    return [round(dx, 4), round(dy, 4), round(response, 4)]


def save_png(path: Path, image: np.ndarray):
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise OSError(f"Could not encode {path.name}")
    path.write_bytes(encoded.tobytes())


def save_face(root, row_id, base, final, points, *, native):
    bounds, matrix = aligned_geometry(points, base.shape)
    x0, y0, x1, y1 = bounds
    source, target = base[y0:y1, x0:x1], final[y0:y1, x0:x1]
    mask = LandmarkSkinMaskBuilder().build(source.shape, points - [x0, y0]).skin_mask
    aligned = warp(source, matrix), warp(target, matrix), warp(mask, matrix, mask=True)
    shift = registration(*aligned[:2])
    if not np.any(aligned[2] > 230):
        raise ValueError(f"No usable skin in {row_id}")
    dest = root / row_id
    dest.mkdir()
    for name, image in zip(("base", "final", "mask"), aligned, strict=True):
        save_png(dest / f"{name}.png", image)
    if native:
        for name, image in (("base", u8(source)), ("final", target), ("mask", mask)):
            save_png(dest / f"native_{name}.png", image)
    return {
        "id": row_id,
        "native_box_xyxy": bounds,
        "native_to_aligned": matrix.tolist(),
        "registration_xy_response": shift,
    }


def prepare(shoot: Path, destination: Path, val_count: int, seed: int, regions_path=None):
    shoot = shoot.resolve()
    if destination.resolve().is_relative_to(shoot):
        raise ValueError("Dataset output must be separate from the photo shoot")
    if destination.exists():
        raise FileExistsError(f"Dataset already exists: {destination}. Choose a new name.")
    pairs = pair_files(shoot)
    regions = json.loads(regions_path.read_text(encoding="utf-8-sig")) if regions_path else None
    if regions is not None and regions.keys() != pairs.keys():
        raise ValueError("Annotated photo keys must match the paired photo keys")
    validation = validation_photos(pairs, val_count, seed)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with (
        tempfile.TemporaryDirectory(dir=destination.parent) as temp,
        closing(
            MediaPipeFaceAnalyzer(
                max_faces=10, detection_max_side=1600, min_detection_confidence=0.36
            )
        ) as analyzer,
    ):
        staging = Path(temp) / "dataset"
        staging.mkdir()
        photos, samples = [], []
        seen_bases, seen_finals = set(), set()
        for key, (base_path, final_path) in pairs.items():
            base_hash, final_hash = file_hash(base_path), file_hash(final_path)
            if base_hash in seen_bases or final_hash in seen_finals:
                raise ValueError(f"Duplicate photo content under another key: {key}")
            seen_bases.add(base_hash)
            seen_finals.add(final_hash)
            base = read_base(base_path)
            final = np.asarray(read_srgb(final_path))
            if base.shape != final.shape:
                raise ValueError(f"Base and final dimensions differ: {key}")
            faces = detect_faces(base, analyzer, regions[key] if regions is not None else None)
            if not faces:
                raise ValueError(f"No face detected: {key}. Inspect the pair before training.")
            split = "val" if key in validation else "train"
            for index, points in enumerate(faces):
                row = save_face(
                    staging, f"{key}_{index:02}", base, final, points, native=split == "val"
                )
                samples.append(dict(row, photo=key, split=split))
            photos.append(
                {
                    "key": key,
                    "split": split,
                    "faces": len(faces),
                    "base_sha256": base_hash,
                    "final_sha256": final_hash,
                }
            )
            print(f"{split} {key}: {len(faces)} face(s)", flush=True)
        manifest = {
            "schema": 1,
            "size": SIZE,
            "seed": seed,
            "photos": photos,
            "samples": samples,
            "regions_sha256": file_hash(regions_path) if regions_path else None,
        }
        write_json(staging / "manifest.json", manifest)
        staging.rename(destination)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shoot", type=Path)
    parser.add_argument("--dataset", default="pairs")
    parser.add_argument("--val-photos", type=int, default=2)
    parser.add_argument("--seed", type=int, default=59)
    parser.add_argument(
        "--regions", type=Path, help="Local JSON of approximate normalized face boxes"
    )
    args = parser.parse_args()
    cv2.setNumThreads(2)
    manifest = prepare(
        args.shoot, private_dir("datasets", args.dataset), args.val_photos, args.seed, args.regions
    )
    print(
        json.dumps({s: sum(r["split"] == s for r in manifest["samples"]) for s in ("train", "val")})
    )


if __name__ == "__main__":
    main()

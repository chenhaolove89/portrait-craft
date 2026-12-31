"""Compare decoded-pixel digests from two completed editor jobs, including retries."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def _latest(folder: Path, suffix: str) -> dict:
    # A rerun of one platform can finish with a different attempt number.
    pattern = re.compile(rf"editor-(install|pro|ultra){suffix}-([1-9]\d*)")
    batches: dict[int, dict[str, Path]] = {}
    for subdir in folder.iterdir():
        if match := pattern.fullmatch(subdir.name):
            name, attempt = match.groups()
            batches.setdefault(int(attempt), {})[name] = subdir / f"{name}.json"
    if not batches:
        raise ValueError("Missing editor reports")
    latest = max(batches)
    paths = batches[latest]
    if set(paths) != {"install", "pro", "ultra"}:
        raise ValueError("Incomplete editor attempt")
    reports = {name: json.loads(path.read_text(encoding="utf8")) for name, path in paths.items()}
    install = reports["install"]
    if not re.fullmatch("[0-9a-f]{40}", install["revision"]) or not re.fullmatch("[0-9a-f]{64}", install["engine_sha256"]):
        raise ValueError("Missing packaged engine identity")
    if not all(
        r.get("completed") is True and r.get("tier") == (None if name == "install" else name)
        and all(r.get(k) == install[k] for k in ("revision", "engine_sha256", "platform"))
        for name, r in reports.items()
    ):
        raise ValueError("Inconsistent build, system or incomplete run")
    return {**reports, "attempt": latest}


def _preview_data(item: dict) -> dict:
    evidence = item.get("matte_evidence") or {}
    grid = evidence.get("alpha") or {}
    model, edge = {"pro": ("birefnet-portrait-fp16", 1024), "ultra": ("birefnet-hr-matting", 2048)}[item["tier"]]
    if (
        evidence.get("model") != model or evidence.get("original_size") != [4000, 6000]
        or evidence.get("preview_provider") not in (None, "MLXExecutionProvider")
        or grid.get("shape") != [edge, edge]
        or not all(evidence.get(key) is True for key in (
            "alpha_unchanged_after_exposure", "alpha_unchanged_after_export", "native_matte_verified",
        ))
        or [r["name"] for r in item["steps"]] != ["preview", "exposure", "export"]
    ):
        raise ValueError("Missing native matte evidence or preview frames")
    frames = {r["name"]: r["decoded_rgb_sha256"] for r in item["steps"][:2]}
    if frames["preview"] == frames["exposure"]:
        raise ValueError("Exposure did not change the preview")
    result = {**frames, "alpha": grid.get("sha256"), "alpha_key": grid.get("key"),
              "native_key": evidence.get("native_matte_key")}
    if not all(re.fullmatch("[0-9a-f]{64}", digest or "") for digest in result.values()):
        raise ValueError("Missing pixel or cache digest")
    return result


def _pixels(item: dict) -> dict:
    export = item["steps"][-1]
    batch = item["followup_batch"]
    if (
        export["name"] != "export" or not export["source_unchanged"] or export["warning_count"]
        or not batch["sources_unchanged"] or batch["warning_count"] or batch["oom"] or batch["fallback"]
    ):
        raise ValueError("Invalid export or follow-up batch")
    tile = export["denoise_export"]
    if (
        export["oom"] or export["fallback"] or tile["max_observed_calls"] < 2
        or tile["precision"] != {"pro": "fp16", "ultra": "block"}[item["tier"]]
    ):
        raise ValueError("Missing multi-tile inference or unexpected fallback")
    large = {**export, "source_sha256": item["source_sha256"]}
    rows = [large, *batch["images"]]
    if [r["size"] for r in rows] != [[4000, 6000], [576, 768], [768, 1024]] or not all(
        re.fullmatch("[0-9a-f]{64}", r[k]) for r in rows for k in ("source_sha256", "decoded_rgb_sha256")
    ):
        raise ValueError("Unexpected size or missing pixel digest")
    return {f"{r['size'][0]}x{r['size'][1]}": (r["source_sha256"], r["decoded_rgb_sha256"]) for r in rows}


def compare(folder: Path) -> dict:
    a, b = (_latest(folder, suffix) for suffix in ("", "-current"))
    meta = a["install"]
    if meta["platform"] == b["install"]["platform"]:
        raise ValueError("Expected two macOS versions")
    if any(meta[key] != b["install"][key] for key in ("revision", "engine_sha256")):
        raise ValueError("Different packaged engines")
    result = {
        "revision": meta["revision"], "engine_sha256": meta["engine_sha256"],
        "attempts": {d["install"]["platform"]: d["attempt"] for d in (a, b)},
        "tiers": {},
    }
    identical = True
    for i, tier in enumerate(("pro", "ultra")):
        packs = [d["install"]["packs"][i] for d in (a, b)]
        if any(row["tier"] != tier or not row["verified"] for row in packs) or packs[0]["models"] != packs[1]["models"]:
            raise ValueError("Different installed models")
        left, right = _pixels(a[tier]), _pixels(b[tier])
        if any(left[k][0] != right[k][0] for k in left):
            raise ValueError("Different input samples")
        matches = {k: left[k][1] == right[k][1] for k in left}
        first, second = _preview_data(a[tier]), _preview_data(b[tier])
        previews = {k: first[k] == second[k] for k in first}
        result["tiers"][tier] = {"decoded_rgb_equal": matches, "preview_equal": previews}
        identical &= all(matches.values()) and all(previews.values())
    result["all_pixels_equal"] = identical
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    report = compare(parser.parse_args().folder)
    print(json.dumps(report, indent=2))
    if not report["all_pixels_equal"]:
        raise SystemExit("Decoded pixels differ. Inspect the per-system outputs before distribution.")

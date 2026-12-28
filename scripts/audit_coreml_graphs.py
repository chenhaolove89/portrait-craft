# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["onnx==1.24.0", "onnxruntime==1.32.0"]
# ///
"""Offline Core ML MLProgram operator and partition estimates for Apple Silicon planning.

Uses ONNX Runtime's mobile usability checker. No weights are fetched or rewritten.
"""

from __future__ import annotations

import argparse
import gc
import json
import tempfile
from pathlib import Path
from typing import Any

import onnx
import onnxruntime as ort
from onnxruntime.tools.mobile_helpers.usability_checker import check_coreml_partitions

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "backend/src/portrait_craft"


def estimate(model: onnx.ModelProto) -> dict[str, Any]:
    info = check_coreml_partitions(model, False, "coreml_supported_mlprogram_ops.md")
    return {
        "nodes": info.num_nodes,
        "candidate_nodes": info.num_supported_nodes,
        "partitions": info.num_partitions,
        "unsupported_ops": sorted(info.unsupported_ops),
        "constraints": info.supported_ops_checker.get_caveats(),
    }


def optimized(path: Path, edge: int | None) -> dict[str, Any]:
    # Basic graph optimization precedes provider-specific fusions.
    with tempfile.TemporaryDirectory(prefix="pc-graph-") as directory:
        target = Path(directory) / "optimized.onnx"
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        opts.intra_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        opts.optimized_model_filepath = str(target)
        if path.name != "pc_intent_router_v1.onnx":
            opts.add_free_dimension_override_by_name("batch", 1)
        if edge:
            for dim in ("height", "width"):
                opts.add_free_dimension_override_by_name(dim, edge)
        session = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
        shapes = {item.name: item.shape for item in session.get_inputs()}
        del session
        return {"inputs": shapes, **estimate(onnx.load(target))}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--edge", type=int, choices=(128, 256, 384, 512), default=256)
    parser.add_argument("--output", type=Path, default=ROOT / "backend/build/apple-metal/coreml-graphs.json")
    parser.add_argument("--installed", type=Path, help="Also inspect installed ONNX files from the model center")
    args = parser.parse_args()
    report: dict[str, Any] = {
        "ort": ort.__version__, "edge": args.edge, "builtin_basic_optimization": {},
        "installed_raw_graphs": {}, "errors": {},
    }
    for path in sorted((PACKAGE / "models").glob("pc_*.onnx")):
        try:
            normal = optimized(path, None)
            row = {"normal": normal}
            if any("height" in shape for shape in normal["inputs"].values()):
                row["fixed"] = optimized(path, args.edge)
            report["builtin_basic_optimization"][path.name] = row
        except Exception as exc:  # noqa: BLE001 - ORT providers raise different native errors. Finish the audit and fail.
            report["errors"][path.name] = str(exc)
    if args.installed:
        root = args.installed.resolve(strict=True)
        for path in sorted(root.glob("*/*.onnx")):
            if not path.is_file() or not path.resolve().is_relative_to(root):
                continue
            key = path.relative_to(root).as_posix()
            try:
                # Do not load external weights or instantiate multi-GB inference sessions.
                report["installed_raw_graphs"][key] = estimate(onnx.load(path, load_external_data=False))
            except Exception as exc:  # noqa: BLE001 - record each parse or partition failure and exit nonzero.
                report["errors"][key] = str(exc)
            gc.collect()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Estimated partitions only. Report: {args.output}")
    return int(bool(report["errors"]))


if __name__ == "__main__":
    raise SystemExit(main())

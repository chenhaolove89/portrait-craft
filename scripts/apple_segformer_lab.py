"""Isolated SegFormer decoder experiment. Only run after promoting the verified model to FP32."""

from __future__ import annotations

from collections import Counter
from itertools import pairwise
from pathlib import Path

import numpy as np


def fold_face_projection(graph, directory: Path, *, width: int = 768, channels=(64, 128, 320, 512)) -> dict:
    """Apply each part of the 1x1 convolution before upsampling, without the 3072-channel concat.

    Bilinear interpolation is linear and preserves a constant bias. Each of the
    four branches can therefore include its slice of the final projection.
    The first nonlinear operation (ReLU) and the final classifier stay in place.
    """
    from onnx import TensorProto, helper, numpy_helper

    layers = {n.name: n for n in graph.node if n.name}
    initial = {w.name: w for w in graph.initializer}
    consumers = Counter(s for n in graph.node for s in n.input)
    consumers.update(v.name for v in graph.output)
    shape_reads = Counter(s for n in graph.node if n.op_type == "Shape" for s in n.input)
    expected = "/decode_head/"
    if (len(layers) != sum(bool(n.name) for n in graph.node)
            or len(channels) != 4 or width <= 0 or any(n.domain for n in graph.node)):
        raise ValueError("Expected the four standard decoder branches")

    def node(name, op):
        n = layers.get(expected + name)
        if n is None or n.op_type != op or len(n.output) != 1:
            raise ValueError(f"Unexpected decoder node {name}")
        # Shape queries on these tensors read unchanged batch and channel counts.
        if consumers[n.output[0]] != 1 + (shape_reads[n.output[0]] if op == "Reshape" else 0):
            raise ValueError(f"Missing or shared decoder output {name}")
        return n

    def read(key, shape):
        w = initial.get(key)
        if (w is None or tuple(w.dims) != shape or w.data_type != TensorProto.FLOAT
                or consumers[key] != 1):
            raise ValueError("Unexpected promoted weight")
        if w.external_data:
            loc = next(x.value for x in w.external_data if x.key == "location")
            if Path(loc).name != loc or (directory / loc).resolve().parent != directory.resolve():
                raise ValueError("Unexpected weight directory")
        # The intermediate matrix products are evaluated once, in higher
        # precision, and stored back to the same FP32 graph representation.
        values = numpy_helper.to_array(w, base_dir=str(directory)).astype(np.float64)
        if not np.isfinite(values).all():
            raise ValueError("Invalid decoder weight")
        return values

    combine = node("Concat_12", "Concat")
    fuse = node("linear_fuse/Conv", "Conv")
    params = {a.name: helper.get_attribute_value(a) for a in fuse.attribute}
    if (len(fuse.input) != 3 or fuse.input[0] != combine.output[0] or len(combine.input) != 4
            or {a.name: helper.get_attribute_value(a) for a in combine.attribute} != {"axis": 1}
            or params != {"pads": [0] * 4, "group": 1, "kernel_shape": [1, 1],
                          "strides": [1, 1], "dilations": [1, 1]}):
        raise ValueError("Expected channel concat followed by the pointwise projection")
    matrix = read(fuse.input[1], (width, 4 * width, 1, 1))[:, :, 0, 0]
    offset = read(fuse.input[2], (width,))
    updates = {}
    for i, depth in enumerate(channels):
        path = f"linear_c.{i}/proj/"
        matmul = node(path + "MatMul", "MatMul")
        bias = node(path + "Add", "Add")
        suffix = f"_{i}" if i else ""
        transpose = node("Transpose" + suffix, "Transpose")
        reshape = node("Reshape" + suffix, "Reshape")
        cast = node("Resize" + suffix + "_input_cast0", "Cast")
        scale = node("Resize" + suffix, "Resize")
        result = node("Resize" + suffix + "_output_cast0", "Cast")
        attrs = {a.name: helper.get_attribute_value(a) for a in scale.attribute}
        chain = (bias, transpose, reshape, cast, scale, result)
        if (len(bias.input) != 2 or len(matmul.input) != 2 or matmul.output[0] != bias.input[1]
                or any(a.output[0] != b.input[0] for a, b in pairwise(chain))
                or list(transpose.attribute[0].ints) != [0, 2, 1]
                or any(n.attribute[0].i != TensorProto.FLOAT for n in (cast, result))
                or len(scale.input) != 4 or list(scale.input[1:3]) != ["", ""]
                or attrs.get("mode") != b"linear" or attrs.get("coordinate_transformation_mode") != b"half_pixel"
                or combine.input[3-i] != result.output[0]):
            raise ValueError("Unexpected decoder projection, interpolation or branch order")
        block = matrix[:, (3-i)*width:(4-i)*width].T
        updates[matmul.input[1]] = read(matmul.input[1], (depth, width)) @ block
        updates[bias.input[0]] = read(bias.input[0], (width,)) @ block
        if i == 0:
            updates[bias.input[0]] += offset

    # Use pairwise sums. Do not reassociate the following activation or mix
    # channels after the classifier. Never write to the promoted weights sidecar.
    a, b = "pc_face_32", "pc_face_10"
    if any(k in {a, b} for n in graph.node for k in n.output) or any(k in initial for k in (a, b)):
        raise ValueError("Conflicting sum names")
    sums = [
        helper.make_node("Add", list(combine.input[:2]), [a]),
        helper.make_node("Add", list(combine.input[2:]), [b]),
        helper.make_node("Add", [a, b], list(fuse.output)),
    ]
    for key, values in updates.items():
        promoted = values.astype(np.float32)
        if not np.isfinite(promoted).all():
            raise ValueError("Unrepresentable projection")
        initial[key].CopyFrom(numpy_helper.from_array(promoted, key))
    drop = {combine.output[0], *fuse.input[1:]}
    for table in (graph.initializer, graph.value_info):
        for j in reversed(range(len(table))):
            if table[j].name in drop:
                del table[j]
    revised = []
    for n in graph.node:
        if n.name == fuse.name:
            revised.extend(sums)
        elif n.name != combine.name:
            revised.append(n)
    del graph.node[:]
    graph.node.extend(revised)
    return {"projections": 4, "removed_concat_channels": 4 * width, "branch_sums": len(sums)}


MASKS = (
    "skin", "eyeglass_region", "eyeglass_frame", "hair", "makeup_protect", "lips_and_brows",
    "earrings", "neck", "neck_jewelry", "clothing", "hat", "eyes", "ears", "lips", "eyebrows",
)


def parse_faces(suite, image, label: str):
    """Exercise the same face region as the diagnostic, including two extra close views."""
    import cv2

    height, width = image.shape[:2]
    crop = cv2.resize(image[height//10:height*6//10, width//8:width*19//24], (512, 512))
    if label == "mirror":
        crop = cv2.flip(crop, 1)
    elif label == "close":
        crop = cv2.resize(crop[70:456, 100:486], (512, 512))
    return suite.predict_face_parsing_for_crop(crop)


def full_result(maps, logits):
    """Retain classes, float masks and raw scores in the temporary lab folder only."""
    classes = maps.classes_19
    planes = np.stack([getattr(maps, name) for name in MASKS])
    if (classes.shape != (512, 512) or classes.dtype != np.uint8 or classes.max() >= 19
            or planes.shape != (len(MASKS), 512, 512) or not np.isfinite(planes).all()
            or planes.min() < -1e-4 or planes.max() > 1.0001
            or logits.shape != (1, 19, 128, 128) or not np.isfinite(logits).all()):
        raise ValueError("Invalid face masks or scores")
    return {"masks": planes, "classes": classes, "logits": logits.astype(np.float32, copy=False)}


def compare_face_output(actual, reference):
    from portrait_craft.ai_runtime.apple_metrics import compare_output

    rows = {
        name: compare_output("face_parsing", m, r)
        for name, m, r in zip(MASKS, actual["masks"], reference["masks"], strict=True)
    }
    delta = np.abs(actual["logits"] - reference["logits"])
    classes = int(np.count_nonzero(actual["classes"] != reference["classes"]))
    return {
        "masks": rows, "class_changes": classes, "logit_max": float(delta.max()),
        "logit_mean": float(delta.mean(dtype=np.float64)),
        "passed": all(v["passed"] for v in rows.values()) and classes <= 26 and float(delta.max()) <= 0.01,
    }


def face_measurement(folder, trial, label, maps, logits):
    import hashlib

    result = full_result(maps, logits)
    if trial in ("cpu", "original-1"):
        suffix = "cpu" if trial == "cpu" else "original"
        with (folder / f"{label}-{suffix}.npz").open("xb") as stream:
            np.savez(stream, **result)
    report = {}
    for source in ("cpu", "original"):
        if source == "original" and trial in ("cpu", "folded-cold"):
            continue
        with np.load(folder / f"{label}-{source}.npz", allow_pickle=False) as ref:
            report[source] = compare_face_output(result, dict(ref))
    digest = hashlib.sha256()
    for array in result.values():
        digest.update(np.ascontiguousarray(array))
    indices = [MASKS.index(key) for key in ("skin", "hair", "lips_and_brows")]
    return result["masks"][indices], {"face": report, "face_sha256": digest.hexdigest()}

"""Initialize bundled MediaPipe graphs on Unicode Windows installs."""

from __future__ import annotations

import os
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from mediapipe.python.solution_base import SolutionBase

_RESOURCE_LOCK = threading.Lock()


@contextmanager
def task_resources() -> Iterator[None]:
    """Keep Tasks model paths independent from legacy graph resource roots on Windows."""
    if os.name != "nt":
        yield
        return
    import mediapipe as mp
    from mediapipe.python._framework_bindings import resource_util

    site_packages = Path(mp.__file__).resolve().parent.parent
    restore_dir = str(site_packages) if str(site_packages).isascii() else ""
    with _RESOURCE_LOCK:
        # The Tasks native loader otherwise prefixes an absolute model path with
        # the site-packages resource directory used by legacy MediaPipe graphs.
        resource_util.set_resource_dir("")
        try:
            yield
        finally:
            resource_util.set_resource_dir(restore_dir)


def load_solution(
    graph_path: str,
    *,
    side_inputs: dict[str, int | bool],
    outputs: list[str],
    calculator_params: dict[str, float] | None = None,
) -> SolutionBase:
    import mediapipe as mp
    from mediapipe.framework import calculator_pb2
    from mediapipe.python._framework_bindings import resource_util
    from mediapipe.python.solution_base import SolutionBase

    site_packages = Path(mp.__file__).resolve().parent.parent
    with _RESOURCE_LOCK:
        if os.name != "nt":
            return SolutionBase(
                binary_graph_path=graph_path,
                side_inputs=side_inputs,
                outputs=outputs,
                calculator_params=calculator_params,
            )
        if str(site_packages).isascii():
            resource_util.set_resource_dir(str(site_packages))
            graph = SolutionBase(
                binary_graph_path=graph_path,
                side_inputs=side_inputs,
                outputs=outputs,
                calculator_params=calculator_params,
            )
            graph.process(np.zeros((64, 64, 3), dtype=np.uint8))
            return graph

        config = calculator_pb2.CalculatorGraphConfig()
        config.ParseFromString((site_packages / graph_path).read_bytes())
        cwd = Path.cwd()
        try:
            # The packaged C++ graph can open its model before SolutionBase returns.
            # Keep its relative model paths valid throughout graph startup.
            os.chdir(site_packages)
            resource_util.set_resource_dir(".")
            graph = SolutionBase(
                graph_config=config,
                side_inputs=side_inputs,
                outputs=outputs,
                calculator_params=calculator_params,
            )
            # Native asset loading happens on the first frame.
            resource_util.set_resource_dir(".")
            graph.process(np.zeros((64, 64, 3), dtype=np.uint8))
            return graph
        finally:
            os.chdir(cwd)
            resource_util.set_resource_dir("")

"""MLX plugin registration on Apple Silicon. Import only inside the inference process."""

from __future__ import annotations

import threading
from typing import Any

from portrait_craft.ai_runtime.coreml import is_apple_silicon

MLX = "MLXExecutionProvider"
_lock = threading.Lock()
_registered = False


def configure_mlx(opts: Any) -> None:
    global _registered
    if not is_apple_silicon():
        raise RuntimeError("MLX inference requires Apple Silicon")
    with _lock:
        if not _registered:
            import onnxruntime_ep_mlx

            onnxruntime_ep_mlx.register_execution_provider_library()
            _registered = True
    # This allocator setting is process-wide. Do not pin unified memory for a model.
    opts.add_session_config_entry("ep.mlx.cache_limit_bytes", str(128 << 20))
    opts.enable_cpu_mem_arena = False
    opts.enable_mem_pattern = False

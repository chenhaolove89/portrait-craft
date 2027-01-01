"""Cloud GPU hardware probing, VRAM-aware slot registry, and lazy PyTorch handlers."""

from __future__ import annotations

import contextlib
import gc
import logging
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from PIL import Image

_LOG = logging.getLogger(__name__)

LicenseTier = Literal["commercial_safe", "conditional_community", "personal_non_commercial"]
OutputKind = Literal["rgb", "rgba", "mask16", "depth16", "normal_rgb", "json"]


@dataclass(frozen=True, slots=True)
class CloudGpuInfo:
    name: str
    vram_total_mb: int
    vram_free_mb: int
    cloud_tier: str
    tier_code: str
    resident_mode: bool


@dataclass(frozen=True, slots=True)
class CloudSlotSpec:
    slot: str
    model_id: str
    name: str
    hf_repo: str
    min_vram_mb: int
    precision: str
    max_input_size: int
    license: str
    license_tier: LicenseTier
    commercial_ok: bool
    output_kind: OutputKind
    default_steps: int = 20
    default_guidance: float = 3.5


@dataclass(slots=True)
class SlotInferenceOutput:
    image: Image.Image | None
    output_kind: OutputKind
    metadata: dict[str, Any] = field(default_factory=dict)


def classify_cloud_tier(vram_total_mb: int) -> tuple[str, str, bool]:
    """Map cloud GPU VRAM to (cloud_tier, tier_code, resident_mode).

    Matches the dual-track agreed thresholds:
      - >= 76 GB (Colab G4 RTX PRO 6000 96G, A100 80G, H100 80G, H200 141G) -> cloud_flagship (T6, resident)
      - 36-75 GB (Colab A100 40G, A6000 48G, L40S 48G, RTX 6000 Ada 48G)   -> cloud_studio (T5)
      - 16-35 GB (Colab L4 24G, T4 16G)                                    -> ultra (T4)
    """
    if vram_total_mb >= 77824:
        return "cloud_flagship", "T6", True
    if vram_total_mb >= 36864:
        return "cloud_studio", "T5", False
    if vram_total_mb >= 14848:
        return "ultra", "T4", False
    if vram_total_mb >= 10752:
        return "pro_max", "T3", False
    if vram_total_mb >= 7168:
        return "pro", "T2", False
    return "standard", "T1", False


def probe_cloud_gpu() -> CloudGpuInfo:
    """Detect NVIDIA GPU via torch.cuda or nvidia-smi fallback."""
    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            free_b, total_b = torch.cuda.mem_get_info(0)
            total_mb = int(total_b // (1024 * 1024))
            free_mb = int(free_b // (1024 * 1024))
            tier, code, resident = classify_cloud_tier(total_mb)
            return CloudGpuInfo(
                name=props.name,
                vram_total_mb=total_mb,
                vram_free_mb=free_mb,
                cloud_tier=tier,
                tier_code=code,
                resident_mode=resident,
            )
    except Exception:
        pass

    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        if out:
            first_line = out.splitlines()[0]
            name, total_s, free_s = [part.strip() for part in first_line.split(",")[:3]]
            total_mb = int(float(total_s))
            free_mb = int(float(free_s))
            tier, code, resident = classify_cloud_tier(total_mb)
            return CloudGpuInfo(
                name=name,
                vram_total_mb=total_mb,
                vram_free_mb=free_mb,
                cloud_tier=tier,
                tier_code=code,
                resident_mode=resident,
            )
    except Exception:
        pass

    return CloudGpuInfo(
        name="CPU Fallback Worker",
        vram_total_mb=0,
        vram_free_mb=0,
        cloud_tier="lite",
        tier_code="T0",
        resident_mode=False,
    )


CLOUD_SLOT_SPECS: tuple[CloudSlotSpec, ...] = (
    # ---- Matte ----
    CloudSlotSpec(
        slot="matte",
        model_id="birefnet-v2-4k-cloud",
        name="BiRefNet-V2 Native 4K (DINOv3-L)",
        hf_repo="ZhengPeng7/BiRefNet-V2-HRSOD",
        min_vram_mb=16000,
        precision="bf16",
        max_input_size=4096,
        license="MIT + Meta DINOv3 License",
        license_tier="conditional_community",
        commercial_ok=False,
        output_kind="mask16",
    ),
    CloudSlotSpec(
        slot="matte",
        model_id="birefnet-hr-matting-cloud",
        name="BiRefNet-HR-Matting Full FP16 (MIT)",
        hf_repo="ZhengPeng7/BiRefNet_HR-matting",
        min_vram_mb=8000,
        precision="fp16",
        max_input_size=2048,
        license="MIT",
        license_tier="commercial_safe",
        commercial_ok=True,
        output_kind="mask16",
    ),
    # ---- Human & Face Parsing ----
    CloudSlotSpec(
        slot="human_parsing",
        model_id="sapiens2-seg-5b-bf16-cloud",
        name="Meta Sapiens2-Seg-5B (29-class Full BF16)",
        hf_repo="facebook/sapiens2-seg-5b",
        min_vram_mb=36000,
        precision="bf16",
        max_input_size=1024,
        license="Meta Sapiens2 License",
        license_tier="conditional_community",
        commercial_ok=False,
        output_kind="mask16",
    ),
    CloudSlotSpec(
        slot="human_parsing",
        model_id="sapiens2-seg-1b-bf16-cloud",
        name="Meta Sapiens2-Seg-1B (29-class BF16)",
        hf_repo="facebook/sapiens2-seg-1b",
        min_vram_mb=14000,
        precision="bf16",
        max_input_size=1024,
        license="Meta Sapiens2 License",
        license_tier="conditional_community",
        commercial_ok=False,
        output_kind="mask16",
    ),
    # ---- Depth ----
    CloudSlotSpec(
        slot="depth",
        model_id="depth-pro-2-h-plus-cloud",
        name="Apple Depth Pro 2-H+ (872M Native Boundary SOTA)",
        hf_repo="apple/DepthPro2-H",
        min_vram_mb=14000,
        precision="bf16",
        max_input_size=1536,
        license="Apple ML Research Model License",
        license_tier="personal_non_commercial",
        commercial_ok=False,
        output_kind="depth16",
    ),
    CloudSlotSpec(
        slot="depth",
        model_id="da3-mono-large-cloud",
        name="Depth Anything 3 Mono-Large (Apache-2.0)",
        hf_repo="depth-anything/DA3MONO-LARGE",
        min_vram_mb=8000,
        precision="fp16",
        max_input_size=1536,
        license="Apache-2.0",
        license_tier="commercial_safe",
        commercial_ok=True,
        output_kind="depth16",
    ),
    # ---- Normals / Relight Geometry ----
    CloudSlotSpec(
        slot="relight",
        model_id="sapiens2-normal-5b-bf16-cloud",
        name="Meta Sapiens2-Normal-5B (Studio 3D Normals)",
        hf_repo="facebook/sapiens2-normal-5b",
        min_vram_mb=36000,
        precision="bf16",
        max_input_size=1024,
        license="Meta Sapiens2 License",
        license_tier="conditional_community",
        commercial_ok=False,
        output_kind="normal_rgb",
    ),
    CloudSlotSpec(
        slot="relight",
        model_id="moge3-vitg-cloud",
        name="Microsoft MoGe-3 ViT-g (MIT)",
        hf_repo="Ruicheng/moge-3-vitg",
        min_vram_mb=20000,
        precision="fp16",
        max_input_size=1024,
        license="MIT",
        license_tier="commercial_safe",
        commercial_ok=True,
        output_kind="normal_rgb",
    ),
    # ---- Restoration & Face Restoration ----
    CloudSlotSpec(
        slot="restore",
        model_id="seedvr2-7b-fp16-cloud",
        name="SeedVR2-7B Full FP16 (Untiled · Apache-2.0)",
        hf_repo="ByteDance-Seed/SeedVR2-7B",
        min_vram_mb=36000,
        precision="fp16",
        max_input_size=2048,
        license="Apache-2.0",
        license_tier="commercial_safe",
        commercial_ok=True,
        output_kind="rgb",
        default_steps=1,
        default_guidance=1.0,
    ),
    CloudSlotSpec(
        slot="face_restore",
        model_id="osdface-cvpr25-cloud",
        name="OSDFace (CVPR 2025 1-Step Face Restoration)",
        hf_repo="jkwang28/OSDFace",
        min_vram_mb=12000,
        precision="fp16",
        max_input_size=512,
        license="Academic Research-Only",
        license_tier="personal_non_commercial",
        commercial_ok=False,
        output_kind="rgb",
        default_steps=1,
        default_guidance=1.0,
    ),
    # ---- Inpaint / Object + Shadow Removal ----
    CloudSlotSpec(
        slot="inpaint",
        model_id="objectclear-cvpr26-cloud",
        name="ObjectClear (CVPR 2026 Object + Shadow/Reflection Removal)",
        hf_repo="zjx0101/ObjectClear",
        min_vram_mb=14000,
        precision="fp16",
        max_input_size=1024,
        license="NTU S-Lab License 1.0",
        license_tier="personal_non_commercial",
        commercial_ok=False,
        output_kind="rgb",
        default_steps=20,
        default_guidance=2.5,
    ),
    # ---- Generative Retouch / Edit / Relight ----
    CloudSlotSpec(
        slot="generative_retouch",
        model_id="flux2-dev-32b-bf16-cloud",
        name="FLUX.2 [dev] (32B Full BF16 on 80-96GB / FP8 on 40-48GB)",
        hf_repo="black-forest-labs/FLUX.2-dev",
        min_vram_mb=36000,
        precision="bf16",
        max_input_size=2048,
        license="FLUX Non-Commercial License",
        license_tier="personal_non_commercial",
        commercial_ok=False,
        output_kind="rgb",
        default_steps=28,
        default_guidance=3.5,
    ),
    CloudSlotSpec(
        slot="generative_retouch",
        model_id="krea2-raw-12b-bf16-cloud",
        name="Krea 2 RAW (12B Full BF16 Photographic Base)",
        hf_repo="krea/Krea-2-Raw",
        min_vram_mb=36000,
        precision="bf16",
        max_input_size=2048,
        license="Krea 2 Community License",
        license_tier="conditional_community",
        commercial_ok=False,
        output_kind="rgb",
        default_steps=24,
        default_guidance=3.5,
    ),
    CloudSlotSpec(
        slot="generative_edit",
        model_id="minimax-h3-image-33b-cloud",
        name="MiniMax H3-Image (33.1B Native 4K 16MP + 16 Refs)",
        hf_repo="MiniMaxAI/MiniMax-H3-Image",
        min_vram_mb=76000,
        precision="fp8",
        max_input_size=4096,
        license="MiniMax-H3-Image Community License",
        license_tier="conditional_community",
        commercial_ok=False,
        output_kind="rgb",
        default_steps=6,
        default_guidance=3.5,
    ),
    CloudSlotSpec(
        slot="generative_edit",
        model_id="qwen-image-edit-2511-bf16-cloud",
        name="Qwen-Image-Edit-2511 Full BF16 (20B · Apache-2.0)",
        hf_repo="Qwen/Qwen-Image-Edit-2511",
        min_vram_mb=36000,
        precision="bf16",
        max_input_size=2048,
        license="Apache-2.0",
        license_tier="commercial_safe",
        commercial_ok=True,
        output_kind="rgb",
        default_steps=20,
        default_guidance=4.0,
    ),
    CloudSlotSpec(
        slot="generative_relight",
        model_id="lbm-relighting-cloud",
        name="LBM Relighting (3B 1-Step Studio Relight)",
        hf_repo="jasperai/LBM_relighting",
        min_vram_mb=14000,
        precision="bf16",
        max_input_size=1024,
        license="CC-BY-NC-4.0",
        license_tier="personal_non_commercial",
        commercial_ok=False,
        output_kind="rgb",
        default_steps=1,
        default_guidance=1.0,
    ),
)

SlotRunnerFn = Callable[
    [CloudSlotSpec, Image.Image, Image.Image | None, list[Image.Image], dict[str, Any]],
    SlotInferenceOutput,
]


class CloudSlotManager:
    """Manages available slot models, license filtering, VRAM residency, and lazy execution."""

    def __init__(
        self,
        *,
        gpu_info: CloudGpuInfo | None = None,
        commercial_only: bool = False,
        custom_runners: dict[str, SlotRunnerFn] | None = None,
    ) -> None:
        self._gpu_from_probe = gpu_info is None
        self.gpu = gpu_info or probe_cloud_gpu()
        self.commercial_only = commercial_only
        self._loaded_models: dict[str, Any] = {}
        self._custom_runners: dict[str, SlotRunnerFn] = dict(custom_runners or {})

    def refresh_vram(self) -> CloudGpuInfo:
        """Refresh live CUDA free/total VRAM when running on a probed GPU."""
        if not self._gpu_from_probe:
            return self.gpu
        try:
            import torch  # type: ignore[import-not-found]

            if torch.cuda.is_available():
                free_b, total_b = torch.cuda.mem_get_info(0)
                total_mb = int(total_b // (1024 * 1024))
                free_mb = int(free_b // (1024 * 1024))
                tier, code, resident = classify_cloud_tier(total_mb)
                self.gpu = CloudGpuInfo(
                    name=self.gpu.name,
                    vram_total_mb=total_mb,
                    vram_free_mb=free_mb,
                    cloud_tier=tier,
                    tier_code=code,
                    resident_mode=resident,
                )
        except Exception:
            pass
        return self.gpu

    def _custom_runner(self, spec: CloudSlotSpec) -> SlotRunnerFn | None:
        return self._custom_runners.get(spec.model_id) or self._custom_runners.get(spec.slot)

    def available_specs(self, *, slot: str | None = None) -> list[CloudSlotSpec]:
        vram = self.gpu.vram_total_mb
        out: list[CloudSlotSpec] = []
        for spec in CLOUD_SLOT_SPECS:
            if slot is not None and spec.slot != slot:
                continue
            if self.commercial_only and spec.license_tier != "commercial_safe":
                continue
            if spec.slot in {"restore", "face_restore"} and self._custom_runner(spec) is None:
                continue
            if vram > 0 and spec.min_vram_mb > vram:
                continue
            out.append(spec)
        return out

    def resolve_spec(self, slot: str, model_id: str | None = None) -> CloudSlotSpec | None:
        candidates = self.available_specs(slot=slot)
        if not candidates:
            return None
        if model_id:
            for spec in candidates:
                if spec.model_id == model_id:
                    return spec
            return None
        # Highest VRAM / highest quality eligible model first
        candidates.sort(key=lambda s: (s.min_vram_mb, s.max_input_size), reverse=True)
        return candidates[0]

    def loaded_model_ids(self) -> set[str]:
        return set(self._loaded_models.keys())

    @staticmethod
    def _teardown_loaded_entry(entry: Any) -> None:
        """Detach Diffusers/Accelerate offload hooks and move modules off GPU to avoid VRAM leaks."""
        raw_objs = list(entry) if isinstance(entry, tuple) else [entry]
        objs: list[Any] = []
        for obj in raw_objs:
            objs.append(obj)
            inner = getattr(obj, "model", None)
            if inner is not None and inner is not obj:
                objs.append(inner)
        for obj in objs:
            if obj is None or isinstance(obj, (bool, int, float, str)):
                continue
            for hook_method in ("maybe_free_model_hooks", "remove_all_hooks"):
                fn = getattr(obj, hook_method, None)
                if callable(fn):
                    with contextlib.suppress(Exception):
                        fn()
            to_fn = getattr(obj, "to", None)
            if callable(to_fn):
                with contextlib.suppress(Exception):
                    to_fn("cpu")

    def _release_cuda_cache(self) -> None:
        gc.collect()
        try:
            import torch  # type: ignore[import-not-found]

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                if hasattr(torch.cuda, "ipc_collect"):
                    torch.cuda.ipc_collect()
        except Exception:
            pass

    def unload(self, model_id: str | None = None) -> dict[str, Any]:
        """Explicitly evict one or all loaded models from VRAM and refresh free VRAM stats."""
        if model_id:
            entry = self._loaded_models.pop(model_id, None)
            if entry is not None:
                self._teardown_loaded_entry(entry)
                removed = [model_id]
            else:
                removed = []
        else:
            removed = list(self._loaded_models.keys())
            entries = list(self._loaded_models.values())
            self._loaded_models.clear()
            for entry in entries:
                self._teardown_loaded_entry(entry)
        self._release_cuda_cache()
        self.refresh_vram()
        return {
            "ok": True,
            "unloaded": removed,
            "remaining": sorted(self._loaded_models.keys()),
            "vram_free_mb": self.gpu.vram_free_mb,
            "vram_total_mb": self.gpu.vram_total_mb,
        }

    def _evict_if_not_resident(self, keep_model_id: str) -> None:
        if self.gpu.resident_mode:
            return
        to_drop = [mid for mid in self._loaded_models if mid != keep_model_id]
        for mid in to_drop:
            entry = self._loaded_models.pop(mid, None)
            if entry is not None:
                self._teardown_loaded_entry(entry)
        if to_drop:
            self._release_cuda_cache()

    @staticmethod
    def _resolve_torch_dtype(precision: str) -> Any:
        import torch  # type: ignore[import-not-found]

        if precision in ("bf16", "fp8"):
            if torch.cuda.is_available() and hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported():
                return torch.bfloat16
            # Turing T4 (sm_75) and CPU fallback do not support native CUDA BF16 reliably.
            return torch.float16 if torch.cuda.is_available() else torch.float32
        if precision == "fp16":
            return torch.float16 if torch.cuda.is_available() else torch.float32
        return torch.float32

    @staticmethod
    def _aspect_dims_32(orig_w: int, orig_h: int, max_size: int) -> tuple[int, int]:
        import math

        if orig_w <= 0 or orig_h <= 0:
            side = max(256, (max_size // 32) * 32)
            return side, side
        ratio = max(0.25, min(4.0, float(orig_w) / float(orig_h)))
        root = math.sqrt(ratio)
        w = max(256, min(max_size, int(round(max_size * root / 32.0)) * 32))
        h = max(256, min(max_size, int(round(max_size / root / 32.0)) * 32))
        return w, h

    def _load_birefnet_pipeline(self, spec: CloudSlotSpec) -> Any:
        import torch  # type: ignore[import-not-found]
        from transformers import AutoModelForImageSegmentation  # type: ignore[import-not-found]

        dtype = self._resolve_torch_dtype(spec.precision)
        model = AutoModelForImageSegmentation.from_pretrained(
            spec.hf_repo,
            trust_remote_code=True,
            torch_dtype=dtype,
        )
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device).eval()
        return (model, device, dtype)

    @staticmethod
    def _unpack_birefnet_prediction(raw_output: Any) -> np.ndarray:
        """Normalize BiRefNet list/tuple/ModelOutput/4D-tensor outputs into a 2D [0, 1] probability map."""
        out = raw_output[-1] if isinstance(raw_output, (list, tuple)) else raw_output
        if hasattr(out, "logits"):
            out = out.logits
        probs = out.sigmoid().float().cpu()
        while probs.ndim > 2:
            probs = probs[0]
        return np.asarray(probs.numpy(), dtype=np.float32)

    def _run_birefnet(
        self,
        spec: CloudSlotSpec,
        image: Image.Image,
        params: dict[str, Any],
    ) -> SlotInferenceOutput:
        import torch  # type: ignore[import-not-found]
        from torchvision import transforms  # type: ignore[import-not-found]

        if spec.model_id not in self._loaded_models:
            self._evict_if_not_resident(spec.model_id)
            self._loaded_models[spec.model_id] = self._load_birefnet_pipeline(spec)
        model, device, dtype = self._loaded_models[spec.model_id]
        # Cap BiRefNet resolution safely on <=26 GB GPUs (e.g. Colab L4 24GB) to avoid DINOv3-L OOM.
        vram_cap = 2048 if (0 < self.gpu.vram_total_mb < 32768) else spec.max_input_size
        req_size = min(int(params.get("input_size", spec.max_input_size)), spec.max_input_size, vram_cap)
        # Round to multiple of 32 for ViT / DINOv3 patch alignment
        target_size = max(512, (req_size // 32) * 32)
        orig_w, orig_h = image.size

        def _infer_at(edge: int) -> np.ndarray:
            tf = transforms.Compose([
                transforms.Resize((edge, edge)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ])
            tensor = tf(image.convert("RGB")).unsqueeze(0).to(device=device, dtype=dtype)
            with torch.inference_mode():
                return self._unpack_birefnet_prediction(model(tensor))

        try:
            preds = _infer_at(target_size)
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and target_size > 1024:
                _LOG.warning("BiRefNet OOM at %dpx; clearing cache and retrying at %dpx", target_size, target_size // 2)
                self._release_cuda_cache()
                target_size = max(512, ((target_size // 2) // 32) * 32)
                preds = _infer_at(target_size)
            else:
                self._release_cuda_cache()
                raise

        alpha16 = np.clip(np.round(preds * 65535.0), 0, 65535).astype(np.uint16)
        mask_img = Image.fromarray(alpha16).resize(
            (orig_w, orig_h), Image.Resampling.BICUBIC
        )
        return SlotInferenceOutput(
            image=mask_img,
            output_kind="mask16",
            metadata={"resolved_input_size": target_size, "hf_repo": spec.hf_repo},
        )

    def _run_human_parsing(
        self,
        spec: CloudSlotSpec,
        image: Image.Image,
        params: dict[str, Any],
    ) -> SlotInferenceOutput:
        import torch  # type: ignore[import-not-found]
        import torch.nn.functional as F  # type: ignore[import-not-found]
        from transformers import (  # type: ignore[import-not-found]
            AutoImageProcessor,
            AutoModelForSemanticSegmentation,
        )

        if spec.model_id not in self._loaded_models:
            self._evict_if_not_resident(spec.model_id)
            dtype = self._resolve_torch_dtype(spec.precision)
            device = "cuda" if torch.cuda.is_available() else "cpu"
            processor = AutoImageProcessor.from_pretrained(spec.hf_repo, trust_remote_code=True)
            model = AutoModelForSemanticSegmentation.from_pretrained(
                spec.hf_repo,
                trust_remote_code=True,
                torch_dtype=dtype,
            )
            model.to(device).eval()
            self._loaded_models[spec.model_id] = (processor, model, device, dtype)

        processor, model, device, dtype = self._loaded_models[spec.model_id]
        orig_w, orig_h = image.size
        inputs = processor(images=image.convert("RGB"), return_tensors="pt")
        inputs = {
            k: v.to(device=device, dtype=dtype if v.is_floating_point() else v.dtype)
            for k, v in inputs.items()
        }
        with torch.inference_mode():
            outputs = model(**inputs)
            logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]
            upsampled = F.interpolate(
                logits.float(),
                size=(orig_h, orig_w),
                mode="bilinear",
                align_corners=False,
            )
            labels = upsampled.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)
        num_classes = int(logits.shape[1]) if logits.ndim >= 2 else 28
        schema = "schp_18" if num_classes <= 18 else "sapiens_28"
        label_img = Image.fromarray(labels, mode="L")
        return SlotInferenceOutput(
            image=label_img,
            output_kind="mask16",
            metadata={
                "schema": schema,
                "num_classes": num_classes,
                "hf_repo": spec.hf_repo,
                "requested_size": params.get("input_size", spec.max_input_size),
            },
        )

    def _run_relight_normals(
        self,
        spec: CloudSlotSpec,
        image: Image.Image,
        params: dict[str, Any],
    ) -> SlotInferenceOutput:
        import torch  # type: ignore[import-not-found]
        import torch.nn.functional as F  # type: ignore[import-not-found]
        from transformers import AutoImageProcessor, AutoModel  # type: ignore[import-not-found]

        if spec.model_id not in self._loaded_models:
            self._evict_if_not_resident(spec.model_id)
            dtype = self._resolve_torch_dtype(spec.precision)
            device = "cuda" if torch.cuda.is_available() else "cpu"
            processor = AutoImageProcessor.from_pretrained(spec.hf_repo, trust_remote_code=True)
            model = AutoModel.from_pretrained(
                spec.hf_repo,
                trust_remote_code=True,
                torch_dtype=dtype,
            )
            model.to(device).eval()
            self._loaded_models[spec.model_id] = (processor, model, device, dtype)

        processor, model, device, dtype = self._loaded_models[spec.model_id]
        orig_w, orig_h = image.size
        inputs = processor(images=image.convert("RGB"), return_tensors="pt")
        inputs = {
            k: v.to(device=device, dtype=dtype if v.is_floating_point() else v.dtype)
            for k, v in inputs.items()
        }
        with torch.inference_mode():
            outputs = model(**inputs)
            if isinstance(outputs, dict) and "normal" in outputs:
                raw_normals = outputs["normal"]
            elif hasattr(outputs, "normal"):
                raw_normals = outputs.normal
            elif hasattr(outputs, "logits"):
                raw_normals = outputs.logits
            else:
                raw_normals = outputs[0]
            if raw_normals.ndim == 3:
                raw_normals = raw_normals.unsqueeze(0)
            upsampled = F.interpolate(
                raw_normals[:, :3].float(),
                size=(orig_h, orig_w),
                mode="bilinear",
                align_corners=False,
            )[0]
            arr = upsampled.permute(1, 2, 0).cpu().numpy()
        norm = np.sqrt(np.sum(arr * arr, axis=2, keepdims=True))
        unit = arr / np.maximum(norm, 1e-5)
        rgb = np.clip(np.rint((unit * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
        return SlotInferenceOutput(
            image=Image.fromarray(rgb, mode="RGB"),
            output_kind="normal_rgb",
            metadata={
                "hf_repo": spec.hf_repo,
                "requested_size": params.get("input_size", spec.max_input_size),
            },
        )

    @staticmethod
    def _build_diffusers_call_kwargs(
        pipe: Any,
        image: Image.Image,
        refs: list[Image.Image],
        *,
        mask: Image.Image | None,
        prompt: str,
        steps: int,
        guidance: float,
        generator: Any,
        width: int | None = None,
        height: int | None = None,
    ) -> dict[str, Any]:
        """Inspect `pipe.__call__` signature to route multi-ref, mask, and aspect dims cleanly."""
        import inspect

        rgb_img = image.convert("RGB")
        ref_rgbs = [r.convert("RGB") for r in refs]
        try:
            sig = inspect.signature(pipe.__call__)
            sig_params = sig.parameters
            accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values())
        except (TypeError, ValueError):
            sig_params = {}
            accepts_var_kw = True

        def _accepts(name: str) -> bool:
            return name in sig_params or accepts_var_kw

        kwargs: dict[str, Any] = {}
        if _accepts("prompt"):
            kwargs["prompt"] = prompt
        if _accepts("image"):
            kwargs["image"] = rgb_img
        if _accepts("num_inference_steps"):
            kwargs["num_inference_steps"] = steps
        if _accepts("guidance_scale"):
            kwargs["guidance_scale"] = guidance
        if generator is not None and _accepts("generator"):
            kwargs["generator"] = generator
        if width is not None and "width" in sig_params:
            kwargs["width"] = width
        if height is not None and "height" in sig_params:
            kwargs["height"] = height

        if ref_rgbs:
            if "reference_images" in sig_params:
                kwargs["reference_images"] = ref_rgbs
            elif "ref_images" in sig_params:
                kwargs["ref_images"] = ref_rgbs
            elif _accepts("image"):
                # QwenImageEditPlusPipeline / Flux2Pipeline accept `image=[src, *refs]`
                kwargs["image"] = [rgb_img, *ref_rgbs]
        if mask is not None and "mask_image" in sig_params:
            kwargs["mask_image"] = mask.convert("L")
        return kwargs

    def _run_diffusers_edit(
        self,
        spec: CloudSlotSpec,
        image: Image.Image,
        refs: list[Image.Image],
        params: dict[str, Any],
        *,
        mask: Image.Image | None = None,
    ) -> SlotInferenceOutput:
        import torch  # type: ignore[import-not-found]
        from diffusers import (  # type: ignore[import-not-found]
            AutoPipelineForImage2Image,
            DiffusionPipeline,
        )

        if spec.model_id not in self._loaded_models:
            self._evict_if_not_resident(spec.model_id)
            dtype = self._resolve_torch_dtype(spec.precision)
            try:
                pipe = DiffusionPipeline.from_pretrained(
                    spec.hf_repo,
                    torch_dtype=dtype,
                    trust_remote_code=True,
                )
            except Exception:
                pipe = AutoPipelineForImage2Image.from_pretrained(
                    spec.hf_repo,
                    torch_dtype=dtype,
                    trust_remote_code=True,
                )
            if self.gpu.resident_mode or not hasattr(pipe, "enable_model_cpu_offload"):
                pipe.to("cuda" if torch.cuda.is_available() else "cpu")
                use_cpu_gen = not torch.cuda.is_available()
            else:
                pipe.enable_model_cpu_offload()
                # Diffusers model_cpu_offload expects CPU generator to avoid device mismatch errors.
                use_cpu_gen = True
            self._loaded_models[spec.model_id] = (pipe, use_cpu_gen)

        pipe, use_cpu_gen = self._loaded_models[spec.model_id]
        prompt = str(
            params.get(
                "prompt",
                "Natural studio portrait retouching preserving exact facial identity and skin pores.",
            )
        )
        steps = max(1, min(60, int(params.get("steps", spec.default_steps))))
        guidance = max(0.0, min(20.0, float(params.get("guidance", spec.default_guidance))))
        seed = int(params.get("seed", 42))
        gen_device = "cpu" if use_cpu_gen else ("cuda" if torch.cuda.is_available() else "cpu")
        generator = torch.Generator(device=gen_device).manual_seed(seed)

        orig_w, orig_h = image.size
        req_max = min(int(params.get("input_size", spec.max_input_size)), spec.max_input_size)
        target_w, target_h = self._aspect_dims_32(orig_w, orig_h, req_max)
        work_img = image.convert("RGB").resize((target_w, target_h), Image.Resampling.LANCZOS)
        work_mask = mask.convert("L").resize((target_w, target_h), Image.Resampling.NEAREST) if mask is not None else None

        kwargs = self._build_diffusers_call_kwargs(
            pipe,
            work_img,
            refs,
            mask=work_mask,
            prompt=prompt,
            steps=steps,
            guidance=guidance,
            generator=generator,
            width=target_w,
            height=target_h,
        )
        try:
            with torch.inference_mode():
                out_obj = pipe(**kwargs)
        except RuntimeError as exc:
            self._release_cuda_cache()
            raise exc
        result = out_obj.images[0] if hasattr(out_obj, "images") else out_obj[0]
        if result.size != (orig_w, orig_h):
            result = result.resize((orig_w, orig_h), Image.Resampling.LANCZOS)
        has_alpha = "A" in result.getbands()
        return SlotInferenceOutput(
            image=result.convert("RGBA") if has_alpha else result.convert("RGB"),
            output_kind="rgba" if has_alpha else "rgb",
            metadata={
                "hf_repo": spec.hf_repo,
                "steps": steps,
                "seed": seed,
                "ref_count": len(refs),
                "resolved_width": target_w,
                "resolved_height": target_h,
            },
        )

    def _run_depth(
        self,
        spec: CloudSlotSpec,
        image: Image.Image,
        params: dict[str, Any],
    ) -> SlotInferenceOutput:
        import torch  # type: ignore[import-not-found]
        from transformers import pipeline as hf_pipeline  # type: ignore[import-not-found]

        if spec.model_id not in self._loaded_models:
            self._evict_if_not_resident(spec.model_id)
            device = 0 if torch.cuda.is_available() else -1
            dtype = self._resolve_torch_dtype(spec.precision)
            self._loaded_models[spec.model_id] = hf_pipeline(
                task="depth-estimation",
                model=spec.hf_repo,
                device=device,
                torch_dtype=dtype,
            )

        pipe = self._loaded_models[spec.model_id]
        orig_w, orig_h = image.size
        out = pipe(image.convert("RGB"))
        depth_raw = out["predicted_depth"]
        arr = depth_raw.detach().float().cpu().numpy() if hasattr(depth_raw, "detach") else np.asarray(depth_raw, dtype=np.float32)
        arr = np.squeeze(arr)
        p_low, p_high = float(np.percentile(arr, 1.0)), float(np.percentile(arr, 99.0))
        norm = np.clip((arr - p_low) / max(1e-5, p_high - p_low), 0.0, 1.0)
        depth16 = np.clip(np.round(norm * 65535.0), 0, 65535).astype(np.uint16)
        depth_img = Image.fromarray(depth16).resize((orig_w, orig_h), Image.Resampling.BICUBIC)
        return SlotInferenceOutput(
            image=depth_img,
            output_kind="depth16",
            metadata={"hf_repo": spec.hf_repo, "requested_size": params.get("input_size", spec.max_input_size)},
        )

    def _run_inpaint(
        self,
        spec: CloudSlotSpec,
        image: Image.Image,
        mask: Image.Image | None,
        params: dict[str, Any],
    ) -> SlotInferenceOutput:
        import torch  # type: ignore[import-not-found]
        from diffusers import AutoPipelineForInpainting  # type: ignore[import-not-found]

        if mask is None:
            raise ValueError("The inpaint slot requires a mask image.")
        if spec.model_id not in self._loaded_models:
            self._evict_if_not_resident(spec.model_id)
            dtype = self._resolve_torch_dtype(spec.precision)
            pipe = AutoPipelineForInpainting.from_pretrained(spec.hf_repo, torch_dtype=dtype)
            if self.gpu.resident_mode or not hasattr(pipe, "enable_model_cpu_offload"):
                pipe.to("cuda" if torch.cuda.is_available() else "cpu")
                use_cpu_gen = not torch.cuda.is_available()
            else:
                pipe.enable_model_cpu_offload()
                use_cpu_gen = True
            self._loaded_models[spec.model_id] = (pipe, use_cpu_gen)

        pipe, use_cpu_gen = self._loaded_models[spec.model_id]
        prompt = str(params.get("prompt", "clean natural background seamless continuation"))
        steps = max(1, min(60, int(params.get("steps", spec.default_steps))))
        guidance = max(0.0, min(20.0, float(params.get("guidance", spec.default_guidance))))
        seed = int(params.get("seed", 42))
        gen_device = "cpu" if use_cpu_gen else ("cuda" if torch.cuda.is_available() else "cpu")
        generator = torch.Generator(device=gen_device).manual_seed(seed)
        orig_w, orig_h = image.size
        target_w, target_h = self._aspect_dims_32(orig_w, orig_h, spec.max_input_size)
        work_img = image.convert("RGB").resize((target_w, target_h), Image.Resampling.LANCZOS)
        work_mask = mask.convert("L").resize((target_w, target_h), Image.Resampling.NEAREST)
        kwargs = self._build_diffusers_call_kwargs(
            pipe,
            work_img,
            [],
            mask=work_mask,
            prompt=prompt,
            steps=steps,
            guidance=guidance,
            generator=generator,
            width=target_w,
            height=target_h,
        )
        try:
            with torch.inference_mode():
                out_obj = pipe(**kwargs)
        except RuntimeError as exc:
            self._release_cuda_cache()
            raise exc
        result = out_obj.images[0] if hasattr(out_obj, "images") else out_obj[0]
        if result.size != (orig_w, orig_h):
            result = result.resize((orig_w, orig_h), Image.Resampling.LANCZOS)
        return SlotInferenceOutput(
            image=result.convert("RGB"),
            output_kind="rgb",
            metadata={"hf_repo": spec.hf_repo, "steps": steps, "seed": seed},
        )

    def run_slot(
        self,
        spec: CloudSlotSpec,
        image: Image.Image,
        *,
        mask: Image.Image | None = None,
        refs: list[Image.Image] | None = None,
        params: dict[str, Any] | None = None,
    ) -> SlotInferenceOutput:
        """Dispatch inference to a custom hook or built-in lazy PyTorch loader."""
        req_params = dict(params or {})
        extra_refs = list(refs or [])

        # Custom hook (by model_id or by slot) enables pluggable specialized models & unit testing
        hook = self._custom_runner(spec)
        if hook is not None:
            self._evict_if_not_resident(spec.model_id)
            self._loaded_models[spec.model_id] = True
            return hook(spec, image, mask, extra_refs, req_params)

        if spec.slot == "matte":
            return self._run_birefnet(spec, image, req_params)
        if spec.slot == "human_parsing":
            return self._run_human_parsing(spec, image, req_params)
        if spec.slot == "depth":
            return self._run_depth(spec, image, req_params)
        if spec.slot == "relight":
            return self._run_relight_normals(spec, image, req_params)
        if spec.slot == "inpaint":
            return self._run_inpaint(spec, image, mask, req_params)
        if spec.slot in ("generative_retouch", "generative_edit", "generative_relight"):
            return self._run_diffusers_edit(spec, image, extra_refs, req_params, mask=mask)

        raise NotImplementedError(
            f"Install the inference plugin for {spec.model_id} in the worker image. See cloud_worker/README.md."
        )

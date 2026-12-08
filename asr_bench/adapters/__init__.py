"""Adapter registry mapping ``models.yaml`` engine names to ``BaseAdapter`` implementations."""

from __future__ import annotations

from asr_bench.adapters.base import (
    DEFAULT_ASR_VENV_BIN,
    DEFAULT_SERVICE_UNIT,
    AdapterContext,
    AdapterRunResult,
    BaseAdapter,
    VramMonitor,
    gpu_env,
    pause_asr_service,
    query_gpu_info,
    query_gpu_vram_mib,
    resolve_asr_venv_bin,
    sanitize_error_text,
    service_is_active,
    set_service,
    terminate_process_group,
)
from asr_bench.adapters.docker_vllm_adapter import DockerVllmAdapter
from asr_bench.adapters.faster_whisper_adapter import FasterWhisperAdapter
from asr_bench.adapters.onnx_adapter import OnnxAsrAdapter
from asr_bench.adapters.transformers_adapter import TransformersAdapter
from asr_bench.adapters.vllm_adapter import VllmAdapter

_ADAPTER_REGISTRY: dict[str, type[BaseAdapter]] = {
    "vllm": VllmAdapter,
    "transformers": TransformersAdapter,
    "faster-whisper": FasterWhisperAdapter,
    "onnx-asr": OnnxAsrAdapter,
    "docker-vllm": DockerVllmAdapter,
}


def register_adapter(engine: str, adapter_cls: type[BaseAdapter]) -> None:
    """Register or override an engine adapter class in the runtime registry."""
    _ADAPTER_REGISTRY[str(engine)] = adapter_cls


def list_engines() -> tuple[str, ...]:
    """Return registered adapter engine identifiers."""
    return tuple(_ADAPTER_REGISTRY.keys())


def get_adapter(engine: str) -> BaseAdapter:
    """Instantiate the registered adapter for ``engine``."""
    cls = _ADAPTER_REGISTRY.get(engine)
    if cls is None:
        supported = ", ".join(sorted(_ADAPTER_REGISTRY))
        raise ValueError(f"Unknown ASR engine {engine!r}; supported engines: {supported}")
    return cls()


__all__ = [
    "DEFAULT_ASR_VENV_BIN",
    "DEFAULT_SERVICE_UNIT",
    "AdapterContext",
    "AdapterRunResult",
    "BaseAdapter",
    "DockerVllmAdapter",
    "FasterWhisperAdapter",
    "OnnxAsrAdapter",
    "TransformersAdapter",
    "VllmAdapter",
    "VramMonitor",
    "get_adapter",
    "gpu_env",
    "list_engines",
    "pause_asr_service",
    "query_gpu_info",
    "query_gpu_vram_mib",
    "register_adapter",
    "resolve_asr_venv_bin",
    "sanitize_error_text",
    "service_is_active",
    "set_service",
    "terminate_process_group",
]

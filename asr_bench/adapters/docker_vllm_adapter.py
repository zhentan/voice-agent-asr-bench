"""Optional Docker ``vllm/vllm-openai`` loopback benchmark adapter with guaranteed cleanup."""

from __future__ import annotations

import os
import secrets
import shutil
import subprocess
import tempfile
import time
import uuid
from pathlib import Path
from typing import Sequence

from asr_bench.adapters.base import (
    AdapterContext,
    AdapterRunResult,
    BaseAdapter,
    gpu_env,
    sigterm_guard,
)
from asr_bench.adapters.vllm_adapter import (
    LoopbackHttpTranscriber,
    benchmark_loopback_transcriber,
    ensure_loopback_port_available,
    terminate_process_group,
    wait_for_vllm_ready,
)
from asr_bench.schema import ModelSpec, PromptClip

DEFAULT_DOCKER_VLLM_IMAGE = "vllm/vllm-openai:cohere-asr-v2"


def check_docker_available() -> str:
    """Return path to ``docker`` CLI if installed and reachable, else raise actionable error."""
    docker_bin = shutil.which("docker")
    if not docker_bin:
        raise RuntimeError(
            "Docker CLI is not installed or not on PATH; install Docker + NVIDIA Container Toolkit "
            "to run docker-vllm models."
        )
    probe = subprocess.run(
        [docker_bin, "info"],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        timeout=10,
    )
    if probe.returncode != 0:
        raise RuntimeError(
            "Docker daemon is unavailable or permission was denied; start dockerd / check group membership."
        )
    return docker_bin


def build_docker_vllm_command(
    docker_bin: str,
    container_name: str,
    spec: ModelSpec,
    *,
    gpu_id: str,
    port: int,
    api_key: str | None = None,
) -> list[str]:
    """Build a strictly loopback-published ``docker run`` command for vLLM OpenAI server."""
    args = spec.engine_args or {}
    image = str(args.get("image") or DEFAULT_DOCKER_VLLM_IMAGE)
    cmd = [
        docker_bin,
        "run",
        "--rm",
        "--name",
        container_name,
        "--gpus",
        f"device={gpu_id}",
        "--ipc=host",
        "-e",
        "CUDA_DEVICE_ORDER=PCI_BUS_ID",
        "--publish",
        f"127.0.0.1:{port}:8000",
    ]
    hf_cache = Path.home() / ".cache" / "huggingface"
    if args.get("mount_hf_cache", True) and hf_cache.is_dir():
        cmd.extend(["-v", f"{hf_cache}:/root/.cache/huggingface"])
    if os.environ.get("HF_TOKEN"):
        # Pass env var name only so token value never appears in argv or logs
        cmd.extend(["-e", "HF_TOKEN"])

    cmd.append(image)
    cmd.extend(["--model", spec.hf_repo, "--host", "0.0.0.0", "--port", "8000"])
    if args.get("max_model_len") is not None:
        cmd.extend(["--max-model-len", str(args["max_model_len"])])
    if args.get("gpu_memory_utilization") is not None:
        cmd.extend(["--gpu-memory-utilization", str(args["gpu_memory_utilization"])])
    if args.get("dtype") is not None:
        cmd.extend(["--dtype", str(args["dtype"])])
    if args.get("served_model_name") is not None:
        cmd.extend(["--served-model-name", str(args["served_model_name"])])
    for extra in args.get("extra_args") or []:
        extra_str = str(extra)
        if extra_str == "--api-key" or extra_str.startswith("--api-key="):
            raise ValueError("ModelSpec.engine_args.extra_args must not override --api-key")
        cmd.append(extra_str)
    if api_key:
        cmd.append(f"--api-key={api_key}")
    return cmd


def force_remove_container(docker_bin: str, container_name: str) -> None:
    """Force-remove a temporary Docker container (safe no-op if already removed)."""
    try:
        subprocess.run(
            [docker_bin, "rm", "-f", container_name],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=20,
        )
    except Exception:
        pass


class DockerVllmAdapter(BaseAdapter):
    """Loopback Docker vLLM adapter (e.g. ``vllm/vllm-openai:cohere-asr-v2``)."""

    engine = "docker-vllm"

    def run(
        self,
        spec: ModelSpec,
        clips: Sequence[PromptClip],
        ctx: AdapterContext,
    ) -> AdapterRunResult:
        if not clips:
            raise ValueError("Cannot benchmark an empty clip list")
        docker_bin = check_docker_available()
        ensure_loopback_port_available(ctx.port)
        args = spec.engine_args or {}
        image = str(args.get("image") or DEFAULT_DOCKER_VLLM_IMAGE)
        served_model = str(args.get("served_model_name") or spec.hf_repo)
        language = args.get("language")
        container_name = f"asr-bench-{spec.model_id}-{uuid.uuid4().hex[:8]}"
        api_key = secrets.token_hex(24)
        cmd = build_docker_vllm_command(
            docker_bin,
            container_name,
            spec,
            gpu_id=ctx.gpu_id,
            port=ctx.port,
            api_key=api_key,
        )

        tmp_log = tempfile.NamedTemporaryFile(
            prefix=f"asr-bench-docker-{spec.model_id}-",
            suffix=".log",
            delete=False,
        )
        log_path = Path(tmp_log.name)
        with sigterm_guard():
            t_boot = time.monotonic()
            proc = subprocess.Popen(
                cmd,
                env=gpu_env(ctx.gpu_id),
                stdout=tmp_log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            tmp_log.close()
            try:
                wait_for_vllm_ready(
                    ctx.port,
                    proc,
                    expected_model=served_model,
                    api_key=api_key,
                    timeout_s=max(ctx.timeout_s, 420.0),
                    log_path=log_path,
                )
                cold_load_s = round(time.monotonic() - t_boot, 2)
                with LoopbackHttpTranscriber(
                    url=f"http://127.0.0.1:{ctx.port}/v1/audio/transcriptions",
                    model=served_model,
                    language=str(language) if language else None,
                    api_key=api_key,
                    timeout_s=60.0,
                    proc=proc,
                ) as transcriber:
                    per_clip, peak_vram = benchmark_loopback_transcriber(
                        transcriber,
                        clips,
                        repeats=ctx.repeats,
                        gpu_id=ctx.gpu_id,
                        dataset_dir=ctx.dataset_dir,
                    )
                return AdapterRunResult(
                    engine_version=image,
                    cold_load_s=cold_load_s,
                    peak_vram_mib=peak_vram,
                    per_clip=per_clip,
                )
            finally:
                force_remove_container(docker_bin, container_name)
                terminate_process_group(proc, timeout_s=10.0)
                try:
                    log_path.unlink(missing_ok=True)
                except OSError:
                    pass
                time.sleep(1.0)

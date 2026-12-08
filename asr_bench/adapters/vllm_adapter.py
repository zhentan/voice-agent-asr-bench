"""Loopback vLLM ``/v1/audio/transcriptions`` benchmark adapter (stdlib HTTP client)."""

from __future__ import annotations

import http.client
import json
import secrets
import select
import shutil
import socket
import statistics
import subprocess
import tempfile
import time
import urllib.parse
import uuid
from pathlib import Path
from typing import Any, Sequence

from asr_bench.adapters.base import (
    AdapterContext,
    AdapterRunResult,
    BaseAdapter,
    child_process_preexec,
    gpu_env,
    query_gpu_vram_mib,
    resolve_asr_venv_bin,
    sanitize_error_text,
    sigterm_guard,
    terminate_process_group,
)
from asr_bench.schema import ModelSpec, PromptClip

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def validate_loopback_url(url: str) -> str:
    """Ensure ``url`` uses plain ``http://`` on a loopback host."""
    parsed = urllib.parse.urlsplit(url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "http" or host not in LOOPBACK_HOSTS:
        raise ValueError(f"Loopback HTTP URL required, got {url!r}")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError(f"Loopback URL must not include credentials, query, or fragment: {url!r}")
    return url


def ensure_loopback_port_available(port: int, host: str = "127.0.0.1") -> None:
    """Fail fast if ``host:port`` has an active listener, while allowing ``TIME_WAIT`` reuse."""
    port_num = int(port)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(0.25)
        if probe.connect_ex((host, port_num)) == 0:
            raise RuntimeError(
                f"Loopback port {host}:{port_num} is already occupied; refusing to launch vLLM"
            )
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, port_num))
            sock.listen(1)
        except OSError as err:
            raise RuntimeError(
                f"Loopback port {host}:{port_num} is already in use; refusing to launch vLLM"
            ) from err


def encode_multipart_wav(
    wav_bytes: bytes,
    model: str,
    language: str | None = None,
    *,
    filename: str = "audio.wav",
) -> tuple[bytes, str]:
    """Encode a stdlib ``multipart/form-data`` request body for OpenAI audio transcriptions."""
    boundary = f"----AsrBench{uuid.uuid4().hex}"
    while boundary.encode("ascii") in wav_bytes:
        boundary = f"----AsrBench{uuid.uuid4().hex}"
    sep = f"--{boundary}\r\n".encode("ascii")
    parts: list[bytes] = [
        sep,
        (
            f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
            "Content-Type: audio/wav\r\n\r\n"
        ).encode("ascii"),
        wav_bytes,
        b"\r\n",
        sep,
        b'Content-Disposition: form-data; name="model"\r\n\r\n',
        model.encode("utf-8"),
        b"\r\n",
    ]
    if language:
        parts.extend(
            (
                sep,
                b'Content-Disposition: form-data; name="language"\r\n\r\n',
                language.encode("utf-8"),
                b"\r\n",
            )
        )
    parts.append(f"--{boundary}--\r\n".encode("ascii"))
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def _socket_is_stale(sock: Any) -> bool:
    if sock is None:
        return True
    try:
        readable, _, _ = select.select([sock], [], [], 0.0)
        return bool(readable)
    except (OSError, TypeError, ValueError):
        return False


class LoopbackHttpTranscriber:
    """Persistent authenticated stdlib ``HTTPConnection`` client for loopback vLLM audio."""

    def __init__(
        self,
        url: str,
        model: str,
        *,
        language: str | None = None,
        api_key: str | None = None,
        timeout_s: float = 60.0,
        proc: subprocess.Popen[Any] | None = None,
        opener: urllib.request.OpenerDirector | None = None,
        verify_connection: bool | None = None,
        verify_model: bool = True,
    ) -> None:
        self.url = validate_loopback_url(url)
        parsed = urllib.parse.urlsplit(self.url)
        self._host = str(parsed.hostname)
        self._port = int(parsed.port or 80)
        self._path = parsed.path or "/v1/audio/transcriptions"
        if self._path.endswith("/audio/transcriptions"):
            self._models_path = self._path[: -len("/audio/transcriptions")] + "/models"
        else:
            self._models_path = "/v1/models"
        self.model = model.strip()
        self.language = (language or "").strip() or None
        self._api_key = (api_key or "").strip() or None
        self.timeout_s = float(timeout_s)
        self._proc = proc
        self._opener = opener
        self._verify_model = bool(verify_model)
        self._verify_connection = (
            bool(verify_connection)
            if verify_connection is not None
            else bool(self._api_key or self._verify_model)
        )
        self._conn: http.client.HTTPConnection | None = None
        self._auth_sock: Any = None

    def close(self) -> None:
        conn = self._conn
        self._conn = None
        self._auth_sock = None
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    def __enter__(self) -> LoopbackHttpTranscriber:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _check_proc_alive(self) -> None:
        if self._proc is not None and self._proc.poll() is not None:
            raise RuntimeError(f"vLLM server exited (code {self._proc.returncode}) before audio request")

    def _open_and_authenticate(self) -> http.client.HTTPConnection:
        self.close()
        self._check_proc_alive()
        conn = http.client.HTTPConnection(self._host, self._port, timeout=self.timeout_s)
        try:
            conn.connect()
            sock = conn.sock
            if sock is None:
                raise RuntimeError(f"Failed to establish TCP connection to {self._host}:{self._port}")
            if self._verify_connection:
                if self._api_key:
                    conn.request(
                        "GET",
                        self._models_path,
                        headers={"Accept": "application/json", "Connection": "keep-alive"},
                    )
                    unauth_resp = conn.getresponse()
                    unauth_resp.read()
                    if unauth_resp.status == 200:
                        raise RuntimeError(
                            f"Loopback server on {self._host}:{self._port} accepted unauthenticated /v1/models; "
                            "refusing to send audio to a foreign server"
                        )
                    if 300 <= unauth_resp.status < 400:
                        raise RuntimeError(f"vLLM HTTP {unauth_resp.status} (redirects refused)")
                    if unauth_resp.status not in (401, 403):
                        raise RuntimeError(
                            f"Loopback server on {self._host}:{self._port} returned HTTP "
                            f"{unauth_resp.status} to unauthenticated /v1/models"
                        )
                    if unauth_resp.will_close or conn.sock is not sock:
                        if unauth_resp.version == 10:
                            conn.close()
                            conn = http.client.HTTPConnection(self._host, self._port, timeout=self.timeout_s)
                            conn.connect()
                            sock = conn.sock
                            if sock is None:
                                raise RuntimeError(f"Failed to reconnect to {self._host}:{self._port}")
                        else:
                            raise RuntimeError(
                                f"Loopback server on {self._host}:{self._port} closed connection during auth probe; "
                                "persistent keep-alive connection required"
                            )

                self._check_proc_alive()
                auth_headers = {"Accept": "application/json", "Connection": "keep-alive"}
                if self._api_key:
                    auth_headers["Authorization"] = f"Bearer {self._api_key}"
                conn.request("GET", self._models_path, headers=auth_headers)
                auth_resp = conn.getresponse()
                raw_models = auth_resp.read()
                if 300 <= auth_resp.status < 400:
                    raise RuntimeError(f"vLLM HTTP {auth_resp.status} (redirects refused)")
                if auth_resp.status in (401, 403):
                    raise RuntimeError(
                        f"Loopback server on {self._host}:{self._port} rejected this launch's API key; "
                        "another server may own the port"
                    )
                if auth_resp.status != 200:
                    detail = raw_models.decode("utf-8", "replace").strip()
                    raise RuntimeError(f"vLLM HTTP {auth_resp.status}: {sanitize_error_text(detail, 240)}")
                if not _models_response_matches(raw_models, self.model if self._verify_model else None):
                    raise RuntimeError(
                        f"vLLM server on {self._host}:{self._port} did not advertise expected model {self.model!r}"
                    )
                if auth_resp.will_close or conn.sock is not sock:
                    if auth_resp.version == 10:
                        conn.close()
                        conn = http.client.HTTPConnection(self._host, self._port, timeout=self.timeout_s)
                        conn.connect()
                        sock = conn.sock
                        if sock is None:
                            raise RuntimeError(f"Failed to reconnect to {self._host}:{self._port}")
                    else:
                        raise RuntimeError(
                            f"Loopback server on {self._host}:{self._port} closed connection after /v1/models check; "
                            "persistent keep-alive connection required"
                        )

            self._check_proc_alive()
            self._conn = conn
            self._auth_sock = sock
            return conn
        except RuntimeError:
            conn.close()
            raise
        except (OSError, http.client.HTTPException) as err:
            conn.close()
            raise RuntimeError(f"vLLM request failed: {sanitize_error_text(str(err), 240)}") from None

    def transcribe_wav(self, wav_bytes: bytes, *, filename: str = "audio.wav") -> str:
        body, content_type = encode_multipart_wav(
            wav_bytes,
            self.model,
            self.language,
            filename=filename,
        )
        headers = {
            "Accept": "application/json",
            "Content-Type": content_type,
            "Content-Length": str(len(body)),
            "Connection": "keep-alive",
        }
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        if self._opener is not None:
            self._check_proc_alive()
            req = urllib.request.Request(self.url, data=body, method="POST", headers=headers)
            try:
                with self._opener.open(req, timeout=self.timeout_s) as resp:
                    raw = resp.read()
            except urllib.error.HTTPError as err:
                try:
                    with err:
                        detail = err.read(4096).decode("utf-8", "replace").strip()
                except (OSError, http.client.HTTPException):
                    detail = ""
                if 300 <= err.code < 400:
                    raise RuntimeError(f"vLLM HTTP {err.code} (redirects refused)") from None
                raise RuntimeError(f"vLLM HTTP {err.code}: {sanitize_error_text(detail, 240)}") from None
            except (urllib.error.URLError, OSError, http.client.HTTPException) as err:
                reason = getattr(err, "reason", None) or err
                raise RuntimeError(f"vLLM request failed: {sanitize_error_text(str(reason), 240)}") from None
            payload = json.loads(raw.decode("utf-8"))
            if not isinstance(payload, dict) or not isinstance(payload.get("text"), str):
                raise RuntimeError("vLLM transcription response missing string 'text' field")
            return payload["text"].strip()

        for attempt in range(2):
            self._check_proc_alive()
            reused = (
                self._conn is not None
                and self._conn.sock is not None
                and (not self._verify_connection or self._conn.sock is self._auth_sock)
                and not _socket_is_stale(self._conn.sock)
            )
            conn = self._conn if reused and self._conn is not None else self._open_and_authenticate()
            try:
                conn.request("POST", self._path, body=body, headers=headers)
                resp = conn.getresponse()
                raw = resp.read()
            except (
                http.client.RemoteDisconnected,
                http.client.BadStatusLine,
                ConnectionResetError,
                BrokenPipeError,
            ) as err:
                self.close()
                if reused and attempt == 0:
                    self._check_proc_alive()
                    continue
                raise RuntimeError(f"vLLM request failed: {sanitize_error_text(str(err), 240)}") from None
            except (OSError, http.client.HTTPException) as err:
                self.close()
                raise RuntimeError(f"vLLM request failed: {sanitize_error_text(str(err), 240)}") from None

            if resp.will_close:
                self.close()
            if 300 <= resp.status < 400:
                self.close()
                raise RuntimeError(f"vLLM HTTP {resp.status} (redirects refused)")
            if resp.status != 200:
                detail = raw.decode("utf-8", "replace").strip()
                raise RuntimeError(f"vLLM HTTP {resp.status}: {sanitize_error_text(detail, 240)}")
            payload = json.loads(raw.decode("utf-8"))
            if not isinstance(payload, dict) or not isinstance(payload.get("text"), str):
                raise RuntimeError("vLLM transcription response missing string 'text' field")
            return payload["text"].strip()

        raise RuntimeError("vLLM request failed after authenticated reconnect")


def _models_response_matches(raw: bytes, expected_model: str | None) -> bool:
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return False
    if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
        return False
    if expected_model is None:
        return True
    return any(isinstance(item, dict) and item.get("id") == expected_model for item in payload["data"])


def wait_for_vllm_ready(
    port: int,
    proc: subprocess.Popen[Any],
    *,
    expected_model: str | None = None,
    api_key: str | None = None,
    timeout_s: float = 360.0,
    log_path: Path | None = None,
    poll_interval_s: float = 0.5,
) -> None:
    """Poll ``GET http://127.0.0.1:<port>/v1/models`` verifying our per-launch key and model."""
    port_num = int(port)
    validate_loopback_url(f"http://127.0.0.1:{port_num}/v1/models")
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = ""
            if log_path is not None and log_path.is_file():
                tail = sanitize_error_text(
                    log_path.read_text(encoding="utf-8", errors="replace"),
                    max_len=400,
                    tail=True,
                )
            raise RuntimeError(f"vLLM server exited early (code {proc.returncode}): {tail}")
        conn = http.client.HTTPConnection("127.0.0.1", port_num, timeout=2.0)
        try:
            if api_key:
                conn.request("GET", "/v1/models", headers={"Accept": "application/json", "Connection": "keep-alive"})
                unauth_resp = conn.getresponse()
                unauth_resp.read()
                if unauth_resp.status == 200:
                    raise RuntimeError(
                        f"Loopback server on 127.0.0.1:{port_num} accepted unauthenticated /v1/models; "
                        "refusing to send audio to a foreign server"
                    )
                if 300 <= unauth_resp.status < 400:
                    raise RuntimeError(f"vLLM HTTP {unauth_resp.status} (redirects refused)")
                if unauth_resp.status not in (401, 403):
                    time.sleep(poll_interval_s)
                    continue
                if unauth_resp.will_close:
                    conn.close()
                    conn = http.client.HTTPConnection("127.0.0.1", port_num, timeout=2.0)

            headers = {"Accept": "application/json", "Connection": "close"}
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
            conn.request("GET", "/v1/models", headers=headers)
            resp = conn.getresponse()
            raw = resp.read()
            if 300 <= resp.status < 400:
                raise RuntimeError(f"vLLM HTTP {resp.status} (redirects refused)")
            if resp.status == 200:
                if proc.poll() is not None:
                    continue
                if not _models_response_matches(raw, expected_model):
                    raise RuntimeError(
                        f"vLLM server on 127.0.0.1:{port_num} did not advertise expected model {expected_model!r}"
                    )
                return
            if api_key and resp.status in (401, 403):
                raise RuntimeError(
                    f"Loopback server on 127.0.0.1:{port_num} rejected this launch's API key; "
                    "another server may own the port"
                )
        except RuntimeError:
            raise
        except (OSError, http.client.HTTPException):
            pass
        finally:
            conn.close()
        time.sleep(poll_interval_s)
    raise TimeoutError(f"vLLM server did not become ready on 127.0.0.1:{port_num} within {timeout_s:.0f}s")


def benchmark_loopback_transcriber(
    transcriber: LoopbackHttpTranscriber,
    clips: Sequence[PromptClip],
    *,
    repeats: int,
    gpu_id: str,
    dataset_dir: Path | None = None,
) -> tuple[list[dict[str, Any]], int | None]:
    """Run 1 warmup pass + ``repeats`` timed passes per clip against a live loopback server."""
    if not clips:
        raise ValueError("Cannot benchmark an empty clip list")
    first_wav = clips[0].read_wav_bytes(dataset_dir)
    transcriber.transcribe_wav(first_wav, filename=Path(clips[0].wav).name)
    peak_vram = query_gpu_vram_mib(gpu_id)

    per_clip: list[dict[str, Any]] = []
    for clip in clips:
        wav_bytes = clip.read_wav_bytes(dataset_dir)
        fname = Path(clip.wav).name
        lats: list[float] = []
        text = ""
        for _ in range(max(1, repeats)):
            t0 = time.monotonic()
            text = transcriber.transcribe_wav(wav_bytes, filename=fname)
            lats.append(round((time.monotonic() - t0) * 1000.0, 1))
        vram_now = query_gpu_vram_mib(gpu_id)
        if vram_now is not None and (peak_vram is None or vram_now > peak_vram):
            peak_vram = vram_now
        per_clip.append(
            {
                "id": clip.id,
                "hypothesis": text,
                "p50_ms": round(float(statistics.median(lats)), 1),
                "latencies_ms": lats,
            }
        )
    return per_clip, peak_vram


def resolve_vllm_binary(ctx: AdapterContext) -> Path:
    """Locate the ``vllm`` CLI binary from ``asr_venv_bin``, ``ASR_VENV_BIN``, or ``PATH``."""
    venv_bin = resolve_asr_venv_bin(ctx.asr_venv_bin)
    if venv_bin is not None:
        candidate = venv_bin / "vllm"
        if candidate.is_file():
            return candidate
    found = shutil.which("vllm")
    if found:
        return Path(found)
    raise RuntimeError(
        "vllm binary not found; set ASR_VENV_BIN / --asr-venv or install vllm on PATH"
    )


def build_vllm_command(
    vllm_bin: Path,
    spec: ModelSpec,
    port: int,
    *,
    api_key: str | None = None,
) -> list[str]:
    """Build loopback-only ``vllm serve`` command from ``ModelSpec``."""
    cmd = [
        str(vllm_bin),
        "serve",
        spec.hf_repo,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]
    args = spec.engine_args or {}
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


class VllmAdapter(BaseAdapter):
    """Benchmark adapter spawning a temporary loopback ``vllm serve`` process."""

    engine = "vllm"

    def detect_version(self, ctx: AdapterContext) -> str | None:
        venv_bin = resolve_asr_venv_bin(ctx.asr_venv_bin)
        py_bin = (venv_bin / "python") if venv_bin and (venv_bin / "python").is_file() else None
        if py_bin is not None:
            try:
                out = subprocess.check_output(
                    [str(py_bin), "-c", "import vllm; print(vllm.__version__)"],
                    text=True,
                    timeout=15,
                    stderr=subprocess.DEVNULL,
                ).strip()
                if out:
                    return out.splitlines()[-1].strip()
            except Exception:
                pass
        try:
            vllm_bin = resolve_vllm_binary(ctx)
            out = subprocess.check_output(
                [str(vllm_bin), "--version"],
                text=True,
                timeout=15,
                stderr=subprocess.DEVNULL,
            ).strip()
            return out.splitlines()[-1].strip() if out else None
        except Exception:
            return None

    def run(
        self,
        spec: ModelSpec,
        clips: Sequence[PromptClip],
        ctx: AdapterContext,
    ) -> AdapterRunResult:
        vllm_bin = resolve_vllm_binary(ctx)
        ensure_loopback_port_available(ctx.port)
        api_key = secrets.token_hex(24)
        cmd = build_vllm_command(vllm_bin, spec, ctx.port, api_key=api_key)
        served_model = str((spec.engine_args or {}).get("served_model_name") or spec.hf_repo)
        language = (spec.engine_args or {}).get("language")
        engine_version = self.detect_version(ctx)

        tmp_log = tempfile.NamedTemporaryFile(prefix=f"asr-bench-{spec.model_id}-", suffix=".log", delete=False)
        log_path = Path(tmp_log.name)
        with sigterm_guard():
            t_boot = time.monotonic()
            preexec = child_process_preexec()
            popen_kwargs: dict[str, Any] = (
                {"preexec_fn": preexec} if preexec is not None else {"start_new_session": True}
            )
            proc = subprocess.Popen(
                cmd,
                env=gpu_env(ctx.gpu_id),
                stdout=tmp_log,
                stderr=subprocess.STDOUT,
                **popen_kwargs,
            )
            tmp_log.close()
            try:
                wait_for_vllm_ready(
                    ctx.port,
                    proc,
                    expected_model=served_model,
                    api_key=api_key,
                    timeout_s=ctx.timeout_s,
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
                    engine_version=engine_version,
                    cold_load_s=cold_load_s,
                    peak_vram_mib=peak_vram,
                    per_clip=per_clip,
                )
            finally:
                terminate_process_group(proc)
                try:
                    log_path.unlink(missing_ok=True)
                except OSError:
                    pass
                time.sleep(1.0)

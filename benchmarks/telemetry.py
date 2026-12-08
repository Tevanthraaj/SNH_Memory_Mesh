"""Telemetry, Groq token accounting, latency stats, and CPU/RAM/GPU resource sampling."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import ctypes
import ctypes.wintypes as wt
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import math
import os
import subprocess
from threading import Event, Lock, Thread
import time
from typing import Any, Iterator

_CURRENT_SCENARIO: ContextVar[str] = ContextVar("benchmark_scenario", default="unassigned")
_CURRENT_OPERATION: ContextVar[str] = ContextVar("benchmark_operation", default="unassigned")
_CURRENT_IS_WARMUP: ContextVar[bool] = ContextVar("benchmark_is_warmup", default=False)


class DailyQuotaExhaustedError(RuntimeError):
    """Raised when Groq reports daily token quota (TPD) exhaustion (HTTP 429)."""

    def __init__(self, message: str, status_code: int = 429) -> None:
        super().__init__(message)
        self.status_code = status_code


@contextmanager
def track_operation(scenario: str, operation_id: str, is_warmup: bool = False) -> Iterator[None]:
    """Bind scenario, operation_id, and warm-up flag to the current execution context."""
    tok_s = _CURRENT_SCENARIO.set(scenario)
    tok_o = _CURRENT_OPERATION.set(operation_id)
    tok_w = _CURRENT_IS_WARMUP.set(is_warmup)
    try:
        yield
    finally:
        _CURRENT_SCENARIO.reset(tok_s)
        _CURRENT_OPERATION.reset(tok_o)
        _CURRENT_IS_WARMUP.reset(tok_w)


@dataclass
class TokenUsageRecord:
    timestamp_utc: str
    scenario: str
    operation_id: str
    is_warmup: bool
    call_index: int
    method: str
    model: str
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None
    provider_usage_available: bool
    is_retry: bool
    latency_ms: float
    success: bool = True
    http_status_code: int | None = None
    error: str | None = None


class GroqUsageTracker:
    """Thread-safe wrapper around Groq client.chat.completions.create."""

    def __init__(self) -> None:
        self._lock = Lock()
        self.records: list[TokenUsageRecord] = []
        self._patched_clients: set[int] = set()

    def attach(self, extractor: Any) -> None:
        """Attach instrumentation to an existing GroqExtractor instance."""
        client = extractor._get_client()
        client_id = id(client)
        if client_id in self._patched_clients:
            return

        original_create = client.chat.completions.create
        tracker = self

        def instrumented_create(*args: Any, **kwargs: Any) -> Any:
            scenario = _CURRENT_SCENARIO.get()
            operation_id = _CURRENT_OPERATION.get()
            is_warmup = _CURRENT_IS_WARMUP.get()
            requested_model = str(kwargs.get("model") or getattr(extractor._settings, "groq_model", "unknown"))
            t0 = time.perf_counter()
            try:
                response = original_create(*args, **kwargs)
            except Exception as exc:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                status_code = getattr(exc, "status_code", None)
                if status_code is None:
                    resp_obj = getattr(exc, "response", None)
                    status_code = getattr(resp_obj, "status_code", None)
                error_msg = f"{type(exc).__name__}: {exc}"
                with tracker._lock:
                    idx = len(tracker.records) + 1
                    tracker.records.append(
                        TokenUsageRecord(
                            timestamp_utc=datetime.now(timezone.utc).isoformat(),
                            scenario=scenario,
                            operation_id=operation_id,
                            is_warmup=is_warmup,
                            call_index=idx,
                            method="chat.completions.create",
                            model=requested_model,
                            prompt_tokens=None,
                            completion_tokens=None,
                            total_tokens=None,
                            provider_usage_available=False,
                            is_retry=False,
                            latency_ms=round(elapsed_ms, 3),
                            success=False,
                            http_status_code=int(status_code) if status_code is not None else None,
                            error=error_msg,
                        )
                    )
                raise

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            usage = getattr(response, "usage", None)
            model_name = str(getattr(response, "model", None) or requested_model)
            if usage is not None:
                p_tok = getattr(usage, "prompt_tokens", None)
                c_tok = getattr(usage, "completion_tokens", None)
                t_tok = getattr(usage, "total_tokens", None)
                usage_ok = any(v is not None for v in (p_tok, c_tok, t_tok))
            else:
                p_tok = None
                c_tok = None
                t_tok = None
                usage_ok = False

            with tracker._lock:
                idx = len(tracker.records) + 1
                tracker.records.append(
                    TokenUsageRecord(
                        timestamp_utc=datetime.now(timezone.utc).isoformat(),
                        scenario=scenario,
                        operation_id=operation_id,
                        is_warmup=is_warmup,
                        call_index=idx,
                        method="chat.completions.create",
                        model=model_name,
                        prompt_tokens=int(p_tok) if p_tok is not None else None,
                        completion_tokens=int(c_tok) if c_tok is not None else None,
                        total_tokens=int(t_tok) if t_tok is not None else None,
                        provider_usage_available=usage_ok,
                        is_retry=False,
                        latency_ms=round(elapsed_ms, 3),
                        success=True,
                        http_status_code=200,
                        error=None,
                    )
                )
            return response

        client.chat.completions.create = instrumented_create
        self._patched_clients.add(client_id)

    @staticmethod
    def _aggregate_records(recs: list[TokenUsageRecord]) -> dict[str, Any]:
        calls = len(recs)
        successful = [r for r in recs if r.success]
        failed = [r for r in recs if not r.success]
        valid_usage = [r for r in successful if r.provider_usage_available]
        missing_usage = len(successful) - len(valid_usage)
        prompt_vals = [r.prompt_tokens for r in valid_usage if r.prompt_tokens is not None]
        comp_vals = [r.completion_tokens for r in valid_usage if r.completion_tokens is not None]
        total_vals = [r.total_tokens for r in valid_usage if r.total_tokens is not None]
        return {
            "llm_calls": calls,
            "successful_calls": len(successful),
            "failed_calls": len(failed),
            "calls_with_provider_usage": len(valid_usage),
            "calls_missing_provider_usage": missing_usage,
            "prompt_tokens": sum(prompt_vals) if valid_usage and len(prompt_vals) == len(valid_usage) else (0 if not recs else None),
            "completion_tokens": sum(comp_vals) if valid_usage and len(comp_vals) == len(valid_usage) else (0 if not recs else None),
            "total_tokens": sum(total_vals) if valid_usage and len(total_vals) == len(valid_usage) else (0 if not recs else None),
            "models": sorted({r.model for r in recs}),
            "failed_details": [
                {
                    "operation_id": r.operation_id,
                    "http_status_code": r.http_status_code,
                    "error": r.error,
                }
                for r in failed
            ],
        }

    def summarize_by_scenario(self, include_warmup: bool = True) -> dict[str, dict[str, Any]]:
        """Aggregate token usage per scenario from successful calls with valid usage metadata."""
        grouped: dict[str, list[TokenUsageRecord]] = {}
        with self._lock:
            for rec in self.records:
                if not include_warmup and rec.is_warmup:
                    continue
                grouped.setdefault(rec.scenario, []).append(rec)

        return {scenario: self._aggregate_records(recs) for scenario, recs in grouped.items()}

    def summarize_warmup_vs_measured(self) -> dict[str, dict[str, Any]]:
        """Return separate token aggregates for warm-up and measured calls."""
        with self._lock:
            warmup_recs = [r for r in self.records if r.is_warmup]
            measured_recs = [r for r in self.records if not r.is_warmup]
        return {
            "warmup": self._aggregate_records(warmup_recs),
            "measured": self._aggregate_records(measured_recs),
        }


def compute_latency_stats(samples_ms: list[float]) -> dict[str, Any]:
    """Compute count, mean, P50, P95, min, and max for a list of millisecond latencies."""
    if not samples_ms:
        return {
            "count": 0,
            "mean_ms": None,
            "p50_ms": None,
            "p95_ms": None,
            "min_ms": None,
            "max_ms": None,
        }
    ordered = sorted(samples_ms)
    n = len(ordered)
    mean_val = sum(ordered) / n
    mid = n // 2
    p50 = ordered[mid] if n % 2 == 1 else (ordered[mid - 1] + ordered[mid]) / 2.0
    p95_idx = min(n - 1, max(0, math.ceil(0.95 * n) - 1))
    p95 = ordered[p95_idx]
    return {
        "count": n,
        "mean_ms": round(mean_val, 3),
        "p50_ms": round(p50, 3),
        "p95_ms": round(p95, 3),
        "min_ms": round(ordered[0], 3),
        "max_ms": round(ordered[-1], 3),
    }


class _FILETIME(ctypes.Structure):
    _fields_ = [("dwLowDateTime", wt.DWORD), ("dwHighDateTime", wt.DWORD)]


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", wt.DWORD),
        ("dwMemoryLoad", wt.DWORD),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("ullAvailExtendedVirtual", ctypes.c_uint64),
    ]


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", wt.DWORD),
        ("PageFaultCount", wt.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def _ft_to_int(ft: _FILETIME) -> int:
    return (ft.dwHighDateTime << 32) | ft.dwLowDateTime


def query_nvidia_gpu() -> dict[str, Any]:
    """Query local NVIDIA GPU metrics via nvidia-smi without failing on absence."""
    cmd = [
        "nvidia-smi",
        "--query-gpu=name,utilization.gpu,memory.used,memory.total",
        "--format=csv,noheader,nounits",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=3, check=True)
        line = proc.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in line.split(",")]
        return {
            "available": True,
            "gpu_name": parts[0],
            "gpu_util_pct": float(parts[1]),
            "gpu_mem_used_mib": float(parts[2]),
            "gpu_mem_total_mib": float(parts[3]),
            "error": None,
        }
    except Exception as exc:
        return {
            "available": False,
            "gpu_name": None,
            "gpu_util_pct": None,
            "gpu_mem_used_mib": None,
            "gpu_mem_total_mib": None,
            "error": f"{type(exc).__name__}: {exc}",
        }


class ResourceSampler:
    """Periodic CPU, RAM, process RSS, and GPU sampler running in a background thread."""

    def __init__(self, interval_s: float = 0.25) -> None:
        self.interval_s = interval_s
        self._stop_event = Event()
        self._thread: Thread | None = None
        self._lock = Lock()
        self._phase = "idle"
        self._start_perf = 0.0
        self.samples: list[dict[str, Any]] = []
        self.gpu_error: str | None = None
        self._cpu_count = os.cpu_count() or 1
        self._prev_sys: tuple[int, int, int] | None = None
        self._prev_proc: tuple[int, int, float] | None = None

    def set_phase(self, phase: str) -> None:
        with self._lock:
            self._phase = phase

    def _read_sys_times(self) -> tuple[int, int, int]:
        idle, kernel, user = _FILETIME(), _FILETIME(), _FILETIME()
        ctypes.windll.kernel32.GetSystemTimes(
            ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)
        )
        return _ft_to_int(idle), _ft_to_int(kernel), _ft_to_int(user)

    def _read_proc_times(self) -> tuple[int, int]:
        c_ft, e_ft, k_ft, u_ft = _FILETIME(), _FILETIME(), _FILETIME(), _FILETIME()
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = wt.HANDLE
        k32.GetProcessTimes.argtypes = [
            wt.HANDLE,
            ctypes.POINTER(_FILETIME),
            ctypes.POINTER(_FILETIME),
            ctypes.POINTER(_FILETIME),
            ctypes.POINTER(_FILETIME),
        ]
        handle = k32.GetCurrentProcess()
        k32.GetProcessTimes(
            handle, ctypes.byref(c_ft), ctypes.byref(e_ft), ctypes.byref(k_ft), ctypes.byref(u_ft)
        )
        return _ft_to_int(k_ft), _ft_to_int(u_ft)

    def _read_memory(self) -> tuple[int, int, int, int, int]:
        ms = _MEMORYSTATUSEX(dwLength=ctypes.sizeof(_MEMORYSTATUSEX))
        k32 = ctypes.windll.kernel32
        psapi = ctypes.windll.psapi
        k32.GlobalMemoryStatusEx(ctypes.byref(ms))
        pmc = _PROCESS_MEMORY_COUNTERS(cb=ctypes.sizeof(_PROCESS_MEMORY_COUNTERS))
        k32.GetCurrentProcess.restype = wt.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [
            wt.HANDLE,
            ctypes.POINTER(_PROCESS_MEMORY_COUNTERS),
            wt.DWORD,
        ]
        handle = k32.GetCurrentProcess()
        psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb)
        ram_total = int(ms.ullTotalPhys)
        ram_avail = int(ms.ullAvailPhys)
        ram_used = ram_total - ram_avail
        return ram_used, ram_avail, ram_total, int(pmc.WorkingSetSize), int(pmc.PeakWorkingSetSize)

    def _collect_once(self) -> None:
        now_perf = time.perf_counter()
        sys_now = self._read_sys_times()
        proc_k, proc_u = self._read_proc_times()

        sys_cpu_pct: float | None = None
        if self._prev_sys is not None:
            d_idle = sys_now[0] - self._prev_sys[0]
            d_kernel = sys_now[1] - self._prev_sys[1]
            d_user = sys_now[2] - self._prev_sys[2]
            total = d_kernel + d_user
            if total > 0:
                sys_cpu_pct = round(max(0.0, min(100.0, ((total - d_idle) / total) * 100.0)), 2)
        self._prev_sys = sys_now

        proc_cpu_pct: float | None = None
        if self._prev_proc is not None:
            d_proc = (proc_k - self._prev_proc[0]) + (proc_u - self._prev_proc[1])
            d_wall_100ns = (now_perf - self._prev_proc[2]) * 1e7
            if d_wall_100ns > 0:
                proc_cpu_pct = round(max(0.0, (d_proc / (d_wall_100ns * self._cpu_count)) * 100.0), 2)
        self._prev_proc = (proc_k, proc_u, now_perf)

        ram_used, ram_avail, ram_total, rss, peak_rss = self._read_memory()
        gpu = query_nvidia_gpu()
        if not gpu["available"] and self.gpu_error is None:
            self.gpu_error = gpu["error"]

        with self._lock:
            phase = self._phase
            self.samples.append(
                {
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "elapsed_s": round(now_perf - self._start_perf, 3),
                    "phase": phase,
                    "system_cpu_pct": sys_cpu_pct,
                    "process_cpu_pct": proc_cpu_pct,
                    "ram_used_bytes": ram_used,
                    "ram_available_bytes": ram_avail,
                    "ram_total_bytes": ram_total,
                    "process_rss_bytes": rss,
                    "process_peak_rss_bytes": peak_rss,
                    "gpu_name": gpu["gpu_name"],
                    "gpu_util_pct": gpu["gpu_util_pct"],
                    "gpu_mem_used_mib": gpu["gpu_mem_used_mib"],
                    "gpu_mem_total_mib": gpu["gpu_mem_total_mib"],
                }
            )

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            self._collect_once()
            self._stop_event.wait(self.interval_s)

    def start(self) -> None:
        self._start_perf = time.perf_counter()
        self._prev_sys = self._read_sys_times()
        pk, pu = self._read_proc_times()
        self._prev_proc = (pk, pu, self._start_perf)
        self._stop_event.clear()
        self._thread = Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        self._collect_once()


def records_to_dicts(records: list[TokenUsageRecord]) -> list[dict[str, Any]]:
    return [asdict(r) for r in records]

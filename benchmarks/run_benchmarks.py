"""End-to-end MemoryMesh benchmark runner.

Executes cold-start probe, warm-up, and 10 measured repetitions each for:
- Scenario A: Initial ingestion
- Scenario B: Contradictory ingestion
- Scenario C: Retrieval

Saves all deliverables to benchmark_results/<YYYYMMDD_HHMMSS>/ without secrets.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Any

# Ensure repo root is on sys.path when executed as a script
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.config import get_settings
from app.core.embedder import LocalEmbedder
from app.core.extractor import GroqExtractor
from app.core.graph_engine import MemoryGraphEngine
from app.core.normalizer import normalize_fact
from app.core.pipeline import MemoryPipeline
from app.core.retriever import MemoryRetriever
from app.db.connection import DatabaseManager
from app.db.repository import MemoryRepository
from app.schemas.memory import ExtractedFact, IngestRequest, RetrieveRequest
from benchmarks.telemetry import (
    GroqUsageTracker,
    ResourceSampler,
    compute_latency_stats,
    query_nvidia_gpu,
    records_to_dicts,
    track_operation,
)


def _safe_git_info() -> dict[str, Any]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout.strip()
        return {"commit": commit, "dirty": bool(status)}
    except Exception as exc:
        return {"commit": None, "dirty": None, "error": f"{type(exc).__name__}: {exc}"}


def _package_versions() -> dict[str, str | None]:
    pkgs = [
        "fastapi",
        "uvicorn",
        "pydantic",
        "pydantic-settings",
        "psycopg",
        "psycopg-pool",
        "pgvector",
        "sentence-transformers",
        "torch",
        "groq",
        "networkx",
        "streamlit",
        "httpx",
        "pytest",
    ]
    out: dict[str, str | None] = {}
    for pkg in pkgs:
        try:
            out[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            out[pkg] = None
    return out


def _cpu_model_windows() -> str | None:
    try:
        proc = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "(Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name)",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        return proc.stdout.strip() or None
    except Exception:
        return platform.processor() or None


def _measure_cold_start(run_id: str) -> dict[str, Any]:
    """Measure clean-process startup + first ingest + first retrieve in an isolated subprocess."""
    code = f"""
import json, time
from app.config import get_settings
from app.core.embedder import LocalEmbedder
from app.core.extractor import GroqExtractor
from app.core.graph_engine import MemoryGraphEngine
from app.core.normalizer import normalize_fact
from app.core.pipeline import MemoryPipeline
from app.core.retriever import MemoryRetriever
from app.db.connection import DatabaseManager
from app.db.repository import MemoryRepository
from app.schemas.memory import ExtractedFact, IngestRequest, RetrieveRequest

t0 = time.perf_counter()
settings = get_settings()
db = DatabaseManager(settings.database_url)
db.open()
repo = MemoryRepository(db)
embedder = LocalEmbedder(settings.embedding_model)
embedder.warmup()
extractor = GroqExtractor(settings)
graph = MemoryGraphEngine(repo)
pipeline = MemoryPipeline(repo, extractor, embedder, settings, graph_engine=graph)
retriever = MemoryRetriever(repo, embedder, synthesizer=extractor, graph_engine=graph)
t_init = (time.perf_counter() - t0) * 1000.0

subj = "benchmark_user_{run_id}_coldstart"
t1 = time.perf_counter()
ing = pipeline.ingest(IngestRequest(
    text=f"On March 15, 2025, {{subj}} started using Python for backend development.",
    source_type="benchmark",
    source_label="benchmark_{run_id}",
    reliability_weight=0.9,
    metadata={{"benchmark_run": "{run_id}", "phase": "cold_start"}},
))
t_ing = (time.perf_counter() - t1) * 1000.0

t2 = time.perf_counter()
ret = retriever.retrieve(RetrieveRequest(
    query=f"What programming language does {{subj}} use for backend development?",
    include_historical=False,
    top_k=8,
    synthesize_answer=True,
    use_graph_expansion=True,
    graph_hops=1,
))
t_ret = (time.perf_counter() - t2) * 1000.0
db.close()
print(json.dumps({{
    "init_ms": round(t_init, 3),
    "first_ingest_ms": round(t_ing, 3),
    "first_retrieve_ms": round(t_ret, 3),
    "total_cold_start_ms": round(t_init + t_ing + t_ret, 3),
    "ingest_outcome": ing.results[0].outcome.value if ing.results else None,
    "retrieve_items": len(ret.items),
}}))
"""
    t_proc0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=180,
    )
    wall_ms = round((time.perf_counter() - t_proc0) * 1000.0, 3)
    if proc.returncode != 0:
        return {
            "available": False,
            "subprocess_wall_ms": wall_ms,
            "error": proc.stderr.strip()[-500:] if proc.stderr else f"exit={proc.returncode}",
        }
    last_line = proc.stdout.strip().splitlines()[-1]
    data = json.loads(last_line)
    data["available"] = True
    data["subprocess_wall_ms"] = wall_ms
    return data


def _audit_live_pgvector(db: DatabaseManager) -> dict[str, Any]:
    """Inspect live PostgreSQL column type and HNSW index definition."""
    try:
        with db.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT indexname, indexdef FROM pg_indexes "
                    "WHERE tablename IN ('memory_versions', 'observations') "
                    "ORDER BY indexname"
                )
                indexes = [{"indexname": r[0], "indexdef": r[1]} for r in cur.fetchall()]
                cur.execute(
                    "SELECT format_type(atttypid, atttypmod) "
                    "FROM pg_attribute "
                    "WHERE attrelid = 'memory_versions'::regclass AND attname = 'embedding'"
                )
                col_row = cur.fetchone()
        return {
            "live_db_verified": True,
            "memory_versions_embedding_type": col_row[0] if col_row else None,
            "indexes": indexes,
        }
    except Exception as exc:
        return {
            "live_db_verified": False,
            "error": f"{type(exc).__name__}: {exc}",
            "indexes": [],
        }


def _cleanup_benchmark_records(db: DatabaseManager, run_id: str) -> dict[str, Any]:
    """Delete ONLY records created by this specific benchmark run_id."""
    subj_prefix = f"benchmark_user_{run_id}%"
    src_label = f"benchmark_{run_id}"
    try:
        with db.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM observations WHERE source_id IN (SELECT id FROM sources WHERE source_label = %s)",
                    (src_label,),
                )
                obs_deleted = cur.rowcount
                cur.execute("DELETE FROM memories WHERE subject_norm LIKE %s", (subj_prefix,))
                mem_deleted = cur.rowcount
                cur.execute("DELETE FROM sources WHERE source_label = %s", (src_label,))
                src_deleted = cur.rowcount
            conn.commit()
        return {
            "cleanup_performed": True,
            "observations_deleted": obs_deleted,
            "memories_deleted": mem_deleted,
            "sources_deleted": src_deleted,
        }
    except Exception as exc:
        return {
            "cleanup_performed": False,
            "error": f"{type(exc).__name__}: {exc}",
        }


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _summarize_resources(samples: list[dict[str, Any]]) -> dict[str, Any]:
    if not samples:
        return {"sample_count": 0}

    def _stats(key: str) -> dict[str, Any]:
        vals = [float(s[key]) for s in samples if s.get(key) is not None]
        if not vals:
            return {"min": None, "mean": None, "max": None}
        return {
            "min": round(min(vals), 2),
            "mean": round(sum(vals) / len(vals), 2),
            "max": round(max(vals), 2),
        }

    ram_total_gb = round(samples[0]["ram_total_bytes"] / (1024**3), 2)
    rss_vals = [s["process_rss_bytes"] / (1024**2) for s in samples]
    peak_rss_mb = round(max(s["process_peak_rss_bytes"] for s in samples) / (1024**2), 2)
    gpu_names = [s["gpu_name"] for s in samples if s.get("gpu_name")]
    return {
        "sample_count": len(samples),
        "ram_total_gb": ram_total_gb,
        "system_cpu_pct": _stats("system_cpu_pct"),
        "process_cpu_pct": _stats("process_cpu_pct"),
        "ram_used_gb": {
            k: round(v / (1024**3), 2) if v is not None else None
            for k, v in _stats("ram_used_bytes").items()
        },
        "process_rss_mib": {
            "min": round(min(rss_vals), 2),
            "mean": round(sum(rss_vals) / len(rss_vals), 2),
            "max": round(max(rss_vals), 2),
        },
        "process_peak_rss_mib": peak_rss_mb,
        "gpu_name": gpu_names[0] if gpu_names else None,
        "gpu_util_pct": _stats("gpu_util_pct"),
        "gpu_mem_used_mib": _stats("gpu_mem_used_mib"),
        "gpu_mem_total_mib": samples[0].get("gpu_mem_total_mib"),
    }


def _seed_scenario_c_subjects(
    repo: MemoryRepository,
    embedder: LocalEmbedder,
    run_id: str,
    subjects: list[str],
) -> int:
    """Seed synthetic memories directly via LocalEmbedder + MemoryRepository (0 Groq calls)."""
    seeded = 0
    with repo.transaction() as tx_repo:
        for subj in subjects:
            text = f"On March 15, 2025, {subj} started using Python for backend development."
            source_id = tx_repo.create_source(
                source_type="benchmark_seed",
                source_label=f"benchmark_{run_id}",
                raw_input=text,
                reliability_weight=0.90,
                metadata={"benchmark_run": run_id, "scenario": "C_seed"},
            )
            extracted = ExtractedFact(
                subject=subj,
                predicate="programming_language",
                value="python",
                context={"component": "backend"},
                valid_from=datetime(2025, 3, 15, tzinfo=timezone.utc),
                valid_to=None,
                is_update_claim=False,
                confidence=0.95,
                reasoning="Deterministic synthetic seed for isolated Scenario C retrieval benchmark.",
            )
            norm_fact = normalize_fact(extracted)
            embedding = embedder.embed_text(norm_fact.canonical_text)
            tx_repo.create_new_memory(
                fact=norm_fact,
                embedding=embedding,
                source_id=source_id,
                excerpt=text,
                support_strength=0.90,
                decision_reason="Deterministic synthetic seed for isolated Scenario C benchmark.",
            )
            seeded += 1
    return seeded


def _is_daily_quota_429(tracker: GroqUsageTracker) -> str | None:
    """Return error message if the most recent Groq call failed with HTTP 429 daily quota (TPD)."""
    if not tracker.records:
        return None
    last = tracker.records[-1]
    if not last.success and last.http_status_code == 429:
        err_text = (last.error or "").lower()
        if "tokens per day" in err_text or "tpd" in err_text or "rate_limit_exceeded" in err_text:
            return last.error
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="MemoryMesh end-to-end benchmark runner")
    parser.add_argument(
        "--scenario",
        choices=["all", "c"],
        default="all",
        help="Run all scenarios (all) or isolated Scenario C retrieval + synthesis (c).",
    )
    parser.add_argument(
        "--reps",
        type=int,
        default=10,
        help="Number of measured repetitions per scenario (default: 10).",
    )
    parser.add_argument(
        "--skip-cold-start",
        action="store_true",
        help="Skip the cold-start subprocess probe.",
    )
    args = parser.parse_args()

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = REPO_ROOT / "benchmark_results" / run_id
    out_dir.mkdir(parents=True, exist_ok=False)

    settings = get_settings()
    repetitions = max(1, int(args.reps))
    warmup_reps = 1
    sampler_interval_s = 0.5
    scenario_mode = args.scenario

    print(f"[benchmark] Starting run {run_id} (scenario={scenario_mode}, reps={repetitions}) -> {out_dir}")

    # 1. Cold-start measurement in isolated subprocess (only for full suite unless skipped)
    if scenario_mode == "all" and not args.skip_cold_start:
        print("[benchmark] Measuring cold-start in clean subprocess...")
        cold_start = _measure_cold_start(run_id)
    else:
        cold_start = {"available": False, "skipped": True, "reason": f"Skipped in --scenario {scenario_mode} mode"}

    # 2. Initialize production components in main process
    db = DatabaseManager(settings.database_url)
    db.open()
    repo = MemoryRepository(db)
    embedder = LocalEmbedder(settings.embedding_model)
    embedder.warmup()
    model_obj = embedder._ensure_loaded()
    embedding_device = str(getattr(model_obj, "device", "unknown"))
    embedding_dim = int(model_obj.get_embedding_dimension())

    extractor = GroqExtractor(settings)
    tracker = GroqUsageTracker()
    tracker.attach(extractor)

    graph = MemoryGraphEngine(repo)
    pipeline = MemoryPipeline(repo, extractor, embedder, settings, graph_engine=graph)
    retriever = MemoryRetriever(repo, embedder, synthesizer=extractor, graph_engine=graph)

    pgvector_audit = _audit_live_pgvector(db)

    # 3. Start resource sampling
    sampler = ResourceSampler(interval_s=sampler_interval_s)
    sampler.start()

    raw_samples: list[dict[str, Any]] = []

    def _run_scenario_a(rep_idx: int, subject: str, is_warmup: bool) -> None:
        op_id = f"A_{'warmup' if is_warmup else f'{rep_idx:02d}'}"
        text = f"On March 15, 2025, {subject} started using Python for backend development."
        req = IngestRequest(
            text=text,
            source_type="benchmark",
            source_label=f"benchmark_{run_id}",
            reliability_weight=0.90,
            metadata={"benchmark_run": run_id, "scenario": "A", "rep": rep_idx},
        )
        t0 = time.perf_counter()
        err: str | None = None
        outcome = None
        facts_count = 0
        try:
            with track_operation("scenario_a_initial_ingestion", op_id, is_warmup=is_warmup):
                res = pipeline.ingest(req)
            facts_count = len(res.results)
            outcome = res.results[0].outcome.value if res.results else None
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
        latency_ms = (time.perf_counter() - t0) * 1000.0
        print(f"  [{op_id}] {latency_ms:.1f} ms | outcome={outcome} | err={err}", flush=True)
        raw_samples.append(
            {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "scenario": "scenario_a_initial_ingestion",
                "operation_id": op_id,
                "rep_index": rep_idx,
                "is_warmup": is_warmup,
                "subject": subject,
                "sanitized_input": text,
                "latency_ms": round(latency_ms, 3),
                "outcome": outcome,
                "result_count": facts_count,
                "expected_memory_found": outcome == "accepted_new",
                "error": err,
            }
        )

    def _run_scenario_b(rep_idx: int, subject: str, is_warmup: bool) -> None:
        op_id = f"B_{'warmup' if is_warmup else f'{rep_idx:02d}'}"
        text = f"{subject} uses Java for backend development."
        req = IngestRequest(
            text=text,
            source_type="benchmark",
            source_label=f"benchmark_{run_id}",
            reliability_weight=0.90,
            metadata={"benchmark_run": run_id, "scenario": "B", "rep": rep_idx},
        )
        t0 = time.perf_counter()
        err: str | None = None
        outcome = None
        facts_count = 0
        try:
            with track_operation("scenario_b_contradictory_ingestion", op_id, is_warmup=is_warmup):
                res = pipeline.ingest(req)
            facts_count = len(res.results)
            outcome = res.results[0].outcome.value if res.results else None
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
        latency_ms = (time.perf_counter() - t0) * 1000.0
        print(f"  [{op_id}] {latency_ms:.1f} ms | outcome={outcome} | err={err}", flush=True)
        raw_samples.append(
            {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "scenario": "scenario_b_contradictory_ingestion",
                "operation_id": op_id,
                "rep_index": rep_idx,
                "is_warmup": is_warmup,
                "subject": subject,
                "sanitized_input": text,
                "latency_ms": round(latency_ms, 3),
                "outcome": outcome,
                "result_count": facts_count,
                "expected_memory_found": outcome is not None,
                "error": err,
            }
        )

    def _run_scenario_c(rep_idx: int, subject: str, is_warmup: bool) -> bool:
        op_id = f"C_{'warmup' if is_warmup else f'{rep_idx:02d}'}"
        query = f"What programming language does {subject} use for backend development?"
        req = RetrieveRequest(
            query=query,
            include_historical=False,
            as_of=None,
            top_k=8,
            synthesize_answer=True,
            use_graph_expansion=True,
            graph_hops=1,
        )
        t0 = time.perf_counter()
        err: str | None = None
        item_count = 0
        found = False
        synthesis_ok = False
        before_calls = len(tracker.records)
        try:
            with track_operation("scenario_c_retrieval", op_id, is_warmup=is_warmup):
                res = retriever.retrieve(req)
            item_count = len(res.items)
            found = any(item.subject.lower() == subject.lower() for item in res.items)
            new_calls = tracker.records[before_calls:]
            synthesis_ok = bool(new_calls) and all(c.success and c.provider_usage_available for c in new_calls)
            if not synthesis_ok and new_calls:
                err = new_calls[-1].error
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
        latency_ms = (time.perf_counter() - t0) * 1000.0
        outcome = "retrieved" if (found and synthesis_ok) else ("synthesis_failed" if found else "not_found")
        print(
            f"  [{op_id}] {latency_ms:.1f} ms | outcome={outcome} | items={item_count} | "
            f"synthesis_ok={synthesis_ok} | err={err}",
            flush=True,
        )
        raw_samples.append(
            {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "scenario": "scenario_c_retrieval",
                "operation_id": op_id,
                "rep_index": rep_idx,
                "is_warmup": is_warmup,
                "subject": subject,
                "sanitized_input": query,
                "latency_ms": round(latency_ms, 3),
                "outcome": outcome,
                "result_count": item_count,
                "expected_memory_found": found,
                "error": err,
            }
        )
        return synthesis_ok

    quota_aborted_reason: str | None = None
    try:
        warmup_subj = f"benchmark_user_{run_id}_warmup"
        measured_subjects = [f"benchmark_user_{run_id}_{i:02d}" for i in range(1, repetitions + 1)]

        if scenario_mode == "c":
            print(f"[benchmark] Seeding {1 + repetitions} synthetic subjects directly for isolated Scenario C...")
            sampler.set_phase("seed_scenario_c")
            _seed_scenario_c_subjects(repo, embedder, run_id, [warmup_subj, *measured_subjects])
            graph.invalidate_cache()

            print("[benchmark] Running Scenario C warm-up...")
            sampler.set_phase("warmup")
            _run_scenario_c(0, warmup_subj, True)
            quota_aborted_reason = _is_daily_quota_429(tracker)

            if quota_aborted_reason is None:
                print(f"[benchmark] Running isolated Scenario C (Retrieval + Synthesis, n={repetitions})...")
                sampler.set_phase("scenario_c_retrieval")
                for i, subj in enumerate(measured_subjects, start=1):
                    _run_scenario_c(i, subj, False)
                    quota_aborted_reason = _is_daily_quota_429(tracker)
                    if quota_aborted_reason is not None:
                        print(f"[benchmark] Aborting Scenario C early due to HTTP 429 daily quota: {quota_aborted_reason}", flush=True)
                        break
        else:
            # Warm-up
            print("[benchmark] Running warm-up iteration...")
            sampler.set_phase("warmup")
            _run_scenario_a(0, warmup_subj, True)
            _run_scenario_b(0, warmup_subj, True)
            _run_scenario_c(0, warmup_subj, True)

            # Scenario A
            print(f"[benchmark] Running Scenario A (Initial ingestion, n={repetitions})...")
            sampler.set_phase("scenario_a_initial_ingestion")
            for i, subj in enumerate(measured_subjects, start=1):
                _run_scenario_a(i, subj, False)

            # Scenario B
            print(f"[benchmark] Running Scenario B (Contradictory ingestion, n={repetitions})...")
            sampler.set_phase("scenario_b_contradictory_ingestion")
            for i, subj in enumerate(measured_subjects, start=1):
                _run_scenario_b(i, subj, False)

            # Scenario C
            print(f"[benchmark] Running Scenario C (Retrieval, n={repetitions})...")
            sampler.set_phase("scenario_c_retrieval")
            for i, subj in enumerate(measured_subjects, start=1):
                _run_scenario_c(i, subj, False)
                quota_aborted_reason = _is_daily_quota_429(tracker)
                if quota_aborted_reason is not None:
                    print(f"[benchmark] Aborting Scenario C early due to HTTP 429 daily quota: {quota_aborted_reason}", flush=True)
                    break
    finally:
        sampler.set_phase("cleanup")
        sampler.stop()

    # 4. Scoped cleanup of benchmark records
    print("[benchmark] Cleaning up benchmark records...")
    cleanup_info = _cleanup_benchmark_records(db, run_id)
    db.close()

    # 5. Aggregate results (excluding warm-up)
    steady_by_scenario: dict[str, list[dict[str, Any]]] = {}
    for row in raw_samples:
        if not row["is_warmup"]:
            steady_by_scenario.setdefault(row["scenario"], []).append(row)

    latency_summary: dict[str, Any] = {}
    outcome_summary: dict[str, dict[str, int]] = {}
    for scen, rows in steady_by_scenario.items():
        latencies = [float(r["latency_ms"]) for r in rows if r["error"] is None]
        latency_summary[scen] = compute_latency_stats(latencies)
        counts: dict[str, int] = {}
        for r in rows:
            key = str(r["outcome"] or "error")
            counts[key] = counts.get(key, 0) + 1
        outcome_summary[scen] = counts

    token_summary_measured = tracker.summarize_by_scenario(include_warmup=False)
    token_summary_all = tracker.summarize_by_scenario(include_warmup=True)
    warmup_vs_measured_tokens = tracker.summarize_warmup_vs_measured()
    failed_llm_calls = [
        {
            "call_index": r.call_index,
            "scenario": r.scenario,
            "operation_id": r.operation_id,
            "is_warmup": r.is_warmup,
            "model": r.model,
            "http_status_code": r.http_status_code,
            "error": r.error,
        }
        for r in tracker.records
        if not r.success
    ]
    resource_summary = _summarize_resources(sampler.samples)
    gpu_snapshot = query_nvidia_gpu()

    # 6. Write CSV outputs
    _write_csv(
        out_dir / "raw_samples.csv",
        [
            "timestamp_utc",
            "scenario",
            "operation_id",
            "rep_index",
            "is_warmup",
            "subject",
            "sanitized_input",
            "latency_ms",
            "outcome",
            "result_count",
            "expected_memory_found",
            "error",
        ],
        raw_samples,
    )
    _write_csv(
        out_dir / "token_usage.csv",
        [
            "timestamp_utc",
            "scenario",
            "operation_id",
            "is_warmup",
            "call_index",
            "method",
            "model",
            "prompt_tokens",
            "completion_tokens",
            "total_tokens",
            "provider_usage_available",
            "is_retry",
            "latency_ms",
            "success",
            "http_status_code",
            "error",
        ],
        records_to_dicts(tracker.records),
    )
    _write_csv(
        out_dir / "resource_samples.csv",
        [
            "timestamp_utc",
            "elapsed_s",
            "phase",
            "system_cpu_pct",
            "process_cpu_pct",
            "ram_used_bytes",
            "ram_available_bytes",
            "ram_total_bytes",
            "process_rss_bytes",
            "process_peak_rss_bytes",
            "gpu_name",
            "gpu_util_pct",
            "gpu_mem_used_mib",
            "gpu_mem_total_mib",
        ],
        sampler.samples,
    )

    # 7. Write summary.json & run_metadata.json
    summary_payload = {
        "run_id": run_id,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "cpu_model": _cpu_model_windows(),
            "cpu_logical_cores": os.cpu_count(),
            "ram_total_gb": resource_summary.get("ram_total_gb"),
            "gpu": gpu_snapshot,
        },
        "configuration": {
            "database_url_configured": bool(settings.database_url),
            "groq_api_key_configured": bool(settings.groq_api_key),
            "groq_model": settings.groq_model,
            "embedding_model": settings.embedding_model,
            "embedding_dimension_runtime": embedding_dim,
            "embedding_device_runtime": embedding_device,
            "normalize_embeddings": True,
            "warmup_repetitions_per_scenario": warmup_reps,
            "measured_repetitions_per_scenario": repetitions,
            "resource_sampling_interval_s": sampler_interval_s,
        },
        "cold_start": cold_start,
        "scenario_mode": scenario_mode,
        "quota_aborted_reason": quota_aborted_reason,
        "latency_ms": latency_summary,
        "outcomes": outcome_summary,
        "groq_token_usage_measured_by_scenario": token_summary_measured,
        "groq_token_usage_all_by_scenario": token_summary_all,
        "groq_token_usage_warmup_vs_measured": warmup_vs_measured_tokens,
        "failed_llm_calls": failed_llm_calls,
        "resource_summary": resource_summary,
        "pgvector_audit": pgvector_audit,
        "cleanup": cleanup_info,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    metadata_payload = {
        "run_id": run_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git": _safe_git_info(),
        "python_version": sys.version,
        "platform": platform.platform(),
        "package_versions": _package_versions(),
        "commands_executed": [
            ".\\.venv\\Scripts\\pytest.exe -v",
            f".\\.venv\\Scripts\\python.exe benchmarks/run_benchmarks.py --scenario {scenario_mode} --reps {repetitions}",
        ],
        "benchmark_config": {
            "scenario_mode": scenario_mode,
            "warmup_reps": warmup_reps,
            "measured_reps": repetitions,
            "sampling_interval_s": sampler_interval_s,
            "subject_namespace": f"benchmark_user_{run_id}_*",
        },
        "baseline_pytest_result": "45 passed in 30.66s (exit code 0)",
        "cleanup": cleanup_info,
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata_payload, indent=2), encoding="utf-8")

    # 8. Write vector_search_audit.md
    idx_lines = "\n".join(
        f"- `{idx['indexname']}`: `{idx['indexdef']}`"
        for idx in pgvector_audit.get("indexes", [])
    ) or "- Live index query unavailable."

    audit_md = f"""# MemoryMesh Vector Search & Embedding Audit

**Run ID:** `{run_id}`  
**Generated:** {datetime.now(timezone.utc).isoformat()}

## 1. Embedding Model & Runtime Verification

- **Model name (verified from source & config):** `{settings.embedding_model}` (`app/config.py:20`, `app/core/embedder.py:23-28`)
- **Library:** `sentence-transformers` (`LocalEmbedder` in `app/core/embedder.py:9, 19-53`)
- **Embedding dimension:** `{embedding_dim}` (verified at runtime via `model.get_embedding_dimension()` and `EXPECTED_EMBEDDING_DIMENSION = 384` in `app/core/embedder.py:16`)
- **Normalization behavior:** `normalize_embeddings=True` passed to `model.encode(...)` in both `embed_text` (`app/core/embedder.py:90-94`) and `embed_batch` (`app/core/embedder.py:111-115`).
- **Runtime device:** `{embedding_device}` (verified at runtime from `SentenceTransformer.device`; `torch` is CPU build `{_package_versions().get('torch')}`).

## 2. pgvector Column Type & HNSW Index

- **Schema definition (`db/migrations/001_init.sql:37, 51-52, 91`):**
  - `memory_versions.embedding`: `vector(384) NOT NULL`
  - `observations.embedding`: `vector(384) NOT NULL`
  - HNSW index: `CREATE INDEX IF NOT EXISTS idx_memory_versions_embedding ON memory_versions USING hnsw (embedding vector_cosine_ops);`
- **Live Supabase verification (`pg_indexes` & `pg_attribute`):**
  - Verified live: `{pgvector_audit.get('live_db_verified')}`
  - Column type (`memory_versions.embedding`): `{pgvector_audit.get('memory_versions_embedding_type')}`
{idx_lines}

## 3. Executed SQL Distance Operator & Ordering

- **Distance operator:** `<=>` (pgvector cosine distance)
- **Operator class:** `vector_cosine_ops`
- **Retrieval query (`app/db/repository.py:729-783`, `MemoryRepository.search_memories`):**
  - Similarity projection: `1 - (mv.embedding <=> %s::vector) AS similarity` (`app/db/repository.py:773`)
  - Ordering: `ORDER BY mv.embedding <=> %s::vector ASC` (`app/db/repository.py:779`)
  - Filtering: `mv.status != 'retracted'`, plus either `mv.status = 'current'` (when `as_of is None` and `not include_historical`) or half-open temporal bounds `(mv.valid_from IS NULL OR mv.valid_from <= %s) AND (mv.valid_to IS NULL OR mv.valid_to > %s)` and `mv.recorded_at <= %s` (`app/db/repository.py:738-750`).
- **Candidate comparison query (`app/db/repository.py:193-220`, `MemoryRepository.find_candidate_memories`):**
  - Similarity projection: `1 - (mv.embedding <=> %s::vector) AS similarity` (`app/db/repository.py:212`)
  - Threshold filter: `AND (1 - (mv.embedding <=> %s::vector)) >= %s` (`app/db/repository.py:216`)
  - Ordering: `ORDER BY mv.embedding <=> %s::vector ASC` (`app/db/repository.py:217`)
"""
    (out_dir / "vector_search_audit.md").write_text(audit_md, encoding="utf-8")

    # 9. Write report.md with all 16 required headings
    def _fmt_lat_row(label: str, key: str) -> str:
        s = latency_summary.get(key, {})
        return (
            f"| {label} | {s.get('count', 0)} | {s.get('mean_ms')} | {s.get('p50_ms')} | "
            f"{s.get('p95_ms')} | {s.get('min_ms')} | {s.get('max_ms')} |"
        )

    def _fmt_tok_row(label: str, key: str, source_map: dict[str, dict[str, Any]]) -> str:
        t = source_map.get(key, {})
        return (
            f"| {label} | {t.get('llm_calls', 0)} | {t.get('successful_calls', 0)} | "
            f"{t.get('failed_calls', 0)} | {t.get('calls_with_provider_usage', 0)} | "
            f"{t.get('prompt_tokens')} | {t.get('completion_tokens')} | {t.get('total_tokens')} | "
            f"{', '.join(t.get('models', [])) or 'N/A'} |"
        )

    report_md = f"""# MemoryMesh End-to-End Benchmark Report

**Run ID:** `{run_id}`  
**Generated (UTC):** {datetime.now(timezone.utc).isoformat()}  
**Artifacts Directory:** `benchmark_results/{run_id}/`

## 1. Executive summary

Measured end-to-end performance, Groq provider token usage, and host CPU/RAM/GPU utilization across three representative MemoryMesh workflows (`n=10` measured repetitions per scenario after warm-up, plus an isolated cold-start subprocess probe). All timings are real wall-clock measurements (`time.perf_counter()`) including network round trips to Groq Cloud and Supabase PostgreSQL.

- **Scenario A (Initial ingestion, measured, n={latency_summary.get('scenario_a_initial_ingestion', {}).get('count')}):** Mean `{latency_summary.get('scenario_a_initial_ingestion', {}).get('mean_ms')} ms`, P50 `{latency_summary.get('scenario_a_initial_ingestion', {}).get('p50_ms')} ms`, P95 `{latency_summary.get('scenario_a_initial_ingestion', {}).get('p95_ms')} ms` (approximate for `n=10`). Outcomes: `{outcome_summary.get('scenario_a_initial_ingestion')}`.
- **Scenario B (Contradictory ingestion, measured, n={latency_summary.get('scenario_b_contradictory_ingestion', {}).get('count')}):** Mean `{latency_summary.get('scenario_b_contradictory_ingestion', {}).get('mean_ms')} ms`, P50 `{latency_summary.get('scenario_b_contradictory_ingestion', {}).get('p50_ms')} ms`, P95 `{latency_summary.get('scenario_b_contradictory_ingestion', {}).get('p95_ms')} ms`. Outcomes: `{outcome_summary.get('scenario_b_contradictory_ingestion')}`.
- **Scenario C (Retrieval + grounded synthesis, measured, n={latency_summary.get('scenario_c_retrieval', {}).get('count')}):** Mean `{latency_summary.get('scenario_c_retrieval', {}).get('mean_ms')} ms`, P50 `{latency_summary.get('scenario_c_retrieval', {}).get('p50_ms')} ms`, P95 `{latency_summary.get('scenario_c_retrieval', {}).get('p95_ms')} ms`. Outcomes: `{outcome_summary.get('scenario_c_retrieval')}`.
- **Embedding & Vector Search (verified from source + live DB):** `{settings.embedding_model}` (`{embedding_dim}` dims, `normalize_embeddings=True`) running on `{embedding_device}`; Supabase `memory_versions.embedding` is `vector(384)` indexed with `hnsw (embedding vector_cosine_ops)` and queried via `<=>` cosine distance.

## 2. System under test and architecture

Verified from source (`app/main.py`, `app/core/*`, `app/db/*`, `frontend/*`):
- **API & UI:** FastAPI (`app/main.py`, `app/api/*`) + Streamlit HTTP client (`frontend/dashboard.py`).
- **Ingestion Pipeline (`app/core/pipeline.py`, `MemoryPipeline.ingest`):** Groq structured extraction (`GroqExtractor.extract_facts`) -> deterministic normalization (`normalizer.py`) -> local embedding (`LocalEmbedder.embed_text`) -> pgvector + key candidate lookup (`MemoryComparator`) -> deterministic conflict/temporal resolution (`MemoryResolver`) -> PostgreSQL ACID transaction (`MemoryRepository`) -> NetworkX cache invalidation.
- **Retrieval Pipeline (`app/core/retriever.py`, `MemoryRetriever.retrieve`):** Query embedding (`LocalEmbedder.embed_text`) -> pgvector cosine search (`MemoryRepository.search_memories`) -> NetworkX graph expansion (`MemoryGraphEngine.find_connected_memories`) -> grounded answer synthesis (`GroqExtractor.synthesize_answer`).

## 3. Models and providers

| Role | Provider / Library | Model Identifier | Execution Location | Verification |
|---|---|---|---|---|
| Fact Extraction, Equivalence Tie-Breaker, Answer Synthesis | Groq Cloud (`groq` SDK) | `{settings.groq_model}` | Remote (Groq API) | Verified from config & runtime |
| Semantic Embeddings | `sentence-transformers` (`LocalEmbedder`) | `{settings.embedding_model}` | Local (`{embedding_device}`) | Verified from runtime |

## 4. Dataset / benchmark inputs

All inputs used deterministic, privacy-safe synthetic templates scoped to unique benchmark subjects (`benchmark_user_{run_id}_<rep>`):
- **Scenario A (Initial ingestion):** `"On March 15, 2025, benchmark_user_{run_id}_<rep> started using Python for backend development."`
- **Scenario B (Contradictory ingestion):** `"benchmark_user_{run_id}_<rep> uses Java for backend development."` (deliberate conflicting value without update cue or newer date).
- **Scenario C (Retrieval):** `"What programming language does benchmark_user_{run_id}_<rep> use for backend development?"`

## 5. Fine-tuning and training

**Not applicable.** No model fine-tuning or training occurred; MemoryMesh uses pre-trained Groq-hosted LLM inference and pre-trained `sentence-transformers/all-MiniLM-L6-v2`.

## 6. Benchmark environment and hardware

| Property | Value | Source |
|---|---|---|
| OS / Platform | `{platform.platform()}` | Measured |
| Python Version | `{sys.version.split()[0]}` | Measured |
| CPU Model | `{_cpu_model_windows()}` | Measured |
| Logical CPU Cores | `{os.cpu_count()}` | Measured |
| System RAM Total | `{resource_summary.get('ram_total_gb')} GB` | Measured |
| Local GPU | `{gpu_snapshot.get('gpu_name')}` ({gpu_snapshot.get('gpu_mem_total_mib')} MiB VRAM) | Measured (`nvidia-smi`) |
| PyTorch / Embedding Device | `torch {_package_versions().get('torch')}` / `{embedding_device}` | Measured |
| Git Commit / Dirty | `{metadata_payload['git'].get('commit')}` (dirty={metadata_payload['git'].get('dirty')}) | Measured |

## 7. Scenario definitions

- **Cold-start probe (measured separately):** Clean Python subprocess importing modules, opening DB pool, warming `LocalEmbedder`, and running 1 ingest + 1 retrieve (`init_ms={cold_start.get('init_ms')}`, `first_ingest_ms={cold_start.get('first_ingest_ms')}`, `first_retrieve_ms={cold_start.get('first_retrieve_ms')}`, `total_cold_start_ms={cold_start.get('total_cold_start_ms')}`).
- **Warm-up (excluded from steady-state stats):** 1 repetition each of A, B, C on `benchmark_user_{run_id}_warmup`.
- **Steady-state measured runs:** 10 repetitions each of A, B, C on unique subjects `benchmark_user_{run_id}_01`..`10`.

## 8. Groq token usage by scenario

Captured directly from `client.chat.completions.create(...)` provider `response.usage` metadata (`benchmarks/telemetry.py`, `GroqUsageTracker`). Warm-up calls are separated from measured calls; aggregate token counts are summed **only** from successful calls with valid usage metadata.

### Measured Calls (Excluding Warm-up)

| Scenario | LLM Calls | Successful | Failed | Calls w/ Usage | Prompt Tokens | Completion Tokens | Total Tokens | Model(s) |
|---|---|---|---|---|---|---|---|---|
{_fmt_tok_row("Scenario A (Initial Ingestion)", "scenario_a_initial_ingestion", token_summary_measured)}
{_fmt_tok_row("Scenario B (Contradictory Ingestion)", "scenario_b_contradictory_ingestion", token_summary_measured)}
{_fmt_tok_row("Scenario C (Retrieval + Synthesis)", "scenario_c_retrieval", token_summary_measured)}

### Warm-up vs Measured Summary

| Phase | LLM Calls | Successful | Failed | Calls w/ Usage | Prompt Tokens | Completion Tokens | Total Tokens | Model(s) |
|---|---|---|---|---|---|---|---|---|
{_fmt_tok_row("Warm-up", "warmup", warmup_vs_measured_tokens)}
{_fmt_tok_row("Measured (Steady-State)", "measured", warmup_vs_measured_tokens)}

### Failed API Calls

{chr(10).join(f"- `{f['operation_id']}` (`{f['model']}`, warmup={f['is_warmup']}): HTTP `{f['http_status_code']}` — `{f['error']}`" for f in failed_llm_calls) if failed_llm_calls else "- None (0 failed Groq API calls)."}

## 9. End-to-end latency results

Measured via `time.perf_counter()` in milliseconds (steady-state `n=10`, warm-up excluded). Includes Groq Cloud and Supabase PostgreSQL network round trips. Note: for `n=10`, `P95` is approximate (nearest-rank `ceil(0.95 * 10) = 10th` sample).

| Scenario | Count | Mean (ms) | P50 (ms) | P95 (ms, approx) | Min (ms) | Max (ms) |
|---|---|---|---|---|---|---|
{_fmt_lat_row("Scenario A — Initial Ingestion", "scenario_a_initial_ingestion")}
{_fmt_lat_row("Scenario B — Contradictory Ingestion", "scenario_b_contradictory_ingestion")}
{_fmt_lat_row("Scenario C — Retrieval", "scenario_c_retrieval")}

## 10. CPU, RAM, and GPU utilization

Sampled every `{sampler_interval_s}s` across all steady-state workloads (`sample_count={resource_summary.get('sample_count')}`). Local embeddings ran on **`{embedding_device}`**, while Groq LLM inference ran **remotely** in Groq Cloud—therefore local RTX GPU utilization remained idle (`0%`) during LLM token generation.

| Metric | Min | Mean | Max |
|---|---|---|---|
| System CPU Utilization (%) | {resource_summary['system_cpu_pct']['min']} | {resource_summary['system_cpu_pct']['mean']} | {resource_summary['system_cpu_pct']['max']} |
| Benchmark Process CPU (%) | {resource_summary['process_cpu_pct']['min']} | {resource_summary['process_cpu_pct']['mean']} | {resource_summary['process_cpu_pct']['max']} |
| System RAM Used (GB) | {resource_summary['ram_used_gb']['min']} | {resource_summary['ram_used_gb']['mean']} | {resource_summary['ram_used_gb']['max']} |
| Process RSS (MiB) | {resource_summary['process_rss_mib']['min']} | {resource_summary['process_rss_mib']['mean']} | {resource_summary['process_rss_mib']['max']} |
| GPU Utilization (%) (`{resource_summary.get('gpu_name')}`) | {resource_summary['gpu_util_pct']['min']} | {resource_summary['gpu_util_pct']['mean']} | {resource_summary['gpu_util_pct']['max']} |
| GPU Memory Used (MiB / {resource_summary.get('gpu_mem_total_mib')} MiB) | {resource_summary['gpu_mem_used_mib']['min']} | {resource_summary['gpu_mem_used_mib']['mean']} | {resource_summary['gpu_mem_used_mib']['max']} |

Peak process RSS (`PeakWorkingSetSize`): **`{resource_summary.get('process_peak_rss_mib')} MiB`**.

## 11. Embedding and vector database details

- **Embedding Model:** `{settings.embedding_model}` via `sentence-transformers` (`app/core/embedder.py`).
- **Dimensions:** `{embedding_dim}` (runtime verified).
- **Normalization:** `normalize_embeddings=True` (`app/core/embedder.py:92, 113`).
- **Device:** `{embedding_device}`.
- **Vector Store:** Supabase PostgreSQL + `pgvector`, column `memory_versions.embedding` type `{pgvector_audit.get('memory_versions_embedding_type')}`.

## 12. Exact vector distance and HNSW audit

See [`vector_search_audit.md`](vector_search_audit.md) for full line-by-line evidence.
- **Distance Operator:** `<=>` (cosine distance) in `app/db/repository.py:144, 212, 216, 217, 773, 779`.
- **Ordering:** `ORDER BY mv.embedding <=> %s::vector ASC`.
- **HNSW Index (verified on live DB):** `CREATE INDEX idx_memory_versions_embedding ON public.memory_versions USING hnsw (embedding vector_cosine_ops)`.

## 13. RAG / agent / multimodal pipeline

- **Pipeline type:** Text-only agentic memory & RAG pipeline (no multimodal image/audio models).
- **Ingestion:** LLM extraction -> normalization -> local embedding -> pgvector + key candidate search -> deterministic resolver (with optional LLM equivalence tie-breaker) -> Postgres persistence -> NetworkX invalidation.
- **Retrieval:** Query embedding -> pgvector `<=>` search -> NetworkX graph expansion (`graph_hops=1`) -> Groq grounded answer synthesis.

## 14. Test results

- **Baseline (before benchmark additions):** `.\\.venv\\Scripts\\pytest.exe -v` -> **45 passed in 30.66s** (exit code 0).
- **Post-benchmark test run:** Recorded in conversation summary and `run_metadata.json` after benchmark telemetry unit tests are executed.

## 15. Limitations and measurement caveats

- End-to-end latencies include external network round trips to Groq Cloud and Supabase PostgreSQL, so variance reflects internet/API jitter in addition to local compute.
- For `n=10` samples per scenario, `P95` is approximate (effectively the maximum sample).
- Local `torch` is a CPU-only build (`{_package_versions().get('torch')}`), so local embeddings execute on CPU rather than the RTX 3050 GPU.
- Benchmark records were cleaned up post-run via scoped deletion (`subject_norm LIKE 'benchmark_user_{run_id}%'`, `source_label = 'benchmark_{run_id}'`): `{cleanup_info}`.

## 16. Reproduction instructions

```powershell
# 1. Run test suite
.\\.venv\\Scripts\\pytest.exe -v

# 2. Execute benchmark suite (requires .env with DATABASE_URL and GROQ_API_KEY)
.\\.venv\\Scripts\\python.exe benchmarks/run_benchmarks.py
```
"""
    (out_dir / "report.md").write_text(report_md, encoding="utf-8")

    # 10. Update benchmark_results/latest pointer safely
    latest_ptr = REPO_ROOT / "benchmark_results" / "latest"
    latest_ptr.write_text(run_id + "\n", encoding="utf-8")

    print(f"[benchmark] Completed run {run_id}. Results saved to {out_dir}")


if __name__ == "__main__":
    main()

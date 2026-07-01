from dataclasses import dataclass, field
from typing import List

import numpy as np

from client import RequestResult


@dataclass(frozen=True)
class BenchmarkStats:
    label: str
    server: str
    endpoint: str
    total_requests: int
    successful_requests: int
    failed_requests: int
    error_rate: float
    duration_seconds: float
    throughput: float

    latency_mean_ms: float
    latency_median_ms: float
    latency_min_ms: float
    latency_max_ms: float
    latency_std_ms: float
    latency_p50_ms: float
    latency_p90_ms: float
    latency_p95_ms: float
    latency_p99_ms: float

    ttft_mean_ms: float
    ttft_median_ms: float
    ttft_p95_ms: float

    tps_mean: float
    tps_median: float

    tokens_output_mean: float

    errors: List[str] = field(default_factory=list)


def _percentile(data: List[float], p: float) -> float:
    if not data:
        return 0.0
    return float(np.percentile(data, p))


def _safe_mean(data: List[float]) -> float:
    return float(np.mean(data)) if data else 0.0


def _safe_std(data: List[float]) -> float:
    return float(np.std(data)) if data else 0.0


def compute_stats(
    results: List[RequestResult],
    duration_seconds: float,
    label: str = "",
) -> BenchmarkStats:
    successful = [r for r in results if r.success]
    failed = [r for r in results if not r.success]

    total = len(results)
    n_success = len(successful)
    n_failed = len(failed)
    error_rate = (n_failed / total) if total > 0 else 0.0
    throughput = (n_success / duration_seconds) if duration_seconds > 0 else 0.0

    latencies = [r.latency_ms for r in successful]
    ttfts = [r.ttft_ms for r in successful if r.ttft_ms > 0]
    tps_list = [r.tps for r in successful]
    tokens_list = [r.tokens_output for r in successful]

    server_name = results[0].server if results else ""
    endpoint_name = results[0].endpoint if results else ""
    errors = [r.error for r in failed if r.error]

    return BenchmarkStats(
        label=label,
        server=server_name,
        endpoint=endpoint_name,
        total_requests=total,
        successful_requests=n_success,
        failed_requests=n_failed,
        error_rate=error_rate,
        duration_seconds=duration_seconds,
        throughput=throughput,
        latency_mean_ms=_safe_mean(latencies),
        latency_median_ms=_percentile(latencies, 50),
        latency_min_ms=min(latencies) if latencies else 0.0,
        latency_max_ms=max(latencies) if latencies else 0.0,
        latency_std_ms=_safe_std(latencies),
        latency_p50_ms=_percentile(latencies, 50),
        latency_p90_ms=_percentile(latencies, 90),
        latency_p95_ms=_percentile(latencies, 95),
        latency_p99_ms=_percentile(latencies, 99),
        ttft_mean_ms=_safe_mean(ttfts),
        ttft_median_ms=_percentile(ttfts, 50),
        ttft_p95_ms=_percentile(ttfts, 95),
        tps_mean=_safe_mean(tps_list),
        tps_median=_percentile(tps_list, 50),
        tokens_output_mean=_safe_mean(tokens_list),
        errors=errors,
    )


def stats_to_dict(stats: BenchmarkStats) -> dict:
    return {
        "label": stats.label,
        "server": stats.server,
        "endpoint": stats.endpoint,
        "total_requests": stats.total_requests,
        "successful_requests": stats.successful_requests,
        "failed_requests": stats.failed_requests,
        "error_rate": round(stats.error_rate, 4),
        "duration_seconds": round(stats.duration_seconds, 3),
        "throughput_rps": round(stats.throughput, 2),
        "latency": {
            "mean_ms": round(stats.latency_mean_ms, 2),
            "median_ms": round(stats.latency_median_ms, 2),
            "min_ms": round(stats.latency_min_ms, 2),
            "max_ms": round(stats.latency_max_ms, 2),
            "std_ms": round(stats.latency_std_ms, 2),
            "p50_ms": round(stats.latency_p50_ms, 2),
            "p90_ms": round(stats.latency_p90_ms, 2),
            "p95_ms": round(stats.latency_p95_ms, 2),
            "p99_ms": round(stats.latency_p99_ms, 2),
        },
        "ttft": {
            "mean_ms": round(stats.ttft_mean_ms, 2),
            "median_ms": round(stats.ttft_median_ms, 2),
            "p95_ms": round(stats.ttft_p95_ms, 2),
        },
        "tps": {
            "mean": round(stats.tps_mean, 2),
            "median": round(stats.tps_median, 2),
        },
        "tokens_output_mean": round(stats.tokens_output_mean, 2),
        "errors": stats.errors[:10],
    }

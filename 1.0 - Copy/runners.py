import asyncio
import time
from typing import Callable, List

import aiohttp
from rich.console import Console

from client import RequestResult, check_models, send_chat_streaming, send_completions, send_embeddings
from config import BenchmarkConfig, ServerConfig
from metrics import BenchmarkStats, compute_stats

console = Console()


async def run_warmup(
    session: aiohttp.ClientSession,
    server: ServerConfig,
    prompt: str,
    n_requests: int = 3,
    timeout_total: int = 120,
) -> None:
    console.print(f"[dim]Warmup [{server.name}]: {n_requests} requisicoes...[/dim]")
    for i in range(n_requests):
        result = await send_chat_streaming(
            session, server, prompt,
            max_tokens=100, timeout_total=timeout_total,
        )
        status = "OK" if result.success else f"FALHA ({result.error[:80]})"
        console.print(f"[dim]  Warmup {i + 1}/{n_requests}: {status} ({result.latency_ms:.0f}ms)[/dim]")
    console.print(f"[dim]Warmup [{server.name}] concluido.[/dim]\n")


async def run_server_check(
    session: aiohttp.ClientSession,
    server: ServerConfig,
) -> bool:
    console.print(f"[bold]Verificando {server.name}[/bold] ({server.base_url})")
    models = await check_models(session, server)
    if models:
        names = [m.get("id", m.get("name", "?")) for m in models[:5]]
        console.print(f"  [green]Online[/green] - Modelos disponiveis: {', '.join(names)}")
        return True
    else:
        console.print(f"  [red]Offline ou sem modelos[/red]")
        return False


async def run_latency_test(
    session: aiohttp.ClientSession,
    server: ServerConfig,
    prompt: str,
    n_requests: int = 20,
    max_tokens: int = 256,
    timeout_total: int = 120,
) -> BenchmarkStats:
    console.print(
        f"\n[bold blue]Teste de Latencia [{server.name}][/bold blue] - "
        f"{n_requests} requisicoes sequenciais"
    )

    results: List[RequestResult] = []
    for i in range(n_requests):
        result = await send_chat_streaming(
            session, server, prompt,
            max_tokens=max_tokens, timeout_total=timeout_total,
        )
        results.append(result)
        icon = "+" if result.success else "x"
        console.print(
            f"  [{icon}] Req {i + 1:>{len(str(n_requests))}}/{n_requests} "
            f"lat={result.latency_ms:.0f}ms ttft={result.ttft_ms:.0f}ms "
            f"tps={result.tps:.1f} tok={result.tokens_output}"
        )

    elapsed = n_requests * 0.0
    # Duration is sum of all latencies (sequential)
    elapsed = sum(r.latency_ms for r in results) / 1000.0
    stats = compute_stats(results, elapsed, label=f"latency_{server.name}")
    console.print(f"  [green]Concluido em {elapsed:.2f}s[/green]\n")
    return stats


async def run_concurrency_test(
    session: aiohttp.ClientSession,
    server: ServerConfig,
    prompt: str,
    levels: List[int] | None = None,
    requests_per_level: int = 10,
    max_tokens: int = 256,
    timeout_total: int = 120,
) -> List[BenchmarkStats]:
    levels = levels or [1, 2, 4, 8, 16, 32]

    console.print(
        f"\n[bold blue]Teste de Concorrencia [{server.name}][/bold blue] - "
        f"niveis {levels}, {requests_per_level} req/nivel"
    )

    all_stats: List[BenchmarkStats] = []

    for level in levels:
        console.print(f"\n  [bold]Concorrencia: {level}[/bold]")

        semaphore = asyncio.Semaphore(level)

        async def _bounded_request() -> RequestResult:
            async with semaphore:
                return await send_chat_streaming(
                    session, server, prompt,
                    max_tokens=max_tokens, timeout_total=timeout_total,
                )

        start = time.perf_counter()
        tasks = [_bounded_request() for _ in range(requests_per_level)]
        results = await asyncio.gather(*tasks)
        elapsed = time.perf_counter() - start

        stats = compute_stats(
            list(results), elapsed, label=f"concurrency_{level}_{server.name}",
        )
        all_stats.append(stats)

        console.print(
            f"    OK: {stats.successful_requests}/{stats.total_requests} | "
            f"TP: {stats.throughput:.2f} req/s | "
            f"Lat media: {stats.latency_mean_ms:.0f}ms | "
            f"P95: {stats.latency_p95_ms:.0f}ms | "
            f"TTFT: {stats.ttft_mean_ms:.0f}ms"
        )

    console.print()
    return all_stats


async def run_stress_test(
    session: aiohttp.ClientSession,
    server: ServerConfig,
    prompt: str,
    requests_per_level: int = 10,
    max_concurrent: int = 64,
    error_threshold: float = 0.20,
    max_tokens: int = 256,
    timeout_total: int = 120,
) -> List[BenchmarkStats]:
    console.print(
        f"\n[bold red]Stress Test [{server.name}][/bold red] - "
        f"incrementando ate falha ou {max_concurrent} concorrentes"
    )

    all_stats: List[BenchmarkStats] = []
    level = 1

    while level <= max_concurrent:
        console.print(f"  [bold]Stress nivel: {level}[/bold]")

        semaphore = asyncio.Semaphore(level)

        async def _bounded_request() -> RequestResult:
            async with semaphore:
                return await send_chat_streaming(
                    session, server, prompt,
                    max_tokens=max_tokens, timeout_total=timeout_total,
                )

        start = time.perf_counter()
        tasks = [_bounded_request() for _ in range(requests_per_level)]
        results = await asyncio.gather(*tasks)
        elapsed = time.perf_counter() - start

        stats = compute_stats(
            list(results), elapsed, label=f"stress_{level}_{server.name}",
        )
        all_stats.append(stats)

        console.print(
            f"    Erro: {stats.error_rate:.1%} | "
            f"TP: {stats.throughput:.2f} req/s | "
            f"Lat media: {stats.latency_mean_ms:.0f}ms"
        )

        if stats.error_rate >= error_threshold:
            console.print(
                f"    [red]Taxa de erro ({stats.error_rate:.1%}) >= "
                f"limite ({error_threshold:.0%}). Parando.[/red]"
            )
            break

        level *= 2

    console.print()
    return all_stats


async def run_endpoint_test(
    session: aiohttp.ClientSession,
    server: ServerConfig,
    prompt: str,
    endpoint_type: str = "chat",
    n_requests: int = 10,
    max_tokens: int = 256,
    timeout_total: int = 120,
) -> BenchmarkStats:
    console.print(
        f"\n[bold magenta]Teste de Endpoint [{server.name}] {endpoint_type.upper()}[/bold magenta] "
        f"- {n_requests} requisicoes"
    )

    send_fn: Callable[..., RequestResult]
    if endpoint_type == "chat":
        send_fn = send_chat_streaming
    elif endpoint_type == "completions":
        send_fn = send_completions
    elif endpoint_type == "embeddings":
        send_fn = send_embeddings
    else:
        console.print(f"  [red]Endpoint desconhecido: {endpoint_type}[/red]")
        return BenchmarkStats(
            label=f"endpoint_{endpoint_type}_{server.name}",
            server=server.name, endpoint=endpoint_type,
            total_requests=0, successful_requests=0, failed_requests=0,
            error_rate=1.0, duration_seconds=0.0, throughput=0.0,
            latency_mean_ms=0, latency_median_ms=0, latency_min_ms=0,
            latency_max_ms=0, latency_std_ms=0,
            latency_p50_ms=0, latency_p90_ms=0, latency_p95_ms=0, latency_p99_ms=0,
            ttft_mean_ms=0, ttft_median_ms=0, ttft_p95_ms=0,
            tps_mean=0, tps_median=0, tokens_output_mean=0,
        )

    results: List[RequestResult] = []
    start = time.perf_counter()

    for i in range(n_requests):
        if endpoint_type == "embeddings":
            result = await send_fn(session, server, prompt, timeout_total=timeout_total)
        elif endpoint_type == "completions":
            result = await send_fn(
                session, server, prompt,
                max_tokens=max_tokens, timeout_total=timeout_total,
            )
        else:
            result = await send_fn(
                session, server, prompt,
                max_tokens=max_tokens, timeout_total=timeout_total,
            )
        results.append(result)
        icon = "+" if result.success else "x"
        console.print(
            f"  [{icon}] Req {i + 1}/{n_requests} lat={result.latency_ms:.0f}ms"
        )

    elapsed = time.perf_counter() - start
    stats = compute_stats(results, elapsed, label=f"endpoint_{endpoint_type}_{server.name}")
    console.print(f"  [green]Concluido em {elapsed:.2f}s[/green]\n")
    return stats

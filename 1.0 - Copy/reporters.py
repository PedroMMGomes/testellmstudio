import csv
import json
import os
from collections import defaultdict
from datetime import datetime
from typing import List

from rich.console import Console
from rich.table import Table

from metrics import BenchmarkStats, stats_to_dict

console = Console()


def _fmt_ms(value: float) -> str:
    return f"{value:,.1f}"


def _fmt_pct(value: float) -> str:
    return f"{value:.1%}"


def print_latency_report(stats: BenchmarkStats) -> None:
    table = Table(
        title=f"Latencia [{stats.server}] ({stats.endpoint})",
        show_lines=True,
    )
    table.add_column("Metrica", style="bold cyan")
    table.add_column("Valor", justify="right")

    table.add_row("Requisicoes totais", str(stats.total_requests))
    table.add_row("Sucesso / Falha", f"{stats.successful_requests} / {stats.failed_requests}")
    table.add_row("Taxa de erro", _fmt_pct(stats.error_rate))
    table.add_row("Duracao total", f"{stats.duration_seconds:.2f}s")
    table.add_row("Throughput", f"{stats.throughput:.2f} req/s")
    table.add_row("Tokens output (media)", f"{stats.tokens_output_mean:.1f}")

    table.add_section()
    table.add_row("Latencia media", _fmt_ms(stats.latency_mean_ms) + " ms")
    table.add_row("Latencia mediana", _fmt_ms(stats.latency_median_ms) + " ms")
    table.add_row("Latencia min", _fmt_ms(stats.latency_min_ms) + " ms")
    table.add_row("Latencia max", _fmt_ms(stats.latency_max_ms) + " ms")
    table.add_row("Desvio padrao", _fmt_ms(stats.latency_std_ms) + " ms")

    table.add_section()
    table.add_row("P50 latencia", _fmt_ms(stats.latency_p50_ms) + " ms")
    table.add_row("P90 latencia", _fmt_ms(stats.latency_p90_ms) + " ms")
    table.add_row("P95 latencia", _fmt_ms(stats.latency_p95_ms) + " ms")
    table.add_row("P99 latencia", _fmt_ms(stats.latency_p99_ms) + " ms")

    if stats.ttft_mean_ms > 0:
        table.add_section()
        table.add_row("TTFT medio", _fmt_ms(stats.ttft_mean_ms) + " ms")
        table.add_row("TTFT mediana", _fmt_ms(stats.ttft_median_ms) + " ms")
        table.add_row("TTFT P95", _fmt_ms(stats.ttft_p95_ms) + " ms")

    if stats.tps_mean > 0:
        table.add_section()
        table.add_row("TPS medio", f"{stats.tps_mean:.2f}")
        table.add_row("TPS mediana", f"{stats.tps_median:.2f}")

    console.print(table)
    console.print()


def print_comparison_table(all_stats: List[BenchmarkStats], title: str = "Comparativo") -> None:
    if not all_stats:
        return

    table = Table(title=title, show_lines=True)
    table.add_column("Servidor", style="bold")
    table.add_column("Concorrencia", justify="center")
    table.add_column("Sucesso", justify="right")

    columns = [
        ("Erro %", "error_rate", _fmt_pct),
        ("Throughput (req/s)", "throughput", lambda v: f"{v:.2f}"),
        ("Latencia media (ms)", "latency_mean_ms", _fmt_ms),
        ("Latencia P95 (ms)", "latency_p95_ms", _fmt_ms),
        ("Latencia P99 (ms)", "latency_p99_ms", _fmt_ms),
        ("TTFT medio (ms)", "ttft_mean_ms", _fmt_ms),
        ("TPS medio", "tps_mean", lambda v: f"{v:.2f}"),
        ("Tokens (media)", "tokens_output_mean", lambda v: f"{v:.1f}"),
    ]

    for col_name, _, _ in columns:
        table.add_column(col_name, justify="right")

    for stats in all_stats:
        concurrency = (
            stats.label.split("_")[1] if "_" in stats.label and stats.label.startswith("concurrency")
            else stats.label.split("_")[1] if "_" in stats.label and stats.label.startswith("stress")
            else "-"
        )
        row = [stats.server, concurrency, f"{stats.successful_requests}/{stats.total_requests}"]
        for _, attr, fmt in columns:
            row.append(fmt(getattr(stats, attr)))
        table.add_row(*row)

    console.print(table)
    console.print()


def print_bar_chart(
    all_stats: List[BenchmarkStats],
    value_attr: str,
    title: str,
    width: int = 40,
) -> None:
    if not all_stats:
        return

    values = [getattr(s, value_attr) for s in all_stats]
    labels = [f"{s.server}|{s.label.split('_', 2)[-1]}" for s in all_stats]
    max_val = max(values) if values else 1

    console.print(f"\n[bold]{title}[/bold]")
    for label, value in zip(labels, values):
        bar_len = int((value / max_val) * width) if max_val > 0 else 0
        bar = "\u2588" * bar_len
        console.print(f"  {label:>20} |{bar:<{width}} {value:>8.1f}")
    console.print()


def print_server_comparison(
    lmstudio_stats: List[BenchmarkStats],
    ollama_stats: List[BenchmarkStats],
) -> None:
    if not lmstudio_stats and not ollama_stats:
        return

    console.print("\n" + "=" * 70)
    console.print("[bold green]COMPARACAO LM Studio vs Ollama[/bold green]")
    console.print("=" * 70)

    all_combined = lmstudio_stats + ollama_stats

    grouped: dict[str, list[BenchmarkStats]] = defaultdict(list)
    for stats in all_combined:
        # Extract concurrency level from label
        parts = stats.label.split("_")
        if len(parts) >= 2:
            level = parts[1]
        else:
            level = "0"
        grouped[level].append(stats)

    table = Table(
        title="Head-to-Head: LM Studio vs Ollama",
        show_lines=True,
    )
    table.add_column("Nivel", style="bold", justify="center")
    table.add_column("Servidor", style="cyan")
    table.add_column("Throughput", justify="right")
    table.add_column("Latencia media", justify="right")
    table.add_column("Latencia P95", justify="right")
    table.add_column("TTFT medio", justify="right")
    table.add_column("TPS", justify="right")
    table.add_column("Erro", justify="right")

    for level in sorted(grouped.keys(), key=lambda x: int(x) if x.isdigit() else 0):
        for stats in grouped[level]:
            table.add_row(
                level,
                stats.server,
                f"{stats.throughput:.2f} req/s",
                _fmt_ms(stats.latency_mean_ms) + " ms",
                _fmt_ms(stats.latency_p95_ms) + " ms",
                _fmt_ms(stats.ttft_mean_ms) + " ms",
                f"{stats.tps_mean:.2f}",
                _fmt_pct(stats.error_rate),
            )

    console.print(table)

    # Winner summary
    console.print("\n[bold]Resumo - Vencedor por categoria:[/bold]")
    categories = [
        ("Menor latencia media", "latency_mean_ms", True),
        ("Maior throughput", "throughput", False),
        ("Menor TTFT", "ttft_mean_ms", True),
        ("Maior TPS", "tps_mean", False),
    ]

    for cat_name, attr, lower_is_better in categories:
        best = None
        best_val = None
        for stats in all_combined:
            val = getattr(stats, attr)
            if val <= 0:
                continue
            if best_val is None or (lower_is_better and val < best_val) or (not lower_is_better and val > best_val):
                best_val = val
                best = stats
        if best:
            console.print(f"  {cat_name}: [green]{best.server}[/green] ({_fmt_ms(best_val)})")

    console.print()


def export_json(all_stats: List[BenchmarkStats], results_dir: str) -> str:
    os.makedirs(results_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filepath = os.path.join(results_dir, f"benchmark_{timestamp}.json")

    data = {
        "timestamp": timestamp,
        "results": [stats_to_dict(s) for s in all_stats],
    }

    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    return filepath


def export_csv(all_stats: List[BenchmarkStats], results_dir: str) -> str:
    os.makedirs(results_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filepath = os.path.join(results_dir, f"benchmark_{timestamp}.csv")

    if not all_stats:
        return filepath

    headers = [
        "label", "server", "endpoint",
        "total_requests", "successful_requests", "failed_requests",
        "error_rate", "throughput_rps",
        "latency_mean_ms", "latency_median_ms",
        "latency_p50_ms", "latency_p90_ms", "latency_p95_ms", "latency_p99_ms",
        "ttft_mean_ms", "ttft_p95_ms",
        "tps_mean", "tps_median",
        "tokens_output_mean",
    ]

    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        for stats in all_stats:
            row = {h: getattr(stats, h, "") for h in headers}
            row["error_rate"] = f"{stats.error_rate:.4f}"
            row["throughput_rps"] = f"{stats.throughput:.2f}"
            writer.writerow(row)

    return filepath


def print_final_report(
    latency_stats_by_server: dict[str, BenchmarkStats | None],
    concurrency_stats_by_server: dict[str, List[BenchmarkStats]],
    stress_stats_by_server: dict[str, List[BenchmarkStats]],
    results_dir: str,
) -> None:
    console.print("\n" + "=" * 70)
    console.print("[bold green]RELATORIO FINAL DO BENCHMARK[/bold green]")
    console.print("=" * 70 + "\n")

    for server_name, stats in latency_stats_by_server.items():
        if stats:
            print_latency_report(stats)

    all_concurrency = []
    for server_name, stats_list in concurrency_stats_by_server.items():
        if stats_list:
            print_comparison_table(
                stats_list,
                title=f"Concorrencia [{server_name}]",
            )
            all_concurrency.extend(stats_list)

    all_stress = []
    for server_name, stats_list in stress_stats_by_server.items():
        if stats_list:
            print_comparison_table(
                stats_list,
                title=f"Stress Test [{server_name}]",
            )
            all_stress.extend(stats_list)

    # Head-to-head comparison if both servers have data
    servers_with_data = [
        name for name, stats in concurrency_stats_by_server.items() if stats
    ]
    if len(servers_with_data) >= 2:
        print_server_comparison(
            concurrency_stats_by_server.get(servers_with_data[0], []),
            concurrency_stats_by_server.get(servers_with_data[1], []),
        )

    # Bar charts for each server
    for server_name, stats_list in concurrency_stats_by_server.items():
        if stats_list:
            print_bar_chart(
                stats_list, "throughput",
                f"Throughput [{server_name}] (req/s)",
            )
            print_bar_chart(
                stats_list, "latency_p95_ms",
                f"Latencia P95 [{server_name}] (ms)",
            )
            print_bar_chart(
                stats_list, "tps_mean",
                f"Tokens/s [{server_name}]",
            )

    # Collect all stats for export
    all_stats = []
    for stats in latency_stats_by_server.values():
        if stats:
            all_stats.append(stats)
    for stats_list in concurrency_stats_by_server.values():
        all_stats.extend(stats_list)
    for stats_list in stress_stats_by_server.values():
        all_stats.extend(stats_list)

    if all_stats:
        json_path = export_json(all_stats, results_dir)
        csv_path = export_csv(all_stats, results_dir)
        console.print(f"[green]Resultados exportados:[/green]")
        console.print(f"  JSON: {json_path}")
        console.print(f"  CSV:  {csv_path}")
        console.print()

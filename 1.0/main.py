import argparse
import asyncio
import sys

import aiohttp
from rich.console import Console
from rich.panel import Panel

from config import PROMPTS, BenchmarkConfig, ServerConfig, build_default_servers
from reporters import print_final_report
from runners import (
    run_concurrency_test,
    run_endpoint_test,
    run_latency_test,
    run_server_check,
    run_stress_test,
    run_warmup,
)

console = Console()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark LLM Servers - LM Studio / Ollama / vLLM",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Exemplos:\n"
            "  python main.py --mode full --servers lmstudio\n"
            "  python main.py --mode compare --servers lmstudio vllm\n"
            "  python main.py --mode compare --servers lmstudio ollama vllm\n"
            "  python main.py --mode concurrency --servers vllm --concurrency-levels 1 4 8 16\n"
            "  python main.py --mode endpoints --servers vllm --endpoints chat completions embeddings\n"
            "  python main.py --mode stress --servers ollama\n"
        ),
    )
    parser.add_argument(
        "--mode",
        choices=["latency", "concurrency", "stress", "full", "compare", "endpoints"],
        default="full",
        help=(
            "Tipo de teste: latency, concurrency, stress, full, compare, endpoints"
        ),
    )
    parser.add_argument(
        "--servers",
        nargs="+",
        choices=["lmstudio", "ollama", "vllm"],
        default=["lmstudio", "ollama", "vllm"],
        help="Servidores a testar (default: lmstudio ollama vllm)",
    )
    parser.add_argument(
        "--lmstudio-url",
        default="http://192.168.3.14:5252",
        help="URL do LM Studio (default: http://192.168.3.14:5252)",
    )
    parser.add_argument(
        "--lmstudio-model",
        default="gemma-4-e4b-it",
        help="Modelo no LM Studio (default: gemma-4-e4b-it)",
    )
    parser.add_argument(
        "--ollama-url",
        default="http://192.168.3.14:11434",
        help="URL do Ollama (default: http://192.168.3.14:11434)",
    )
    parser.add_argument(
        "--ollama-model",
        default="gemma4:4b",
        help="Modelo no Ollama (default: gemma4:4b)",
    )
    parser.add_argument(
        "--vllm-url",
        default="http://localhost:8000",
        help="URL do vLLM (default: http://localhost:8000)",
    )
    parser.add_argument(
        "--vllm-model",
        default="google/gemma-3-4b-it",
        help="Modelo no vLLM (default: google/gemma-3-4b-it)",
    )
    parser.add_argument(
        "--prompt",
        choices=["short", "medium"],
        default="short",
        help="Tamanho do prompt (default: short)",
    )
    parser.add_argument(
        "--concurrency-levels",
        type=int,
        nargs="+",
        default=[1, 2, 4, 8, 16, 32],
        help="Niveis de concorrencia (default: 1 2 4 8 16 32)",
    )
    parser.add_argument(
        "--requests-per-level",
        type=int,
        default=10,
        help="Requisicoes por nivel de concorrencia (default: 10)",
    )
    parser.add_argument(
        "--requests",
        type=int,
        default=20,
        help="Requisicoes no teste de latencia (default: 20)",
    )
    parser.add_argument(
        "--endpoints",
        nargs="+",
        choices=["chat", "completions", "embeddings"],
        default=["chat", "completions", "embeddings"],
        help="Endpoints a testar no modo endpoints (default: chat completions embeddings)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=256,
        help="Max tokens na resposta (default: 256)",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=120,
        help="Timeout em segundos (default: 120)",
    )
    parser.add_argument(
        "--results-dir",
        default="results",
        help="Diretorio para salvar resultados (default: results)",
    )
    parser.add_argument(
        "--no-warmup",
        action="store_true",
        help="Pular warmup antes dos testes",
    )
    return parser.parse_args()


def build_servers(args: argparse.Namespace) -> dict[str, ServerConfig]:
    servers = {}
    if "lmstudio" in args.servers:
        servers["lmstudio"] = ServerConfig(
            name="LM Studio",
            base_url=args.lmstudio_url,
            model=args.lmstudio_model,
        )
    if "ollama" in args.servers:
        servers["ollama"] = ServerConfig(
            name="Ollama",
            base_url=args.ollama_url,
            model=args.ollama_model,
        )
    if "vllm" in args.servers:
        servers["vllm"] = ServerConfig(
            name="vLLM",
            base_url=args.vllm_url,
            model=args.vllm_model,
        )
    return servers


async def run(args: argparse.Namespace) -> None:
    servers = build_servers(args)
    prompt = PROMPTS.get(args.prompt, PROMPTS["short"])

    console.print(Panel(
        f"[bold]LLM Benchmark - Multi-Server[/bold]\n\n"
        f"Servidores: [cyan]{', '.join(s.name for s in servers.values())}[/cyan]\n"
        f"Modo: [yellow]{args.mode}[/yellow]\n"
        f"Prompt: [dim]{prompt[:80]}{'...' if len(prompt) > 80 else ''}[/dim]\n"
        f"Max tokens: {args.max_tokens}",
        title="Configuracao",
        expand=False,
    ))

    latency_by_server: dict[str, object] = {}
    concurrency_by_server: dict[str, list] = {}
    stress_by_server: dict[str, list] = {}

    async with aiohttp.ClientSession() as session:
        # Check which servers are online
        online_servers: dict[str, ServerConfig] = {}
        for key, server in servers.items():
            is_online = await run_server_check(session, server)
            if is_online:
                online_servers[key] = server
            else:
                console.print(f"[yellow]Pulando {server.name} (offline)[/yellow]\n")

        if not online_servers:
            console.print("[red]Nenhum servidor online. Abortando.[/red]")
            return

        # Warmup
        if not args.no_warmup:
            for key, server in online_servers.items():
                await run_warmup(
                    session, server, prompt,
                    timeout_total=args.timeout,
                )

        # Latency test
        if args.mode in ("latency", "full", "compare"):
            for key, server in online_servers.items():
                latency_by_server[key] = await run_latency_test(
                    session, server, prompt,
                    n_requests=args.requests,
                    max_tokens=args.max_tokens,
                    timeout_total=args.timeout,
                )

        # Concurrency test
        if args.mode in ("concurrency", "full", "compare"):
            for key, server in online_servers.items():
                concurrency_by_server[key] = await run_concurrency_test(
                    session, server, prompt,
                    levels=args.concurrency_levels,
                    requests_per_level=args.requests_per_level,
                    max_tokens=args.max_tokens,
                    timeout_total=args.timeout,
                )

        # Stress test
        if args.mode in ("stress", "full"):
            for key, server in online_servers.items():
                stress_by_server[key] = await run_stress_test(
                    session, server, prompt,
                    requests_per_level=args.requests_per_level,
                    max_tokens=args.max_tokens,
                    timeout_total=args.timeout,
                )

        # Endpoint tests
        if args.mode == "endpoints":
            for key, server in online_servers.items():
                for ep in args.endpoints:
                    await run_endpoint_test(
                        session, server, prompt,
                        endpoint_type=ep,
                        n_requests=args.requests_per_level,
                        max_tokens=args.max_tokens,
                        timeout_total=args.timeout,
                    )

    print_final_report(
        latency_stats_by_server=latency_by_server,
        concurrency_stats_by_server=concurrency_by_server,
        stress_stats_by_server=stress_by_server,
        results_dir=args.results_dir,
    )


def main() -> None:
    args = parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()

import subprocess
import sys
import time
from typing import Optional

from rich.console import Console

console = Console()

COMPOSE_FILE = "docker-compose.yml"


def _run(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, check=check)


def _compose_cmd(*args: str) -> list[str]:
    return ["docker", "compose", "-f", COMPOSE_FILE] + list(args)


def is_docker_available() -> bool:
    try:
        result = _run(["docker", "--version"], check=False)
        return result.returncode == 0
    except FileNotFoundError:
        return False


def is_nvidia_runtime_available() -> bool:
    try:
        result = _run(["docker", "info", "-f", "{{.Runtimes.nvidia}}"], check=False)
        return "nvidia" in result.stdout.lower() or result.returncode == 0
    except Exception:
        return False


def start_vllm(
    model: str = "google/gemma-3-4b-it",
    gpu_util: float = 0.90,
    max_model_len: int = 4096,
    port: int = 8000,
) -> None:
    console.print(f"[bold green]Iniciando vLLM no Docker...[/bold green]")
    console.print(f"  Modelo: [cyan]{model}[/cyan]")
    console.print(f"  GPU utilization: {gpu_util}")
    console.print(f"  Max model len: {max_model_len}")
    console.print(f"  Porta: {port}")

    env = {
        "VLLM_MODEL": model,
        "VLLM_GPU_UTIL": str(gpu_util),
        "VLLM_MAX_MODEL_LEN": str(max_model_len),
    }

    cmd = _compose_cmd("up", "-d")
    console.print(f"\n  [dim]{' '.join(cmd)}[/dim]\n")

    import os
    env_full = {**os.environ, **env}
    result = subprocess.run(cmd, env=env_full, capture_output=True, text=True)

    if result.returncode != 0:
        console.print(f"[red]Erro ao iniciar:[/red]\n{result.stderr}")
        return

    console.print("[green]Container iniciado.[/green] Aguardando healthcheck...")
    _wait_healthy(port)


def stop_vllm() -> None:
    console.print("[bold yellow]Parando vLLM...[/bold yellow]")
    result = _run(_compose_cmd("down"), check=False)
    if result.returncode == 0:
        console.print("[green]Container parado.[/green]")
    else:
        console.print(f"[red]Erro:[/red] {result.stderr}")


def status_vllm() -> None:
    console.print("[bold]Status vLLM:[/bold]")
    result = _run(_compose_cmd("ps"), check=False)
    console.print(result.stdout if result.stdout else "(nenhum container rodando)")


def logs_vllm(lines: int = 50) -> None:
    result = _run(_compose_cmd("logs", "--tail", str(lines)), check=False)
    console.print(result.stdout[-3000:] if len(result.stdout) > 3000 else result.stdout)


def _wait_healthy(port: int, timeout: int = 300) -> bool:
    import urllib.request
    import urllib.error

    start = time.time()
    url = f"http://localhost:{port}/health"

    while time.time() - start < timeout:
        try:
            req = urllib.request.Request(url)
            with urllib.request.urlopen(req, timeout=3) as resp:
                if resp.status == 200:
                    console.print(f"\n[bold green]vLLM saudavel![/bold green] ({url})")
                    console.print(f"  Tempo de startup: {time.time() - start:.1f}s\n")
                    return True
        except (urllib.error.URLError, ConnectionError, OSError):
            elapsed = time.time() - start
            console.print(f"  [dim]Aguardando... ({elapsed:.0f}s)[/dim]", end="\r")
            time.sleep(5)

    console.print(f"\n[red]Timeout apos {timeout}s esperando vLLM ficar saudavel.[/red]")
    return False


def main():
    if not is_docker_available():
        console.print("[red]Docker nao encontrado. Instale o Docker primeiro.[/red]")
        sys.exit(1)

    if len(sys.argv) < 2:
        console.print("[bold]Uso: python docker_manager.py <comando> [opcoes][/bold]\n")
        console.print("Comandos:")
        console.print("  start   [--model MODEL] [--gpu-util FLOAT] [--port INT]  Iniciar vLLM")
        console.print("  stop                                                         Parar vLLM")
        console.print("  status                                                       Ver status")
        console.print("  logs    [--lines N]                                          Ver logs")
        sys.exit(0)

    command = sys.argv[1]

    if command == "start":
        model = "google/gemma-3-4b-it"
        gpu_util = 0.90
        max_model_len = 4096
        port = 8000

        args = sys.argv[2:]
        i = 0
        while i < len(args):
            if args[i] == "--model" and i + 1 < len(args):
                model = args[i + 1]; i += 2
            elif args[i] == "--gpu-util" and i + 1 < len(args):
                gpu_util = float(args[i + 1]); i += 2
            elif args[i] == "--max-model-len" and i + 1 < len(args):
                max_model_len = int(args[i + 1]); i += 2
            elif args[i] == "--port" and i + 1 < len(args):
                port = int(args[i + 1]); i += 2
            else:
                i += 1

        start_vllm(model=model, gpu_util=gpu_util, max_model_len=max_model_len, port=port)

    elif command == "stop":
        stop_vllm()

    elif command == "status":
        status_vllm()

    elif command == "logs":
        lines = 50
        if "--lines" in sys.argv:
            idx = sys.argv.index("--lines")
            if idx + 1 < len(sys.argv):
                lines = int(sys.argv[idx + 1])
        logs_vllm(lines)

    else:
        console.print(f"[red]Comando desconhecido: {command}[/red]")


if __name__ == "__main__":
    main()

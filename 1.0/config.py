from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass(frozen=True)
class ServerConfig:
    name: str
    base_url: str
    model: str
    chat_endpoint: str = "/v1/chat/completions"
    completions_endpoint: str = "/v1/completions"
    embeddings_endpoint: str = "/v1/embeddings"
    models_endpoint: str = "/v1/models"

    @property
    def chat_url(self) -> str:
        return f"{self.base_url.rstrip('/')}{self.chat_endpoint}"

    @property
    def completions_url(self) -> str:
        return f"{self.base_url.rstrip('/')}{self.completions_endpoint}"

    @property
    def embeddings_url(self) -> str:
        return f"{self.base_url.rstrip('/')}{self.embeddings_endpoint}"

    @property
    def models_url(self) -> str:
        return f"{self.base_url.rstrip('/')}{self.models_endpoint}"


@dataclass(frozen=True)
class BenchmarkConfig:
    servers: Dict[str, ServerConfig] = field(default_factory=dict)

    timeout_seconds: int = 120
    connect_timeout_seconds: int = 30

    concurrency_levels: List[int] = field(default_factory=lambda: [1, 2, 4, 8, 16, 32])
    requests_per_level: int = 10
    warmup_requests: int = 3
    stress_max_concurrent: int = 64
    stress_error_threshold: float = 0.20

    max_tokens: int = 256
    temperature: float = 0.7
    stream: bool = True

    results_dir: str = "results"


def build_default_servers() -> Dict[str, ServerConfig]:
    return {
        "lmstudio": ServerConfig(
            name="LM Studio",
            base_url="http://192.168.3.14:5252",
            model="gemma-4-e4b-it",
        ),
        "ollama": ServerConfig(
            name="Ollama",
            base_url="http://192.168.3.14:11434",
            model="gemma4:4b",
        ),
        "vllm": ServerConfig(
            name="vLLM",
            base_url="http://localhost:8000",
            model="google/gemma-3-4b-it",
        ),
    }


PROMPTS = {
    "short": "Explique o que e machine learning em 2 frases.",
    "medium": (
        "Descreva em detalhes as principais diferencas entre machine learning "
        "supervisionado e nao supervisionado. Inclua exemplos de uso pratico "
        "para cada abordagem, explique quando cada um e mais adequado, e discuta "
        "as limitacoes de cada tecnica. Considere tambem o impacto no volume de "
        "dados necessarios e o custo computacional envolvido."
    ),
}

PROMPT_VARIATIONS = {
    "varied": ["short", "medium"],
}

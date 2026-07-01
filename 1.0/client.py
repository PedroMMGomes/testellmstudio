import json
import time
from dataclasses import dataclass

import aiohttp

from config import ServerConfig

DEFAULT_TIMEOUT = 120
DEFAULT_CONNECT_TIMEOUT = 30


@dataclass
class RequestResult:
    success: bool
    latency_ms: float = 0.0
    ttft_ms: float = 0.0
    tokens_output: int = 0
    tps: float = 0.0
    error: str = ""
    endpoint: str = ""
    server: str = ""


def _create_timeout(total: int = DEFAULT_TIMEOUT, connect: int = DEFAULT_CONNECT_TIMEOUT) -> aiohttp.ClientTimeout:
    return aiohttp.ClientTimeout(total=total, connect=connect)


async def check_models(session: aiohttp.ClientSession, server: ServerConfig) -> list[dict]:
    try:
        async with session.get(
            server.models_url,
            timeout=_create_timeout(total=15),
        ) as resp:
            if resp.status != 200:
                return []
            body = await resp.json()
            if "data" in body:
                return body["data"]
            return body if isinstance(body, list) else []
    except Exception:
        return []


async def send_chat_streaming(
    session: aiohttp.ClientSession,
    server: ServerConfig,
    prompt: str,
    max_tokens: int = 256,
    temperature: float = 0.7,
    timeout_total: int = DEFAULT_TIMEOUT,
) -> RequestResult:
    payload = {
        "model": server.model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
    }
    start = time.perf_counter()

    try:
        async with session.post(
            server.chat_url,
            json=payload,
            timeout=_create_timeout(total=timeout_total),
        ) as resp:
            if resp.status != 200:
                body = await resp.text()
                elapsed = (time.perf_counter() - start) * 1000
                return RequestResult(
                    success=False, latency_ms=elapsed,
                    error=f"HTTP {resp.status}: {body[:300]}",
                    endpoint="chat", server=server.name,
                )

            ttft_measured = False
            ttft_ms = 0.0
            tokens_output = 0

            async for line_bytes in resp.content:
                line = line_bytes.decode("utf-8", errors="replace").strip()
                if not line.startswith("data: "):
                    continue
                data_str = line[6:]
                if data_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_str)
                except json.JSONDecodeError:
                    continue

                delta = chunk.get("choices", [{}])[0].get("delta", {})
                content = delta.get("content", "")
                if content:
                    if not ttft_measured:
                        ttft_ms = (time.perf_counter() - start) * 1000
                        ttft_measured = True
                    tokens_output += 1

            elapsed_ms = (time.perf_counter() - start) * 1000
            if not ttft_measured:
                ttft_ms = elapsed_ms
            tps = (tokens_output / (elapsed_ms / 1000)) if elapsed_ms > 0 else 0.0

            return RequestResult(
                success=True, latency_ms=elapsed_ms,
                ttft_ms=ttft_ms, tokens_output=tokens_output,
                tps=tps, endpoint="chat", server=server.name,
            )

    except Exception as exc:
        elapsed = (time.perf_counter() - start) * 1000
        return RequestResult(
            success=False, latency_ms=elapsed, error=str(exc),
            endpoint="chat", server=server.name,
        )


async def send_completions(
    session: aiohttp.ClientSession,
    server: ServerConfig,
    prompt: str,
    max_tokens: int = 256,
    temperature: float = 0.7,
    timeout_total: int = DEFAULT_TIMEOUT,
) -> RequestResult:
    payload = {
        "model": server.model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
    }
    start = time.perf_counter()

    try:
        async with session.post(
            server.completions_url,
            json=payload,
            timeout=_create_timeout(total=timeout_total),
        ) as resp:
            elapsed_ms = (time.perf_counter() - start) * 1000
            if resp.status != 200:
                body = await resp.text()
                return RequestResult(
                    success=False, latency_ms=elapsed_ms,
                    error=f"HTTP {resp.status}: {body[:300]}",
                    endpoint="completions", server=server.name,
                )
            body = await resp.json()
            choices = body.get("choices", [])
            content = choices[0].get("text", "") if choices else ""
            tokens_output = len(content.split()) if content else 0
            tps = (tokens_output / (elapsed_ms / 1000)) if elapsed_ms > 0 else 0.0
            return RequestResult(
                success=True, latency_ms=elapsed_ms,
                ttft_ms=0.0, tokens_output=tokens_output,
                tps=tps, endpoint="completions", server=server.name,
            )
    except Exception as exc:
        elapsed = (time.perf_counter() - start) * 1000
        return RequestResult(
            success=False, latency_ms=elapsed, error=str(exc),
            endpoint="completions", server=server.name,
        )


async def send_embeddings(
    session: aiohttp.ClientSession,
    server: ServerConfig,
    text: str,
    timeout_total: int = DEFAULT_TIMEOUT,
) -> RequestResult:
    payload = {
        "model": server.model,
        "input": text,
    }
    start = time.perf_counter()

    try:
        async with session.post(
            server.embeddings_url,
            json=payload,
            timeout=_create_timeout(total=timeout_total),
        ) as resp:
            elapsed_ms = (time.perf_counter() - start) * 1000
            if resp.status != 200:
                body = await resp.text()
                return RequestResult(
                    success=False, latency_ms=elapsed_ms,
                    error=f"HTTP {resp.status}: {body[:300]}",
                    endpoint="embeddings", server=server.name,
                )
            return RequestResult(
                success=True, latency_ms=elapsed_ms,
                endpoint="embeddings", server=server.name,
            )
    except Exception as exc:
        elapsed = (time.perf_counter() - start) * 1000
        return RequestResult(
            success=False, latency_ms=elapsed, error=str(exc),
            endpoint="embeddings", server=server.name,
        )

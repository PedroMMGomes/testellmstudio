<p align="center">
  <img src="docs/readme-hero.png" alt="testellmstudio — benchmark de servidores LLM locais" width="100%">
</p>

<h1 align="center">⚡ testellmstudio</h1>
<p align="center"><strong>Benchmark de servidores LLM locais — latência, concorrência e stress.</strong></p>

<p align="center">
  <img alt="status" src="https://img.shields.io/badge/status-pronto-22D3EE?style=flat-square">
  <img alt="stack" src="https://img.shields.io/badge/stack-Python-3776AB?logo=python&logoColor=white&style=flat-square">
  <img alt="alvos" src="https://img.shields.io/badge/servidores-LM%20Studio%20%7C%20Ollama%20%7C%20vLLM-0E7490?style=flat-square">
  <img alt="modo" src="https://img.shields.io/badge/modos-latência%20%7C%20concorrência%20%7C%20stress-F59E0B?style=flat-square">
  <img alt="idioma" src="https://img.shields.io/badge/idioma-PT--BR-0B1E2D?style=flat-square">
</p>

---

## 🎯 O que é

Suite de benchmark para **servidores LLM locais** (LM Studio, Ollama, vLLM). Mede onde
seu servidor **realmente quebra** antes de colocar em produção:

- **Latência** — tempo de resposta por requisição.
- **Concorrência** — comportamento sob níveis crescentes de requisições paralelas (1·2·4·8…).
- **Stress** — sobe a carga até o servidor cair (descobre o teto real).
- **Compare** — comparação lado a lado entre servidores (ex.: LM Studio vs Ollama).

> Tese: **LLMs locais não quebram em 1 requisição — quebram em concorrência.** Este tool
> revela o limite de verdade.

## 🚀 Como usar

```bash
cd 1.0
pip install -r requirements.txt

# Teste completo (latência + concorrência + stress)
python main.py --mode full --servers lmstudio

# Comparar LM Studio vs Ollama
python main.py --mode compare

# Apenas latência (rápido)
python main.py --mode latency --servers lmstudio

# Concorrência com níveis customizados
python main.py --mode concurrency --servers lmstudio --concurrency-levels 1 2 4 8

# Endpoints individuais
python main.py --mode endpoints --servers lmstudio --endpoints chat completions embeddings

# Stress test até o servidor quebrar
python main.py --mode stress --servers lmstudio
```

Configure os endpoints/modelos no `.env` (use `.env.example` como base se houver) e em `config.py`.

## 🗂️ Estrutura

```
testellmstudio/
  1.0/                    # versão principal (com Docker)
    main.py               # CLI: --mode {full|latency|concurrency|stress|compare|endpoints}
    runners.py            # execução dos testes (assíncrono, aiohttp)
    metrics.py            # coleta/estatística (numpy)
    reporters.py          # relatório final (rich)
    client.py             # cliente HTTP dos servidores LLM
    config.py             # prompts, servers, config de benchmark
    docker_manager.py     # orquestração de containers
    docker-compose.yml
    requirements.txt
  1.0 - Copy/             # snapshot anterior (referência)
```

## 🧪 Dependências

`aiohttp>=3.9` · `numpy>=1.26` · `rich>=13` · Python ≥ 3.10

## 🔒 Segurança

- `.env` **nunca** é commitado (`.gitignore`).
- Saídas (`results/`, `resultados/`) ficam de fora do git.

---

<sub>Capa gerada com OpenAI <code>gpt-image-2</code> (score 8 · clutter 3 · texto PT-BR correto).</sub>

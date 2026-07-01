# Teste completo (latencia + concorrencia + stress)
python main.py --mode full --servers lmstudio

# Comparar LM Studio vs Ollama
python main.py --mode compare

# Apenas latencia (rapido)
python main.py --mode latency --servers lmstudio

# Apenas concorrencia com niveis customizados
python main.py --mode concurrency --servers lmstudio --concurrency-levels 1 2 4 8

# Testar endpoints individuais
python main.py --mode endpoints --servers lmstudio --endpoints chat completions embeddings

# Stress test ate o servidor quebrar
python main.py --mode stress --servers lmstudio
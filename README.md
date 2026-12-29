# OmniRec-Agent

A shopping assistant with hybrid retrieval, learned ranking and a simulated sponsored auction.

**[第一周实验报告与复现步骤](eval/reports/week1/README.md)** · [Ranking results](eval/reports/week1/ablation.json) · [Agent regression](eval/reports/week1/simulator_after.json)

- Both routing paths extract hard constraints before serving. LangGraph handles the slow path. The default English rule mode makes no LLM calls. Conversation slots are local to one process and expire after 30 minutes.
- BM25, exact Faiss inner-product search, item neighbors and optional sponsored candidates share a weighted RRF pool. Missing lexical and dense features are filled before scoring. ONNX Runtime runs LambdaRank and DIN/MMoE with an ESMM-style objective.
- ESCI supplies query relevance. Profiles, interactions, inventory, prices and advertising variables are simulated. The simulator measures template regression, with no real conversion or revenue data.
- The service uses caching, singleflight, circuit breakers and filtered fallback. Empty intersections are returned explicitly. Configured latency budgets are targets.
- Historical reports outside the week1 folder may use the old protocol. Compare only runs with the same data, candidates, labels and metric definitions.

## Quickstart (Isolated `uv` Virtual Environment)

```powershell
# Run from the project root in a fresh checkout. Steps 2 and 3 replace the default data and models.

# 1. Install dependencies in isolated .venv
uv sync --python 3.12 --inexact
# For BGE, additionally install the optional encoder dependency in this environment
# uv pip install sentence-transformers==6.3.0

# 2. Build dataset (use --mode esci for real Amazon ESCI from HuggingFace, or --mode synthetic for offline smoke)
$env:PYTHONPATH = 'src;.'
.\.venv\Scripts\python.exe offline\data_pipeline.py --mode synthetic --num-products 2400 --max-queries 360
# Real Amazon ESCI dataset (requires internet access to HuggingFace):
# .\.venv\Scripts\python.exe offline\data_pipeline.py --mode esci --max-queries 4000

# 3. Build indices & train/export ONNX models
.\.venv\Scripts\python.exe offline\build_indices.py
.\.venv\Scripts\python.exe offline\train_lgbm_ranker.py
.\.venv\Scripts\python.exe offline\train_multitask_din.py --epochs 10

# 4. Run full automated tests
.\.venv\Scripts\pytest.exe -v

# 5. Run 4-dimensional quantitative benchmarks
.\.venv\Scripts\python.exe eval\offline_ablation.py --max-queries 72
.\.venv\Scripts\python.exe eval\user_simulator.py --scenarios 50
.\.venv\Scripts\python.exe eval\chaos_benchmark.py
.\.venv\Scripts\python.exe eval\concurrency_benchmark.py --requests 300
```

## Launch Live Server, Streamlit UI & Locust Load Test

```powershell
# Terminal 1: FastAPI Serving Engine
$env:PYTHONPATH = 'src;.'
# For the retrained local models, set this before launch
# $env:OMNIREC_DATA_DIR = 'data/week1'
.\.venv\Scripts\uvicorn.exe omnirec.main:app --host 127.0.0.1 --port 8000

# Terminal 2: Streamlit Interactive Demo & Chaos Lab
.\.venv\Scripts\streamlit.exe run ui\dashboard.py

# Terminal 3 (Optional): Locust Distributed Load Test
.\.venv\Scripts\locust.exe -f eval\locustfile.py --headless -u 100 -r 20 -t 60s --host http://127.0.0.1:8000

# Optional Production-Mirror Infrastructure (Redis + Qdrant + Prometheus + Grafana)
docker compose up -d
```

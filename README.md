# OmniRec-Agent

**Industrial Fast-Slow Lane E-Commerce Search, Ads, Recommendation & Agentic Shopping System**

OmniRec-Agent is a standalone, production-shaped **Agent + Search/Ads/Recommendation (搜广推)** system built with FastAPI, LangGraph, LightGBM, PyTorch (DIN + MMoE + ESMM), ONNX Runtime, Faiss, Rank-BM25, Prometheus, and Streamlit.

## Architecture Highlights

- **Fast-Slow Lane Separation (`src/omnirec/agent/router.py`)**: Complexity router sends head/explicit queries straight to the Fast Lane, and complex multi-constraint/comparison/multi-turn queries to the Slow Lane LangGraph agent with strict SLA budgets and automatic `L1` fallback.
- **x-algorithm Home-Mixer Fast Lane (`src/omnirec/engine/mixer.py`)**: `Query/User Hydration -> Parallel 4-Channel Recall (BM25 + Faiss Dense ANN + Item-CF I2I + Ads) with RRF Fusion -> Hard Filters -> Unified FG Feature Extraction -> ONNX Batch Scoring -> Commercial Ad eCPM/GSP Mixing + Vectorized MMR Diversity -> Side-Effects`.
- **Unified Offline-Online Feature Spec (`configs/feature_spec.yaml`)**: Bit-for-bit identical 18 dense + 5-step sequence feature assembly verified to `< 1e-6` skew (`tests/test_feature_consistency.py`).
- **Dual ONNX Runtime Models**:
  - `LightGBM LambdaRank` (ESCI relevance, `0.023 ms` avg CPU batch-100 inference).
  - `PyTorch DIN + MMoE + ESMM` (`pCTR` & `pCVR` without Sample Selection Bias, `0.766 ms` avg CPU batch-100 inference).
- **High Availability & 4-Level Degradation**: L1 `TTLCache` + L2 Redis/Memory + **Singleflight** anti-breakdown + Jitter TTL + Sliding-Window Circuit Breakers + Bulkheads + **`L0 -> L1 -> L2 -> L3`** static hot-pool fallback (verified **0% 5xx** under 4 chaos outage scenarios).
- **Grounded SKU Guardrail & Real-Time Feedback Closure**: Blocks hallucinated SKU IDs (`src/omnirec/agent/grounding.py`) and writes clicks/dislikes/cart/Agent preferences directly back to `OnlineFeatureStore`.

## Quickstart (Isolated `uv` Virtual Environment)

```powershell
Set-Location 'd:\learn\研二\agentic rl\AgentChat-项目学习与优化\OmniRec-Agent'

# 1. Install dependencies in isolated .venv
uv sync --python 3.12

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
.\.venv\Scripts\uvicorn.exe omnirec.main:app --host 127.0.0.1 --port 8000

# Terminal 2: Streamlit Interactive Demo & Chaos Lab
.\.venv\Scripts\streamlit.exe run ui\dashboard.py

# Terminal 3 (Optional): Locust Distributed Load Test
.\.venv\Scripts\locust.exe -f eval\locustfile.py --headless -u 100 -r 20 -t 60s --host http://127.0.0.1:8000

# Optional Production-Mirror Infrastructure (Redis + Qdrant + Prometheus + Grafana)
docker compose up -d
```

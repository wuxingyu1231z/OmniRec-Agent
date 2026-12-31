# OmniRec-Agent

**一个支持多轮对话的电商搜索与推荐系统。** 用户可以先搜无线耳机，再追加预算、排除颜色或更换品类。系统把对话中的条件带入商品检索，按相关性和用户偏好排序，再从商品目录中读取价格、评分和商品编号生成回答。

[快速开始](#快速开始) · [多轮示例](#多轮示例) · [实验结果](#实验结果) · [第一周报告](eval/reports/week1/README.md) · [第二周报告](eval/reports/week2/README.md)

## 从一次搜索到多轮导购

默认使用英语规则解析，无需大模型 API 密钥。简单查询直接检索，复杂请求进入 LangGraph 工作流。两条路径共享约束解析和排序服务，用户只修改预算时也能保留上一轮的商品主体。

```mermaid
flowchart TD
    A[用户请求与会话状态] --> B{解析约束与路由}
    B -->|信息不足或条件冲突| C[向用户澄清]
    B -->|快路径| D[检索服务]
    B -->|慢路径| E[LangGraph 意图提取与查询改写]
    E --> D
    D --> F[BM25 · 向量检索 · 物品近邻 · 可选广告召回]
    F --> G[加权 RRF 融合与特征补全]
    G --> H{硬约束过滤}
    H -->|无合规候选| I[说明无结果并询问是否放宽条件]
    H -->|有合规候选| J[ONNX 批量精排]
    J --> K[可选 MMR 重排与广告竞价]
    J -->|超时或熔断| M[HL v3 白盒兜底精排]
    M --> K
    K --> L[校验商品编号并从目录生成回答]
```

| 模块 | 实现与设计取舍 |
| --- | --- |
| [对话与会话](src/omnirec/agent/graph.py) | 按用户和会话隔离状态，支持修改预算、撤销排除条件和切换品类。默认 30 分钟过期，状态保存在单个服务进程内。 |
| [多路召回](src/omnirec/engine/recall.py) | 结合词法、语义和物品近邻信号。向量检索使用 Faiss `IndexFlatIP` 做精确内积搜索，保留每个候选的召回来源。 |
| [特征与精排](src/omnirec/engine/scorer.py) | 训练和服务共享 [18 个数值特征与 5 步行为序列](configs/feature_spec.yaml)。LambdaRank 预测相关性，DIN + MMoE 以 ESMM 式目标联合学习点击与转化。 |
| [混排与降级](src/omnirec/engine/mixer.py) | 可独立开关 MMR 多样性重排和模拟广告竞价。依赖异常时可回退到轻量打分或热门候选，仍执行硬过滤。 |
| [回答校验](src/omnirec/agent/grounding.py) | 从候选集中核对商品编号，由服务端填入目录价格和评分，避免直接展示模型生成的数值。 |

## 实验结果

### 第二周 · 白盒精排能否承担降级流量？

在 Amazon ESCI 上重新抽取 625 条查询，排除前两轮用过的查询。对 61,143 件商品执行多路召回和过滤，在固定的 93,684 个候选上比较排序效果。两周的查询和商品库不同，指标只在各自表内比较。

| 精排方案 | NDCG@10 ↑ | MRR@10 ↑ | 仅看池内已标注商品的 NDCG@10 ↑ |
| --- | ---: | ---: | ---: |
| 旧线性兜底（融合后） | 0.48797 | 0.73346 | 0.79732 |
| ONNX 主链路（融合后） | 0.51369 | 0.74666 | 0.80621 |
| HL v3 兜底（融合后） | **0.53605** | **0.77141** | **0.81277** |

[HL v3](src/omnirec/engine/heuristic_ranker.py) 结合候选池内的词频、短语、型号、品牌和配件匹配等信号。调用实际兜底打分函数后，相比旧版 NDCG@10 绝对提升 **0.04808**，配对 Bootstrap 95% 区间为 [+0.03779, +0.05848]。优化配件词匹配后，测试集 93,684 个分数与冻结版逐项一致，白盒打分 P95 从 3.11 ms 降到 2.49 ms。

同时验证了困难负样本挖掘、BGE 查询塔微调和 Cross-Encoder 重排。单用最难负样本降低了召回率，混合方案在测试集有收益但验证集未胜出，交叉编码器融合的增益也未达显著。当前保留原版 BGE 和 ONNX 主链路，HL v3 继续兜底。详见[消融实验、延迟与复现步骤](eval/reports/week2/README.md)。

### 第一周 · 召回通道未命中，意味着匹配分数为零吗？

旧版只给进入 BM25 前 K 名的商品写入词法分数。部分商品由向量通道召回，虽然与查询存在词法匹配，精排拿到的 BM25 分数却是 0。实际检查 93,648 个查询与商品对后，发现其中 **24,674 对（26.35%）** 存在这一偏差。

修复后，系统在候选合并时批量补算缺失分数，保留原有召回来源。下表在同一批候选上逐步增加改动，关闭广告和 MMR。

| 精排方案 | NDCG@10 ↑ | MRR@10 ↑ |
| --- | ---: | ---: |
| 原模型与原特征 | 0.51929 | 0.74435 |
| 补全 BM25 分数 | 0.52542 | 0.75061 |
| 再统一训练与服务的默认预算 | 0.52558 | 0.74977 |
| 再换用重新训练的模型 | **0.52573** | **0.75305** |

在 60,610 件商品的 Amazon ESCI 抽样库和 625 条独立测试查询上，**NDCG@10 相对提升 1.24%**。按查询配对重采样 5,000 次，绝对差的 95% 置信区间为 [+0.00124, +0.01194]。主要收益来自补全 BM25 分数，单独重训的增益仍不确定。

- **召回**　以精确匹配和替代品为正例，BM25、BGE、加权 RRF 的 Recall@50 分别为 0.5728、0.6485、0.6751。
- **多目标排序**　仅融合相关性信号时，NDCG@10 为 0.53906。加入模拟点击和转化分数后降至 0.52573，说明当前权重在搜索相关性上仍有优化空间。
- **对话回归**　在另一组 65 条用于诊断的复杂查询上，自动路由的 NDCG@10 从 0.47743 提升到 0.50913。该组查询参与过调试，结果不能单独归因于大模型。

ESCI 提供商品文本、查询和相关性标签。用户行为、价格、库存、评分和广告出价由程序模拟。全库检索评测采用 E/S/C/I 增益 7/3/1/0，未标注商品按 0 计，优化后前 10 名的标注覆盖率为 57.97%。这些结果只反映当前离线实验，无法推断真实转化率或收入。

[数据切分](eval/reports/week1/splits.json) · [指标与置信区间](eval/reports/week1/ablation.json) · [逐查询记录](eval/reports/week1/ablation.jsonl) · [对话回放](eval/reports/week1/replay_after.json)

## 快速开始

使用 **Python 3.12、uv 和 PowerShell**。仓库不包含数据集、向量索引和模型权重。下面的示例在 `data/demo` 下生成 360 件合成商品，使用 TF-IDF + SVD 编码，安装依赖后无需下载 BGE 或配置 Redis。重复执行会更新演示目录中的文件，原有 `data/processed` 和 `data/week1` 保持不变。

### 1. 准备环境

已有本地仓库时，直接进入项目根目录执行 `uv sync` 即可。

```powershell
git clone https://github.com/wuxingyu1231z/OmniRec-Agent.git
Set-Location OmniRec-Agent
uv sync --python 3.12 --inexact
```

### 2. 构建演示数据、索引和模型

```powershell
$env:PYTHONPATH = 'src;.'
$env:OMNIREC_LLM_MODE = 'rule'
$env:OMNIREC_DATA_DIR = 'data/demo'
$py = '.\.venv\Scripts\python.exe'

& $py -c "from pathlib import Path; from offline.data_pipeline import run_pipeline; run_pipeline(mode='synthetic', output_dir=Path('data/demo/processed'), num_products=360, max_queries=120, seed=7)"
& $py offline/build_indices.py --data-dir data/demo --encoder svd
& $py offline/train_lgbm_ranker.py --data-dir data/demo
& $py offline/train_multitask_din.py --data-dir data/demo --epochs 2
```

### 3. 启动服务

在同一个终端启动 FastAPI，打开 [接口文档](http://127.0.0.1:8000/docs) 或 [就绪检查](http://127.0.0.1:8000/ready)。新开终端时需重新设置上面的环境变量。

```powershell
& $py -m uvicorn omnirec.main:app --host 127.0.0.1 --port 8000
```

如需可视化操作，在另一个终端进入项目根目录，启动 [Streamlit 控制台](http://localhost:8501)。可以查看商品来源、排序分数、降级原因和实验报告。

```powershell
.\.venv\Scripts\python.exe -m streamlit run ui/dashboard.py
```

## 多轮示例

在服务运行时，在另一个 PowerShell 终端执行以下请求。每次调用沿用同一个用户和会话，只改变本轮消息。

```powershell
$uri = 'http://127.0.0.1:8000/v1/agent/shop'
foreach ($message in 'wireless headphones', 'under $125 please', 'not black', 'under $20 please') {
    $body = @{
        user_id = 'demo'
        session_id = 'shop-1'
        message = $message
        enable_ads = $false
    } | ConvertTo-Json
    $result = Invoke-RestMethod -Method Post -Uri $uri -ContentType 'application/json' -Body $body
    $result | Select-Object lane, fallback_level, reply
    $result.items | Format-Table title, price, color
}
```

| 本轮输入 | 在演示数据上可以观察到的行为 |
| --- | --- |
| `wireless headphones` | 走快路径，记录搜索主体 |
| `under $125 please` | 保留耳机查询，所有结果价格不超过 125 美元 |
| `not black` | 延续预算并排除黑色 |
| `under $20 please` | 合规候选为空，提示调整条件，不补入超预算商品 |

## 测试与评测

以下命令在项目根目录执行。自动化测试自行创建临时数据，后续评测使用快速开始生成的演示目录，输出文件也写在该目录下。

```powershell
$env:PYTHONPATH = 'src;.'
$env:OMNIREC_LLM_MODE = 'rule'
$env:OMNIREC_REDIS_URL = ''
$py = '.\.venv\Scripts\python.exe'

& $py -m pytest -q
& $py eval/offline_ablation.py --data-dir data/demo --output data/demo/ablation.json
& $py eval/user_simulator.py --data-dir data/demo --scenarios 50 --output data/demo/simulator.json
& $py eval/chaos_benchmark.py --data-dir data/demo --output data/demo/chaos.json
& $py eval/concurrency_benchmark.py --data-dir data/demo --requests 300 --output data/demo/concurrency.json
```

- **排序实验**　演示数据用于验证流程。复查上表的 ESCI + BGE 对照需要原始数据快照及新旧模型，详见[数据准备与复现步骤](eval/reports/week1/README.md#3-复现和运行)。`eval/reports/week1/` 以外的历史报告可能沿用旧评测口径。
- **对话回归**　[用户模拟器](eval/user_simulator.py)循环使用 6 个双轮模板，检查预算、颜色、类目和商品主体。50 个会话的通过率只衡量这些用例。
- **可靠性测试**　[故障注入](eval/chaos_benchmark.py)覆盖模型、向量检索和存储异常。[并发测试](eval/concurrency_benchmark.py)使用进程内 ASGI 请求。测试已启动的 HTTP 服务时，可使用 [Locust 脚本](eval/locustfile.py)。

## 服务与配置

| 接口 | 用途 |
| --- | --- |
| `POST /v1/agent/shop` | 多轮导购，支持 `force_lane` 取值 `auto`、`fast` 或 `agent` |
| `POST /v1/agent/shop/stream` | 通过 SSE 依次发送路由、商品卡片、回答片段和结束事件 |
| `POST /v1/recsys/serve` | 直接检索或获取个性化推荐，可设置 `enable_ads` 和 `enable_mmr` |
| `POST /v1/events/feedback` | 写入点击、加购、购买或不喜欢等反馈 |
| `GET /health`、`GET /ready`、`GET /metrics` | 检查服务健康、数据加载状态和 Prometheus 指标 |

[默认配置](configs/app.yaml)可通过[环境变量](src/omnirec/settings.py)覆盖。服务启动时读取配置，训练和评测脚本使用各自的 `--data-dir` 参数。

| 配置项 | 说明 |
| --- | --- |
| `OMNIREC_DATA_DIR` | 包含 `processed/`、`indices/`、`models/` 的目录。默认 `data`，快速开始使用 `data/demo` |
| `OMNIREC_LLM_MODE` | 默认 `rule`。可设为 `openai`，通过环境变量提供 `OPENAI_API_KEY`，按需指定 `OPENAI_BASE_URL` 和 `OMNIREC_LLM_MODEL` |
| `OMNIREC_REDIS_URL` | 留空使用内存缓存。启用 Redis 后，会话槽位仍保存在当前进程中 |

本地演示默认启用故障注入接口。对外部署前请在 `configs/app.yaml` 中关闭 `app.enable_chaos_api` 并配置访问控制。可选的 Redis、Prometheus 和 Grafana 服务见 [Docker Compose 配置](docker-compose.yml)。

## 许可证

[MIT License](LICENSE)

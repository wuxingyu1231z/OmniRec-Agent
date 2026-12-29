# 第一周实验报告 · 评测、特征和对话约束

**在 625 条新查询上，固定候选池的精排 NDCG@10 从 0.51929 提高到 0.52573，相对提升 1.24%。** 最大的可定位收益来自补全词法特征。单独重训带来的变化很小，置信区间跨零。Agent 的五个已知失败用例都已修复。

## 1. 搜索排序

[数据切分](splits.json) · [指标汇总](ablation.json) · [逐查询结果和候选顺序摘要](ablation.jsonl) · [模型与输入文件校验值](artifacts.json)

基线提交为 `4732d97`，保留原有 48,957 件商品和旧模型。新样本来自本地 ESCI US small 官方 test 分区，排除旧训练集和旧测试集的查询 ID 及忽略大小写、合并空格后的相同查询。按 ID 排序后使用种子 20261229 抽取 625 条，包含 12,708 对标注。补入对应商品后，两组评测共享同一份 60,610 件商品的语料与索引。这是抽样子库，不能外推到完整 Amazon 商品库。

LightGBM 从原训练集按 query_id 划出 375 条作为验证，以其余 1,500 条训练，基于验证 NDCG@10 早停。选出 35 轮后，用全部 1,875 条训练查询重新拟合。DIN/MMoE 使用原训练样本重训 10 轮。早停、调参均不使用新测试标签。今后若据此改模型，应另留最终验收集。

每条查询按当前服务的相同配置执行 BM25、BGE、I2I 和 RRF，过滤后最多留 150 件。共 93,648 个查询商品对，575 条查询中的 24,674 对（26.35%）有正 BM25 分但未入词法 Top K。对照组在同一个候选池上重放旧模型输入，关闭广告和 MMR，不比较不同历史报告的绝对分数。

| 单一改动依次累加 | NDCG@10 | MRR@10 | 相对上一行的 NDCG 绝对差 | 95% 配对区间 |
| --- | ---: | ---: | ---: | --- |
| 旧模型，未命中词法通道记 0，默认预算为均价 × 1.25 | 0.51929 | 0.74435 | — | — |
| 恢复缺失的 BM25 分 | 0.52542 | 0.75061 | +0.00613 | [+0.00182, +0.01070] |
| 默认预算与训练对齐，均价 × 1.35 后按分取整 | 0.52558 | 0.74977 | +0.00017 | [−0.00065, +0.00103] |
| 换用重训后的两个 ONNX 模型 | 0.52573 | 0.75305 | +0.00015 | [−0.00327, +0.00364] |

整体绝对差 +0.00644，按查询配对 bootstrap 5,000 次，种子 42，95% 区间 [+0.00124, +0.01194]。231 条提升，232 条下降，162 条持平。平均涨幅来自改善幅度大于退步幅度。数据脚本划定的 153 条复杂查询从 0.46009 到 0.47574。此处是精排对照，未调用 Agent。

**指标边界**

- 相关性采用项目自定义 E/S/C/I 增益 7/3/1/0。全库未标注记 0，Top 10 标注覆盖率由 57.58% 到 57.97%。未标注不一定无关，不能将本表与官方给定候选评测直接比较。
- Recall@50 只计算每路真实去重列表，以 E/S 为正例。BM25 为 0.5728，BGE 为 0.6485，RRF 为 0.6751。排序和对话不再拼接或复用召回值。
- 固定自然召回池的 2×2 对照中，无广告无 MMR 为 0.52573，仅 MMR 为 0.52044，仅广告竞价为 0.46029，两者同时开启为 0.45651。此处未加入额外广告召回，竞价与消费均为模拟。
- 同池仅相关性融合达到 0.53906，高于加入模拟 CTR/CVR 后的 0.52573。没有利用测试结果回调融合权重。广告和模拟目标的负面影响仍然存在。
- [给定标注候选的测试结果](lgbm_metrics.json)中 BGE 为 0.80593，LambdaRank 单模型为 0.79847。与从全库召回再排序的任务分开解读。
- [行为模型](din_mmoe_metrics.json)使用模拟点击与购买。全部标注对采用真实检索分数，CTR AUC 为 0.58015。按用户计算 AUC 后按样本数加权，GAUC 为 0.57309，259 名用户均具备两类标签。此处无线上业务收益结论。

## 2. Agent 约束与会话

为单独比较代码变化，两组都使用旧 48,957 件商品及原 ONNX 权重。通过 PYTHONPATH 分别加载归档提交和当前工作区的服务代码。采用自动路由、英语规则模式、关闭广告、开启 MMR。未调用外部 LLM，无法据此评估真实模型的幻觉率。

| 已知失败场景 | 修复前 | 修复后 |
| --- | --- | --- |
| `headphones under $20` | 6 件全部超预算 | 候选中无合规项，明确提示用户调整条件 |
| 先搜 `wireless headphones`，再说 `under $25 please` | 主体丢失，6 件中有 5 件超预算 | 保留耳机主体，返回 1 件，目录价 24.61 美元 |
| 两位用户都用默认会话 | B 继承 A 的 70 美元上限和排除黑色 | 两项均未继承 |
| 硬过滤指定不存在的品牌 | 补回 10 件错品牌商品 | 返回空结果 |
| 真实编号搭配 99,999 美元虚构价格 | 保留虚构价格 | 服务器从目录重新渲染价格 |

- 快慢路径复用约束解析，支持预算更新、撤销、颜色放宽、品类切换和冲突追问。正常、降级和负缓存路径均不允许靠热门商品突破显式过滤。
- 会话和幂等缓存按用户与会话隔离，使用有界 TTL 缓存及同会话串行执行。LangGraph 不再另外保存一份无界状态。匿名用户未指定会话时生成新 ID，后续应带回服务返回的 ID。状态驻留在当前进程，重启或跨 worker 需要额外持久化方案。
- 回答生成仅采纳候选编号，目录提供名称、价格、评分等事实。校验结果表示最终渲染内容，不代表模型原始文本可信。

### 两组互补验证

[模板回放前](simulator_before.json) · [模板回放后](simulator_after.json)

50 个双轮会话覆盖 6 个循环模板。第一轮模拟点击首项，第二轮必须非空、所有商品满足预算及排除颜色、全部类目正确，且前三件至少一个标题匹配目标商品类型。通过数从 23/50 到 50/50，商品级预算与颜色合规率从 95.56% 到 100%。这些是已参与调试的回归模板，标题正则无法全面核实细粒度属性，不能当作用户购买率或未见任务上的泛化成绩。

[复杂查询原版](replay_before.json) · [中间回归](replay_intermediate.json) · [最终版本](replay_after.json)

额外对原 ESCI 报告前 200 条中的 65 条复杂查询执行完整 shop 接口，54 条走快路，11 条走慢路。第一版把商品标题中的普通词误识别成强制品牌，例如 `smart lock pro` 中的 smart 和 pro，导致空结果增加到 5 条。修正后只有明确限定的品牌才触发硬过滤，普通品牌词仍参与检索。最终空结果恢复到 0 条，NDCG@10 从 0.47743 到 0.50913，MRR@10 从 0.72722 到 0.76120。21 条 NDCG 提升、11 条下降、33 条持平。此切片用于定位和修复回归，只作诊断，不能当作独立验收。它同时包含解析与排序输入变化，不能将收益全部归因于 Agent。

**验证**。23 项测试通过。[故障注入](chaos.json)覆盖 LLM、向量召回、推理超时和多依赖故障，57 次运行时请求均无未处理异常或断言失败。

## 3. 复现和运行

在项目根目录的 PowerShell 中运行。原有 `data` 和旧模型未覆盖，训练产物、扩展语料及索引保存在 `data/week1`。首次准备需要原来 2,500 条 ESCI 查询的 processed 目录、对应原始 Hugging Face 快照、本地 BGE 权重及 sentence-transformers（本次 6.3.0）。旧模型来自基线运行的原始产物，不是 Git 内置权重。[校验值](artifacts.json)可用来检查本地文件。不要在这个目录重新运行 README 的合成数据初始化。

```powershell
$env:PYTHONPATH = 'src;.'
$env:OMNIREC_LLM_MODE = 'rule'
$env:OMNIREC_REDIS_URL = ''
$env:HF_HUB_OFFLINE = '1'
$py = '.\.venv\Scripts\python.exe'
$out = 'data/week1'
$report = 'eval/reports/week1'

# 本机已有数据时会跳过准备。需要重训时建议另设一个新的 $out
if (!(Test-Path "$out/processed")) {
    & $py offline/prepare_holdout.py --source data --target $out --size 625 --seed 20261229
    & $py offline/train_lgbm_ranker.py --data-dir $out
    & $py offline/train_multitask_din.py --data-dir $out --epochs 10
}

& $py -m pytest -q
& $py eval/offline_ablation.py --data-dir $out --old-models data/models --output "$report/ablation.json"
& $py eval/chaos_benchmark.py --data-dir $out --output "$report/chaos.json"

# 新评测脚本分别导入旧提交与工作区实现。两组均使用未覆盖的原 data 目录
if (!(Test-Path "$out/before/src")) {
    git archive --format=zip 4732d97 -o "$out/before.zip"
    Expand-Archive -LiteralPath "$out/before.zip" -DestinationPath "$out/before"
}
foreach ($version in 'before','after') {
    $env:PYTHONPATH = if ($version -eq 'before') { "$out/before/src;$out/before" } else { 'src;.' }
    & $py eval/user_simulator.py --scenarios 50 --data-dir data --output "$report/simulator_$version.json"
    & $py eval/agent_replay.py --data-dir data --output "$report/replay_$version.json"
}

# 如需运行重训后的服务
$env:OMNIREC_DATA_DIR = $out
& $py -m uvicorn omnirec.main:app --host 127.0.0.1 --port 8000
```

测试使用隔离的合成小数据集。离线排序使用放宽的超时，测的是排序质量。模拟器的时延来自单进程顺序请求，模型加载、机器负载、缓存和规则解析均会影响时延。故障注入脚本直接调用运行时，以未捕获异常及断言失败计错。上述实验无法证明生产 SLA 或外部 LLM 服务可用性。

# ResearchPilot

ResearchPilot 是一款支持逐条核对证据的论文研究工具。输入研究问题，它可以检索 arXiv 论文，从 PDF 中选取相关段落，对比方法和实验结果，并列出复现还缺哪些条件。你可以在 Web 工作台查看证据，也可以用命令行导出 Markdown 和 JSON。

[快速开始](#快速开始) · [分析真实论文](#分析真实论文) · [读懂核验结果](#读懂核验结果) · [单篇论文五问](#单篇论文五问) · [评估检索效果](#评估检索效果) · [开发与测试](#开发与测试)

## Web 界面预览

**STCNet 如何利用时空特征检测工业烟雾？** 这次 [Web 研究任务](#分析真实论文)复用了 [Cao 等人的 STCNet 论文](https://arxiv.org/abs/2011.04863v1) 的 arXiv 题录和缓存 PDF。BM25 从全文中选出 10 个相关段落，DeepSeek（`deepseek-chat`）在 Live 模式下结合摘要和段落分析论文、核对证据。

**报告通过自动核验。** 14 条结论中，11 条有原文支持，另 3 条因证据不足标为未知。研究结果页可以逐条查看证据出处和核验理由。

![研究结果页显示机器核验通过，第一条结论引用了 STCNet 论文的 p0001 段落](docs/screenshots/results.png)

<details>
<summary>展开查看工作台参数、论文原文和报告下载</summary>

**研究工作台** · 下图按本次任务记录还原了研究问题和检索参数。

![研究工作台按英文题名查找 STCNet，论文来源为 arXiv，模型模式为 Live，段落检索为 BM25](docs/screenshots/workbench.png)

**论文浏览** · 系统从 10 页 PDF 中解析出 164 个段落。第 10 条结论引用的 6.2% 提升可在下图的摘要末尾核对。本次选取的 10 个段落未包含对应的实验表格。

![论文浏览页展示 STCNet 的作者、全文解析状态和包含 6.2% 提升数据的摘要](docs/screenshots/papers.png)

**报告中心** · 本次任务的状态为 `report_ready`，证据返工次数为 0。可以直接预览报告，也可以下载 Markdown 和 JSON。

![报告中心展示 STCNet 研究报告、工作流状态及 Markdown 和 JSON 下载按钮](docs/screenshots/reports.png)

</details>

## 一条结论如何追溯到原文

以 [STCNet 的模型输入报告](reports/real_pilot_smoke_detection/q02-model-inputs.md) 为例。对于“时间分支用了什么输入？”，报告给出了两条可以分开核对的结论。

| 结论 | 引用的原文 | 自动核验发现 |
| --- | --- | --- |
| 时间分支输入堆叠的 RGB 残差帧 | PDF 第 3 页，方法部分，`p0049` | 这一段明确说明了输入形式 |
| 残差帧由相邻帧相减得到 | 同一段 `p0049` | 这段摘录没有说明相减过程，需要另找证据 |

两条结论都能定位到同一页，证据的支持程度却不同。报告会保留这类差异，方便你决定哪些内容可以引用，哪些需要回到论文核对。

**默认直接生成报告并自动核验。** 人工复核是可选的，只有给 `real-run` 加上 `--human-review` 才会额外生成待填模板。仓库中的 [STCNet 五问报告](reports/real_pilot_smoke_detection/real_validation_report.md) 是历史样例，其中的 `pending` 只描述当次运行。

## 快速开始

需要 Python 3.11 或更高版本。以下命令使用 Windows PowerShell，建议使用 Python 3.11 或 3.12。安装依赖需要联网，安装完成后可以离线试跑。

```powershell
git clone https://github.com/yangye404/ResearchPilot.git
Set-Location ResearchPilot
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
```

### 用命令行生成第一份报告

在仓库根目录执行以下命令。示例使用内置模拟论文和本地规则，无需 `.env`、API Key 或模型下载。

```powershell
python -m researchpilot research "视频烟雾检测有哪些方法，复现时需要哪些条件？" `
    --source mock --mode offline --retrieval keyword `
    --out .tmp/demo.md --json-out .tmp/demo.json
```

看到 `[OK] status=report_ready` 后，打开 `.tmp/demo.md` 阅读报告，或用 `.tmp/demo.json` 查看结构化结果和执行轨迹。模拟论文只供演示，不能用于学术引用。

### 在浏览器中使用

```powershell
python -m streamlit run streamlit_app.py --server.address 127.0.0.1
```

在「研究工作台」输入问题，选择 **Mock、Offline、Keyword**，点击「开始研究」。完成后，在「论文浏览」查看来源和全文解析状态，在「研究结果」查看逐条结论与证据，在「报告中心」下载文件。

每次任务保存在 `reports/web_tasks/<task_id>/`，其中包括 `metadata.json`、`report.md` 和 `result.json`。重新打开工作台后可以查看本地历史。

## 分析真实论文

**论文来源和模型模式可以独立选择。** `offline` 使用本地规则代替语言模型。选择 `arxiv` 仍会联网检索论文，向量检索首次使用时也可能下载模型。

| 想做什么 | 论文来源 `--source` | 模型模式 `--mode` | 需要准备 |
| --- | --- | --- | --- |
| 熟悉报告格式 | `mock` | `offline` | 安装项目即可 |
| 检查 arXiv 检索与 PDF 解析 | `arxiv` | `offline` | 能访问 arXiv，无需模型密钥 |
| 用模型分析真实论文 | `arxiv` | `live` | 能访问 arXiv，并配置模型服务 |

### 配置模型

仅在需要调用模型时配置。运行下面的命令可以保留已有的 `.env`。

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

打开 `.env`，按所用服务填写配置。默认使用 `deepseek`，填入 `RESEARCHPILOT_API_KEY` 即可使用预设。也可以选用 `openai`、`dashscope`、`ollama` 等预设，或通过 `openai-compatible` 指定兼容服务的 `RESEARCHPILOT_BASE_URL` 和 `RESEARCHPILOT_MODEL`。

同名系统环境变量优先于 `.env`。密钥只放在本机环境变量或 `.env` 中，Web 页面无需输入密钥。完整预设见 [config.py](src/researchpilot/config.py)，常用配置见 [.env.example](.env.example)。

```powershell
python -m researchpilot config       # 查看脱敏配置
python -m researchpilot health       # 检查模型服务和鉴权
python -m researchpilot probe-tools  # 可选，实测工具调用
```

`health` 在部分服务上会发送一次简短对话。`probe-tools` 和使用远程模型的 `live` 任务会向服务商发送请求，可能产生费用。研究请求可能包含问题、论文摘要和原文片段。

### 运行研究任务

在 Web 中选择 **arXiv、Live、自动获取并解析**，或在命令行执行以下示例。暂时没有模型服务时，可以把 `--mode live` 改为 `--mode offline` 检查数据获取流程。

```powershell
python -m researchpilot research "How do temporal features improve smoke detection in videos?" `
    --source arxiv --mode live --max-papers 3 --fulltext auto `
    --retrieval bm25 --top-k 10 --timeout 300 --show-trace `
    --out .tmp/smoke.md --json-out .tmp/smoke.json
```

`--max-papers` 限制论文数，`--top-k` 限制每篇论文交给分析环节的段落数。只看题录和摘要时使用 `--fulltext off`。用 `python -m researchpilot research --help` 查看模型调用预算、返工次数和超时参数。

### 选择段落检索策略

`--retrieval` 决定如何在已解析的 PDF 中找段落。模拟论文没有 PDF，要比较检索效果，请使用真实全文或下文的评估命令。

| 策略 | 排序方式 | 适用场景 |
| --- | --- | --- |
| `keyword`（默认） | 关键词匹配 | 快速查看命中段落，无需向量模型 |
| `bm25` | BM25L 词项匹配 | 已知英文术语、模型名或数据集名 |
| `vector` | BGE 编码与 FAISS 向量检索 | 问题和论文表达不同，含义相近 |
| `hybrid` | 用 RRF 融合 BM25 与向量排名 | 同时检索专有名词和语义相近的段落 |

默认向量模型 `BAAI/bge-small-en-v1.5` 面向英文。搜索英文论文时建议用英文提问。已有本地模型时，`research` 可用 `--embedding-model` 指定目录。PDF 默认缓存在 `data/pdf_cache/`，向量索引默认保存在 `data/index/`。

## 读懂核验结果

Web、Markdown 和 JSON 使用同一份结论与证据记录。阅读报告时，先看证据范围是摘要、全文片段还是两者混合，再查看每条结论的判定。JSON 按论文组织结果，以下字段均位于 `state.findings.papers[]` 下。

| 要核对的内容 | JSON 中的位置 | 如何理解 |
| --- | --- | --- |
| 结论依据 | `claims[].claim.status` | `supported` 表示分析时判为原文直接支持，`inferred` 表示推断，`unknown` 表示材料不足 |
| 核验结论 | `claims[].verification` | 查看 `verdict` 和 `reason`。若 `verification` 为 `null`，页面和报告显示「待核验」 |
| 原文位置 | `evidence[]` | 用结论的 `evidence_refs` 匹配 `anchor`，查看原文摘录、章节和 PDF 页码 |

`report_ready_with_issues` 表示已经生成报告，仍有核验问题。即使命令退出码为 0，也应查看具体判定。`needs_human_review` 提醒读者检查对应结论，不会阻止报告生成或自动创建复核模板。

自动核验会检查引用能否定位、摘录是否一致、数值能否在证据中找到。`live` 模式还会调用模型判断语义支持和冲突。阅读结果时请留意以下限制。

- PDF 解析依赖文本层，没有 OCR。复杂表格、公式和图片可能丢失信息，页码按 PDF 页面计数。
- 分析只使用选入的材料。若报告写着「未提供」，请先检查证据范围，再判断论文是否遗漏了该信息。
- 复现评估会整理代码、数据、训练流程、硬件等 12 个维度的信息和缺口。它不会下载并运行作者代码，也不会验证数据集访问权限。

## 单篇论文五问

已经知道论文的 arXiv ID 时，可以先保存论文和段落，再针对同一份材料逐问生成报告。内置问题覆盖[核心方法](reports/real_pilot_smoke_detection/q01-core-method.md)、[模型输入](reports/real_pilot_smoke_detection/q02-model-inputs.md)、[数据集与指标](reports/real_pilot_smoke_detection/q03-data-and-metrics.md)、[实验结果](reports/real_pilot_smoke_detection/q04-reported-results.md)和[复现缺口](reports/real_pilot_smoke_detection/q05-reproduction-gaps.md)。

```powershell
python -m researchpilot real-acquire --arxiv-id 2011.04863 `
    --dataset-dir eval_data/real/stcnet

python -m researchpilot real-run --dataset eval_data/real/stcnet `
    --mode offline --retrieval keyword --fulltext-paragraphs 12 `
    --out-dir .tmp/stcnet
```

第一步需要联网。第二步使用已保存的论文，默认用离线规则检查流程。需要模型分析时改用 `--mode live`，并为新一轮运行选择新的输出目录。`real-run` 支持 `keyword` 和 `bm25` 两种检索方式。

在 `.tmp/stcnet/` 中先打开 `real_validation_report.md` 查看汇总，再按问题编号查看 Markdown 和 JSON。`machine_verification.json` 保存自动核验结果，`run_manifest.json` 记录本次运行配置和数据集指纹。

默认人工复核状态为 `not_requested`。需要分发给同事复查时，给 `real-run` 增加 `--human-review`，输出目录会多一份 `human_review.pending.json`。

## 评估检索效果

研究任务和离线评估共用[文档快照](src/researchpilot/snapshots.py)与[段落排序逻辑](src/researchpilot/paragraph_retrieval.py)。比较策略时固定语料、查询、相关性标注和检索参数。查看逐问排名可以判断哪些相关段落进了前 K 名，哪些被排在后面。

**检查流程**可以直接用内置合成语料和 Hashing 向量，无需下载模型。结果仅供回归测试。

```powershell
python -m researchpilot.evaluation --embedding hashing `
    --out .tmp/retrieval.md --json-out .tmp/retrieval.json
```

**评估真实论文**需要先准备[相关性标注](eval_data/README.md)。`real-acquire` 生成的五个问题初始没有标注。只有含 `confirmed` 相关段落的问题参与计分，`candidate` 和未标注问题不会计入分母。生成研究报告不需要这些标注。

```powershell
python -m researchpilot.evaluation --dataset eval_data/real/stcnet --validate-only

python -m researchpilot.evaluation --dataset eval_data/real/stcnet `
    --embedding bge --index-dir data/index --top-k 5 --candidate-k 20 --rrf-k 60 `
    --out .tmp/evaluation.md --json-out .tmp/evaluation.json
```

一次评估会对比四种策略。指定 `--index-dir` 后，向量索引按快照和模型隔离。加 `--rebuild-index` 可重建当前索引。

| 指标 | 回答的问题 | 计算方式 |
| --- | --- | --- |
| Hit@K | 能找到证据吗？ | 前 K 名中至少命中一个相关段落的问题占比 |
| MRR | 第一条证据出现得够早吗？ | 首个相关段落排名的倒数取平均，未命中记 0 |
| Recall@K | 找全了吗？ | 每题前 K 名命中的相关段落数除以该题全部已确认相关段落数，再取平均 |

真实语料、PDF 与标注默认保存在本地，仓库只提供[数据格式](eval_data/README.md)和[准备步骤](eval_data/real/README.md)。分享报告或数据前请确认原文许可和再分发范围。

## 开发与测试

CLI、Web 和单篇验证通过 [application.py](src/researchpilot/application.py) 统一校验参数、组装依赖并处理任务超时与取消。下图展示 [LangGraph 工作流](src/researchpilot/graph/build.py) 取得论文后的主要路径。

```mermaid
flowchart LR
    A[选取证据段落] --> B[论文分析]
    A --> C[复现评估]
    B --> D[汇总结果]
    C --> D
    D --> E[自动核验]
    E --> F[生成报告]
    E -. 按需返工 .-> B
    E -. 按需返工 .-> C
```

[核验器](src/researchpilot/agents/verifier.py)发现问题后，工作流可以在预算内只重跑受影响的分支。[findings.py](src/researchpilot/findings.py) 将每条结论与引用和核验结果关联，供各输出端使用。

```powershell
python -m pip install -e ".[dev]"
python -m pytest
python -m ruff check .
python -m ruff format --check .
```

默认测试无需密钥。仅在明确需要调用真实模型时，设置环境变量 `RESEARCHPILOT_ENABLE_LIVE_TESTS=1` 和模型凭据，再运行 `python -m pytest -m live`。

在 Windows 上，如果索引测试提示找不到 `snapshots/.../*.npz`，请检查临时目录的路径长度。快照和模型各占一段较长的哈希值，改用较短的 `TEMP` 和 `TMP` 路径后再试。

## 许可证

项目代码和原创文档采用 [MIT 许可证](LICENSE)。Web 截图和示例报告中的 STCNet 论文材料沿用原作者的 CC BY 4.0 许可，出处和使用说明见 [NOTICE.md](NOTICE.md)。

# ResearchPilot

基于工具调用与混合检索的智能科研研究 Agent。

项目代码和原创文档采用 [MIT 许可证](LICENSE)。报告中的第三方论文摘录适用其原始许可，详见 [第三方材料声明](NOTICE.md)。

> **当前进度：阶段一至阶段七已完成；阶段六 A/B 的单篇真实论文端到端流程已实现并完成自动/真实模型运行，人工逐问复核仍待完成。**
> 阶段二包含研究规划、论文分析、复现评估、证据核验、有限返工与报告生成；
> 阶段三 A 接入了 arXiv 真实元数据；阶段三 B 增加了 PDF 下载、全文解析、
> 段落级证据与原文一致性核验。
> 阶段四 A 增加了 BGE 向量化、FAISS 索引持久化与跨论文段落检索。
> 阶段四 B 增加了 BM25 段落检索、无权重 RRF 融合与四策略离线评估。
> 阶段四 C 增加了真实论文评估数据规范、加载校验器与离线评估流程；
> **代码仓库默认不提交真实论文语料；本地已运行一篇真实论文的端到端验证，
> 但尚无人工作为复核者完成逐问结论确认，当前仍没有真实检索指标**。
> 阶段五增加了结论级证据状态、引用/页码/章节核验、数值溯源、证据冲突检测，
> 以及 12 维复现可行性评估；离线测试报告仅验证工程流程，不代表真实研究质量。
> 阶段六增加了按 arXiv ID/查询获取单篇论文、独立真实语料固化、五问逐项运行、
> 机器核验和按需导出人工复核模板。
> 阶段七增加了可直接使用的 Streamlit Web 工作台、论文/结果浏览、报告下载、
> 本地任务历史与配置状态页；Web 层复用现有 Agent 工作流，不另实现检索或分析逻辑。

## 阶段一交付范围

| 能力 | 状态 |
| --- | --- |
| 集中式配置模块（供应商 / Key / Base URL / 模型 / 超时 / 重试） | 已完成 |
| 可替换的 Provider 抽象 + 注册表 | 已完成 |
| OpenAI 兼容方言实现（覆盖 9 类供应商预设） | 已完成 |
| 离线替身 Provider（无网络、无密钥） | 已完成 |
| 模型调用服务（`chat` / `complete`） | 已完成 |
| 健康检查（端点、鉴权、模型可见性） | 已完成 |
| 工具调用能力**实测**探测 | 已完成 |
| 配置加载测试 + 真实 API 调用测试（可离线运行） | 已完成 |
| Agent 编排（LangGraph 多 Agent 工作流） | 阶段二已完成 |
| 工具执行器（白名单 + schema 校验 + 有界循环） | 阶段二已完成 |
| 真实论文检索（arXiv 元数据 + 摘要） | 阶段三 A 已完成 |
| PDF 全文解析与段落级证据 | 阶段三 B 已完成 |
| BGE 向量化 + FAISS 段落索引 | 阶段四 A 已完成 |
| 混合检索（BM25 / RRF） | 阶段四 B 已完成 |

## 阶段二交付范围

| 能力 | 状态 |
| --- | --- |
| `ResearchState` 共享状态（可 JSON 序列化 + 显式 reducer） | 已完成 |
| 研究规划 Agent（结构化输出 + 本地校验/有限修复） | 已完成 |
| 注入式 `PaperRepository` + 本地模拟论文数据集 | 已完成 |
| 论文分析 Agent 与复现评估 Agent **并行**执行 | 已完成 |
| 证据核验 Agent（确定性检查 + 模型复核） | 已完成 |
| 有限返工闭环（按问题类型选择分支，重试封顶） | 已完成 |
| Markdown 研究报告 + 失败报告 | 已完成 |
| 执行轨迹（节点、耗时、状态、摘要、错误类别、是否返工） | 已完成 |
| 模型调用预算 / 超时 / 工具调用上限 | 已完成 |
| 内存 checkpointer 与线程隔离 | 已完成 |
| 真实学术 API / PDF / 向量检索 | 阶段三/四已完成 |

## 环境要求

* Windows（本项目在 Windows 11 上开发验证）
* Python **3.11 / 3.12**（`pyproject.toml` 声明 `requires-python = ">=3.11"`）
* 独立虚拟环境（不要在 PyCharm 等共享解释器里直接装依赖）

## 快速开始

```powershell
# 1) 创建并激活独立虚拟环境（把 <python> 换成 3.11/3.12 解释器路径）
<python> -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2) 安装（可编辑安装 + 开发依赖）
python -m pip install -e ".[dev]"

# 3) 配置：复制模板后填入真实值
Copy-Item .env.example .env

# 4) 先跑一次离线自检（无需密钥与网络）
python -m researchpilot --env-file .env config

# 5) 接上真实供应商后验证连通性与工具调用能力
python -m researchpilot health
python -m researchpilot probe-tools
```

## Web 界面（阶段七）

从项目根目录启动：

```powershell
.\.venv\Scripts\streamlit.exe run streamlit_app.py
```

如果只希望本机访问，避免把报告页面暴露到局域网：

```powershell
.\.venv\Scripts\streamlit.exe run streamlit_app.py --server.address 127.0.0.1
```

也可以在已激活虚拟环境中执行：

```powershell
python -m streamlit run streamlit_app.py
```

入口会自动把项目 `src/` 加入导入路径，因此从项目根目录启动时不需要手动设置
`PYTHONPATH`。Windows 下建议始终在项目根目录启动，以便正确读取根目录 `.env`、
`data/` 与 `reports/`。

页面包括：

| 页面 | 功能 |
| --- | --- |
| 研究工作台 | 输入问题，选择 arXiv/mock、Offline/Live、论文数、检索模式、全文与高级预算；启动现有工作流 |
| 论文浏览 | 查看真实返回的标题、作者、年份、摘要、来源/PDF 链接、全文状态与已有分析 |
| 研究结果 | 展示核心回答、方法、架构、数据集、指标、结果、复现信息、证据摘录、页码/章节与机器核验状态 |
| 报告中心 | 浏览 `reports/` 中实际存在的 Markdown/JSON，查看并下载真实文件 |
| 系统状态与配置 | 检查模型配置、密钥是否已设置、论文源、输出/缓存/索引目录与后端初始化；不显示密钥值 |

### 浏览器中的真实研究流程

1. 在“研究工作台”输入研究问题。
2. 选择 `arXiv（真实论文）`。
3. 选择 `Live（真实模型）`，并确认“系统状态与配置”显示模型配置完整。
4. 按需选择 `keyword` / `bm25` / `vector` / `hybrid`，以及是否自动获取 PDF。
5. 点击“开始研究”。工作流同步执行期间请保持页面打开。
6. 完成后进入“论文浏览”“研究结果”或“报告中心”查看与下载结果。

页面加载不会自动调用模型。工作台使用一次性待执行队列：点击提交后只入队一次，
实际执行前立即消费该请求，因此 Streamlit 刷新不会重复提交同一任务。

### Web 任务与报告位置

```text
reports/web_tasks/<task_id>/
├── metadata.json   # 任务 ID、参数摘要、开始/结束时间、状态、输出路径
├── report.md       # 工作流实际生成的 Markdown
└── result.json     # WorkflowResult.to_dict() 的完整 JSON
```

`reports/web_tasks/` 已被 `.gitignore` 忽略。报告中心只允许读取 `reports/` 内、
解析后仍位于该目录的 `.md` / `.json` 文件；绝对路径、`..` 和逃逸符号链接会被拒绝。

Web 研究结果、Markdown 和 JSON 共用 `state.findings`（版本 1）。每篇论文的结论、证据锚点、
摘录和判定保存在同一处。缺少机器判定的结论在 Web 和 Markdown 中显示为待核验，在 JSON 中
对应 `verification: null`。`state.paper_analyses` 保留模型原始分析字段供诊断及旧客户端使用。
含结论级记录的旧任务也可以从原有字段还原同一视图。

### Web 配置

Web 页面不接收 API Key。请继续在项目根目录 `.env` 或系统环境中设置
`RESEARCHPILOT_PROVIDER`、`RESEARCHPILOT_MODEL`、供应商变量或
`RESEARCHPILOT_API_KEY`。配置页只显示变量名与“已配置/未配置”，不会显示密钥值。

## 项目结构

```
ResearchPilot/
├── pyproject.toml              # 依赖、构建、pytest/ruff 配置
├── streamlit_app.py            # Streamlit 启动入口（自动加入 src/ 导入路径）
├── .streamlit/config.toml      # Streamlit 主题
├── .env.example                # 配置模板（真实 .env 被 Git 忽略）
├── .gitignore
├── eval_data/                  # 真实评估数据规范（不包含真实语料）
├── src/researchpilot/
│   ├── config.py               # 集中式配置：Settings / 预设 / 解析校验
│   ├── errors.py               # 异常体系（按错误类别决策，而非解析字符串）
│   ├── __main__.py             # CLI：config / health / research / real-acquire / real-run
│   ├── schemas.py              # 领域模型：分析结论 / 复现维度 / 引用与核验结果
│   ├── repositories/           # 论文数据源
│   │   ├── base.py             # PaperRepository + SearchOutcome
│   │   ├── mock.py             # 本地模拟数据集
│   │   ├── arxiv.py            # arXiv Atom API 解析与检索
│   │   └── factory.py          # 数据源工厂
│   ├── retrieval.py            # 查询归一化 + 关键词相关性排序
│   ├── bm25.py                 # BM25 段落索引、英文技术词分词与过滤
│   ├── embeddings.py           # BGE / Hashing 向量后端（延迟加载模型）
│   ├── vector_index.py         # FAISS 索引、持久化与过滤检索
│   ├── fusion.py               # 无权重 Reciprocal Rank Fusion
│   ├── evaluation.py           # 合成评估 + 真实评估 CLI
│   ├── evaluation_data.py      # 真实语料模型、加载器与校验器
│   ├── real_evaluation.py      # Hit@K/MRR/Recall@K 与逐查询排名
│   ├── real_validation.py      # 单篇真实论文获取、五问运行与机器/人工复核分流
│   ├── documents/              # PDF 全文
│   │   ├── fetcher.py          # 下载 + 校验 + 缓存
│   │   ├── parser.py           # PyMuPDF 解析、章节与段落切分
│   │   ├── service.py          # 获取/解析/段落检索的编排
│   │   └── evidence.py         # 证据引用构造与原文比对
│   ├── tools.py                # 白名单工具注册表 + 有界工具调用循环
│   ├── report.py               # Markdown 报告 / 失败报告渲染
│   ├── research.py             # 公共入口 run_research()
│   ├── agents/
│   │   ├── model.py            # ResearchModel 协议 + ModelService 适配 + 预算
│   │   ├── offline.py          # 确定性离线替身（不联网、不编造）
│   │   ├── planner.py          # 研究规划 Agent + 计划校验/修复
│   │   ├── analyzers.py        # 论文分析 Agent + 复现评估 Agent
│   │   └── verifier.py         # 结论级证据核验 + 引用/数值/冲突检查
│   ├── graph/
│   │   ├── state.py            # ResearchState + merge_by_paper_id
│   │   ├── nodes.py            # 9 个工作流节点
│   │   ├── routing.py          # 条件路由（含返工分支选择）
│   │   ├── config.py           # WorkflowConfig（预算/重试/并发）
│   │   └── build.py            # StateGraph 组装与编译
│   ├── probes/                 # 阶段一的一次性诊断探针
│   ├── web/
│   │   ├── app.py              # Streamlit 页面（只负责交互与展示）
│   │   ├── services.py         # UI 与现有工作流之间的应用服务层
│   │   ├── history.py          # 任务历史、报告目录与路径安全校验
│   │   └── presentation.py     # 状态标签等纯展示逻辑
│   └── llm/
│       ├── types.py            # 领域类型：ChatMessage / ToolSpec / ChatResult…
│       ├── provider.py         # Provider 抽象接口 + 能力声明
│       ├── openai_compatible.py# OpenAI 兼容方言（重试、错误归类、响应归一化）
│       ├── echo.py             # 离线替身 provider
│       ├── registry.py         # dialect -> 实现类 的注册表 / 工厂
│       └── service.py          # ModelService：健康检查 + 工具调用能力探测
└── tests/
    ├── conftest.py             # 环境/文件/传输三层隔离 + 假 HTTP 传输
    ├── research_helpers.py     # HookedModel / ScriptedChatModel 等测试替身
    ├── test_research_schemas.py
    ├── test_research_repository.py
    ├── test_research_agents.py
    ├── test_research_tools.py
    ├── test_research_graph.py  # 工作流、路由、返工、checkpointer、安全
    ├── test_evaluation_data.py # 真实评估数据加载与校验
    ├── test_real_evaluation.py # 四策略指标、报告与 CLI
    ├── test_stage5_evidence_analysis.py # 阶段五证据/复现/报告场景
    ├── stage5_fixture.py       # 明确标记的测试论文夹具（非真实语料）
    └── test_live_api.py        # 真实调用，默认跳过（-m live 才收集）
```

## 配置说明

所有配置项都可以通过环境变量（前缀 `RESEARCHPILOT_`）或项目根目录的 `.env` 提供，
环境变量优先级高于 `.env`；两者都没有时回落到内置的供应商预设。

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `RESEARCHPILOT_PROVIDER` | `deepseek` | 供应商预设名，见下表 |
| `RESEARCHPILOT_API_KEY` | 空 | 留空时按预设回退读取约定变量，如 `DEEPSEEK_API_KEY` |
| `RESEARCHPILOT_BASE_URL` | 预设值 | 覆盖 Base URL（自建网关/代理时使用） |
| `RESEARCHPILOT_MODEL` | 预设值 | 覆盖模型名 |
| `RESEARCHPILOT_TIMEOUT_S` | `60` | 读写超时（秒） |
| `RESEARCHPILOT_CONNECT_TIMEOUT_S` | `10` | 连接超时（秒） |
| `RESEARCHPILOT_MAX_RETRIES` | `2` | 429/5xx/超时的最大重试次数 |
| `RESEARCHPILOT_TEMPERATURE` | `0.0` | 采样温度 |
| `RESEARCHPILOT_MAX_TOKENS` | 空 | 单次生成上限 |
| `RESEARCHPILOT_ALLOW_MISSING_API_KEY` | `false` | 允许无密钥解析配置（本地联调/CI） |
| `RESEARCHPILOT_ENABLE_LIVE_TESTS` | `false` | 开启需要真实密钥的在线测试 |
| `RESEARCHPILOT_LOG_LEVEL` | `INFO` | 日志级别 |
| `RESEARCHPILOT_PAPER_SOURCE` | `mock` | 论文数据源：`mock` / `arxiv` |
| `RESEARCHPILOT_ARXIV_TIMEOUT_S` | `30` | arXiv 单次请求读超时（秒） |
| `RESEARCHPILOT_ARXIV_MAX_RETRIES` | `2` | arXiv 可重试错误的最大重试次数 |
| `RESEARCHPILOT_ARXIV_MIN_INTERVAL_S` | `3` | 两次 arXiv 请求之间的最小间隔（秒） |
| `RESEARCHPILOT_ARXIV_MAX_RESULTS` | `20` | 单次远程检索最多取回多少条（本地再排序） |
| `RESEARCHPILOT_FULLTEXT_MODE` | `auto` | `off` 不下载 PDF；`auto` 仅处理带 `pdf_url` 的论文 |
| `RESEARCHPILOT_FULLTEXT_MAX_PAPERS` | `5` | 单次任务最多下载/解析几篇全文 |
| `RESEARCHPILOT_PDF_CACHE_DIR` | `data/pdf_cache` | PDF 缓存目录（已被 `.gitignore` 忽略） |
| `RESEARCHPILOT_PDF_TIMEOUT_S` | `30` | PDF 下载超时（秒） |
| `RESEARCHPILOT_PDF_MAX_MB` | `20` | 单个 PDF 大小上限（MB） |
| `RESEARCHPILOT_PDF_MAX_RETRIES` | `2` | PDF 下载可重试错误的最大重试次数 |
| `RESEARCHPILOT_RETRIEVAL_MODE` | `keyword` | 段落检索：`keyword` / `vector` / `bm25` / `hybrid` |
| `RESEARCHPILOT_EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | 模型名或本地模型目录 |
| `RESEARCHPILOT_EMBEDDING_DEVICE` | `cpu` | `cpu` 或 `cuda` |
| `RESEARCHPILOT_EMBEDDING_BATCH_SIZE` | `32` | 编码批大小 |
| `RESEARCHPILOT_INDEX_DIR` | `data/index` | FAISS 索引目录（已被忽略） |
| `RESEARCHPILOT_RRF_K` | `60` | RRF 平滑常数（仅 `hybrid` 使用） |
| `RESEARCHPILOT_RETRIEVAL_CANDIDATE_K` | `20` | `hybrid` 每路召回池大小，最终仍按 `--top-k` 截断 |

内置供应商预设（`RESEARCHPILOT_PROVIDER` 取值）：

| 取值 | 方言 | 默认模型 | 是否需要 Key |
| --- | --- | --- | --- |
| `echo` | 离线替身 | `echo-1` | 否 |
| `openai` | OpenAI 兼容 | `gpt-4o-mini` | 是 |
| `deepseek` | OpenAI 兼容 | `deepseek-chat` | 是 |
| `dashscope` | OpenAI 兼容 | `qwen-plus` | 是 |
| `moonshot` | OpenAI 兼容 | `moonshot-v1-8k` | 是 |
| `zhipu` | OpenAI 兼容 | `glm-4-plus` | 是 |
| `openrouter` | OpenAI 兼容 | 需显式指定 | 是 |
| `siliconflow` | OpenAI 兼容 | `Qwen/Qwen2.5-7B-Instruct` | 是 |
| `ollama` | OpenAI 兼容 | `qwen2.5:7b` | 否 |
| `vllm` | OpenAI 兼容 | 需显式指定 | 否 |
| `openai-compatible` | OpenAI 兼容 | 需显式指定 | 视网关而定 |

> 预设里的默认模型名只是“省一次输入”的初始值，可能随供应商更新而变化；
> 请用 `python -m researchpilot health` 确认目标模型真实可见后再使用。

## 命令

```powershell
python -m researchpilot config        # 打印解析后的配置（密钥脱敏）
python -m researchpilot health        # 端点 / 鉴权 / 模型可见性
python -m researchpilot probe-tools   # 实测工具调用协议支持情况
python -m researchpilot chat "你好"    # 一次最小对话

# 阶段二：多 Agent 研究工作流
python -m researchpilot research "请分析 2024—2026 年深度学习烟雾检测研究，比较方法特点，并评估论文的复现难度。"
python -m researchpilot research "<研究问题>" --show-trace --out reports/report.md
python -m researchpilot research "<研究问题>" --mode live --out reports/live.md --json-out reports/live.json

# 阶段三 A：真实 arXiv 检索（默认仍是 mock）
python -m researchpilot research "wildfire smoke detection 2022-2026" --source arxiv --max-papers 5 --show-trace

# 阶段三 B：下载并解析全文（生成段落级证据）
python -m researchpilot research "wildfire smoke detection 2022-2026" --source arxiv --fulltext auto --max-papers 3 --out reports/fulltext.md

# 阶段四 A：BGE + FAISS 语义检索
python -m researchpilot research "How do temporal features improve wildfire smoke detection?" --source arxiv --retrieval vector --top-k 4

# 阶段四 B：BM25 精确术语检索（不加载 BGE）
python -m researchpilot research "temporal attention wildfire smoke detection" --source mock --retrieval bm25

# 阶段四 B：BM25 + BGE/FAISS + RRF（会加载 BGE 模型）
python -m researchpilot research "How do temporal features improve wildfire smoke detection?" `
    --source mock --retrieval hybrid --top-k 5 --candidate-k 20 --rrf-k 60
```

退出码 `0` 表示成功，`1` 表示参数或运行错误，`2` 表示配置错误。
`research --json` 将 JSON 写入标准输出，执行轨迹、状态和提示写入标准错误。
`--timeout` 指定从初始化到研究结束的时限，超时结果的状态为 `timed_out`。

`research` 默认使用**离线确定性替身**：不读密钥、不联网，适合演示与 CI。
只有显式加 `--mode live` 才会解析模型配置并调用真实 API。

`--source mock` 的论文没有 PDF，因此 `bm25` / `vector` / `hybrid` 会明确提示
“未解析到可索引的全文段落”，并退回仅使用标题与摘要；要检索全文段落，
请使用带 `pdf_url` 的 arXiv 论文并保留 `--fulltext auto`。

## 阶段二：多 Agent 工作流

### 拓扑

```
START → plan_research
plan_research ⇒ retrieve_papers | handle_failure
retrieve_papers ⇒ [analyze_papers, assess_reproduction] | generate_report(无结果)
analyze_papers ─┐
                ├→ aggregate_results ⇒ verify_evidence | handle_failure
assess_reproduction ┘
verify_evidence ⇒ generate_report（通过/超预算） | prepare_rework（证据不足且有预算）
prepare_rework ⇒ [analyze_papers] / [assess_reproduction] / 两者（按问题类型）
generate_report → END
handle_failure  → END
```

### 为什么选择"复用 ModelService + 薄适配层"

阶段二的两种候选方案：

* **A. 把 `ModelService` 适配成 `ResearchModel`**（本实现采用）
* B. 改用 LangChain `ChatModel` + 原生 `ToolNode`

选 A 的原因：阶段一已经验证过 DeepSeek 的真实工具调用、并行调用与多轮回传，
Provider 的重试、错误归类、超时与密钥处理都已稳定；引入 LangChain 的模型抽象
会重复这一层，并带来版本耦合。适配层只做三件事：拼 prompt、抽 JSON、记用量。

LangGraph 负责**编排**（状态、并行、路由、checkpoint），模型接入仍由既有 Provider 负责。

### 状态与并发

`ResearchState` 是 `TypedDict`，只放可 JSON 序列化的数据。字段合并规则是显式的：

| 字段 | 合并方式 |
| --- | --- |
| `execution_trace` / `errors` | `operator.add`（并行分支各自追加） |
| `paper_analyses` / `reproduction_assessments` | `merge_by_paper_id`（返工替换、不重复累加） |
| 其余字段 | 单写者覆盖 |

两条并行分支**写不同字段**，因此不需要锁；`aggregate_results` 会等待两者完成。
任一分支失败只影响自己的字段，另一分支的结果原样保留。

### 返工闭环

核验失败时，`prepare_rework` 把 `retry_count` 加一、记录需要重做的 `paper_id`，
并按问题类型选择分支（`analysis_*` → 分析，`reproduction_*` → 评估）。
只有被选中的分支会重跑，且只针对有问题的论文。循环由 `max_retries` 封顶，
到达上限后直接出报告，未解决的问题保留在报告第 6 节，**不通过反复调用模型伪造证据**。

### 工具调用的位置

图内节点使用结构化 JSON 输出（规划/分析/核验），不依赖工具调用。
`tools.py` 提供独立的**有界工具循环** `run_tool_chat`：注册表 → schema 交给模型 →
白名单校验 → 执行 → 按 `tool_call_id` 回传 → 直到模型不再调用或命中预算。
它的边界与阶段二的 Agent 解耦，便于阶段三给检索类 Agent 挂真实工具。

### 持久化

`build_research_graph(..., checkpointer=MemorySaver())` 即可启用官方 checkpointer。
注意：**`MemorySaver` 是进程内内存，不是跨进程数据库**，进程退出即丢失。
状态中不含密钥、请求头或原始消息历史，只有结构化结果与摘要。

## 阶段三 A：真实论文检索（arXiv）

| 能力 | 状态 |
| --- | --- |
| `ArxivRepository`（官方 Atom API，stdlib XML 解析） | 已完成 |
| 元数据解析：标题 / 作者 / 年份 / 发布时间 / ID / 摘要页 / PDF / 分类 | 已完成 |
| 数据源显式选择（`--source mock` / `--source arxiv`） | 已完成 |
| 查询归一化、按词项去重、限 4 条 | 已完成 |
| 关键词相关性排序（标题 3 / 关键词 2 / 摘要 1 + 覆盖率） | 已完成 |
| 结果去重（论文 ID + 标题）与年份过滤 | 已完成 |
| 检索四态：有结果 / 空结果 / 部分结果 / 失败 | 已完成 |
| 超时、有限重试、`Retry-After`、请求间隔限流 | 已完成 |
| 报告标注来源、arXiv ID、摘要页、PDF、"仅基于摘要" | 已完成 |
| PDF 下载与全文解析 | 阶段三 B 已完成 |

### 数据源选择

```powershell
# 默认：本地模拟数据，完全离线
python -m researchpilot research "<研究问题>" --source mock

# 真实 arXiv 元数据（只读取标题/作者/摘要/分类，不下载 PDF）
python -m researchpilot research "wildfire smoke detection deep learning 2022-2026" --source arxiv --max-papers 5
```

也可以通过环境变量设置默认数据源：

```powershell
$env:RESEARCHPILOT_PAPER_SOURCE = "arxiv"
```

**默认永远是 `mock`。** 只有在 CLI 显式传 `--source arxiv` 或设置
`RESEARCHPILOT_PAPER_SOURCE=arxiv` 时才会访问网络。

### 检索状态的含义

| `search_outcome.status` | 含义 | 报告表现 |
| --- | --- | --- |
| `ok` | 调用成功且有匹配 | 正常列出论文 |
| `empty` | 调用成功但无匹配 | 明确写"未检索到匹配论文" |
| `partial` | 有结果但部分条目解析失败 | 列出结果并附解析告警 |
| 抛 `PaperSourceUnavailableError` | 网络/超时/5xx/429 | 进入失败报告，**不会**当成"没有论文" |

### arXiv 的边界

* arXiv **不覆盖全部学术出版物**，"未检索到"不等于"该领域没有相关论文"。
* 只使用元数据与摘要，**没有读取全文**；方法分析与复现难度都是初步判断。
* arXiv 有请求频率限制（常见 `HTTP 429`）。本项目默认请求间隔 3 秒、
  最多重试 2 次，并优先遵守 `Retry-After`。

## 阶段三 B：PDF 全文解析与证据定位

| 能力 | 状态 |
| --- | --- |
| PDF 下载（注入式 httpx.Client、超时、重试、大小上限） | 已完成 |
| 内容校验（`%PDF-` 魔数，不信任扩展名/Content-Type） | 已完成 |
| 本地缓存（命中复用、原子写入、损坏自动失效） | 已完成 |
| PyMuPDF 逐页文本提取与页码保留 | 已完成 |
| 章节识别（Abstract / Introduction / Method / Experiments / …） | 已完成 |
| 段落切分与稳定 `paragraph_id`（`p0001` 起） | 已完成 |
| 段落级证据（`paper_id#paragraph_id` + 页码 + 原文摘录） | 已完成 |
| 原文摘录与段落文本一致性核验 | 已完成 |
| 扫描版 / 空文本 / 损坏 PDF 的显式状态 | 已完成 |
| OCR | **不做（后续阶段）** |
| 图表、公式、表格结构化解析 | **不做（后续阶段）** |

### 处理流程

```
论文元数据(pdf_url)
  → PdfFetcher：缓存命中？→ 否 → 下载 → %PDF- 校验 → 原子写入
  → parse_pdf：逐页取文本行 → 去页眉页脚 → 识别章节 → 切段 → 编号
  → FullTextService：按研究问题做关键词段落检索（非语义）
  → PaperAnalysisAgent：基于段落生成分析 + 逐字摘录
  → EvidenceVerifier：段落是否存在、摘录是否逐字来自该段
```

### 全文获取开关

```powershell
# 默认 auto：只对带 pdf_url 的论文下载，最多 5 篇
python -m researchpilot research "<研究问题>" --source arxiv --fulltext auto

# 完全不下载 PDF，只用元数据与摘要
python -m researchpilot research "<研究问题>" --source arxiv --fulltext off

# 指定缓存目录
python -m researchpilot research "<研究问题>" --pdf-cache-dir data/pdf_cache
```

mock 论文没有 `pdf_url`，因此即使开启 `--fulltext auto` 也不会发起任何下载。

### 证据边界

* `evidence_refs` 仍然保存紧凑锚点：`paper_id`、`source_url`、`doi`，或
  `paper_id#paragraph_id`。
* `evidence_details` 保存结构化引用：章节、页码、原文摘录。
* **`quote` 必须逐字来自解析出的段落**；模型总结写在 `method` / `limitations`
  等字段里，两者不混用。
* `analysis_basis` 只能是 `abstract` 或 `fulltext`；没有全文时不能标成全文本。
* 核验 `scope` 取值 `abstract_only` / `mixed` / `fulltext`，由实际解析结果决定。

## 阶段四 A：BGE + FAISS 语义检索

| 能力 | 状态 |
| --- | --- |
| BGE 向量后端（sentence-transformers，CPU/GPU 可配置） | 已完成 |
| 确定性 Hashing 后端（测试用，无模型下载） | 已完成 |
| FAISS `IndexFlatIP`（归一化向量 → 余弦相似度） | 已完成 |
| 按文档快照和嵌入模型保存向量，加载时重建 FAISS 索引 | 已完成 |
| 版本、模型、维度、条目数与向量校验 | 已完成 |
| 同一快照可复用向量缓存，缓存缺失或损坏时自动重建 | 已完成 |
| 跨论文检索 + 论文 ID / 章节过滤 | 已完成 |
| `keyword` / `vector` 两种策略（阶段四 A 范围） | 已完成 |
| BM25 / RRF 混合检索 | 阶段四 B 已完成 |

### 模型选择

默认 `BAAI/bge-small-en-v1.5`：384 维、约 130MB、CPU 上毫秒级编码，
适合英文论文段落；不需要 GPU。

**注意**：它是英文模型，中文查询的效果会明显下降。当前工作流里的检索查询
通常由 Planner 生成英文（arXiv 场景），中文研究问题建议先把查询翻成英文，
或改用多语言 BGE 模型（体积更大）。

### 索引设计

* 每个段落一条记录，`(paper_id, paragraph_id)` 唯一；
* 向量 L2 归一化后写入 `IndexFlatIP`，内积即余弦相似度；
* 命中结果按行号映射回完整的 `PaperParagraph`（含章节、页码、原文）；
* 过滤在检索后做（先多取候选再按 `paper_ids` / `sections` 过滤）。

### 持久化与更新

实际检索和离线评估从相同的文档快照构建索引。快照 ID 由 PDF 字节的 SHA-256、解析器版本、
段落正文、章节、页码和段落 ID 共同决定；缓存路径、检索问题和标注变化不会改变语料快照。
四种检索策略共用排序入口。给分析模型补充各章节的代表段落是在排序之后独立完成的。
对于询问实验、评测或消融结果的问题，排序入口还会识别结果表的标题及数值表体，
在排名中穿插表体与各策略原有的正文候选。补召回遵循当前论文和章节过滤条件。
询问核心方法时，摘要、引言、方法和结论中的作者方法介绍可进入靠前的证据位置。
已经排在前面的段落保持原位，其他位置继续由原排序填充。
同时询问数据集和评价指标时，检索检查具名的指标说明和数据集描述。若已召回数据集证据但缺少指标，
检索在靠后的未受保护位置补入指标证据，保留原有的靠前结果。
询问模型输入时，若原排序缺少直接证据，检索优先补入本文说明输入流向、采样或预处理的段落。
询问复现缺口时，若靠前结果缺少具体设置，检索优先补入训练参数或软硬件环境的说明，供核对论文的披露范围。

向量缓存位于 `data/index/snapshots/<快照 ID>/<模型指纹>.npz`。缓存通过原子替换发布，
加载时校验版本与向量内容，再用当次快照的段落元数据重建 FAISS 索引。快照变化、缓存缺失、
损坏或不匹配时会重新构建。BM25 索引在内存中从同一快照构建。

### 使用方式

```powershell
# 默认：关键词检索，不加载任何模型
python -m researchpilot research "<研究问题>" --source arxiv

# 语义检索（首次会下载 BGE 模型）
python -m researchpilot research "How do temporal features improve wildfire smoke detection?" `
    --source arxiv --retrieval vector --top-k 4 --show-trace

# 指定本地模型目录与索引目录（离线可用）
python -m researchpilot research "<研究问题>" --retrieval vector `
    --embedding-model D:\models\bge-small-en-v1.5 --index-dir data/index
```

**离线使用**：模型下载一次后会进入 Hugging Face 缓存；完全离线时设置
`$env:HF_HUB_OFFLINE="1"` 并把 `--embedding-model` 指向本地模型目录。
`keyword` / `bm25` 模式不导入 torch，也不访问网络。

## 阶段四 B：BM25 + RRF 混合检索

| 能力 | 状态 |
| --- | --- |
| `rank_bm25`（BM25L）段落索引，跨论文检索 | 已完成 |
| 英文科技词分词：大小写、标点、虚词、连字符、缩写、数字 | 已完成 |
| `paper_ids` / `sections` 过滤与 `top_k` | 已完成 |
| 标准无权重 RRF：`Σ 1/(k + rank_i)` | 已完成 |
| `keyword` / `vector` / `bm25` / `hybrid` 四种策略 | 已完成 |
| 候选池与最终 top-k 分离 | 已完成 |
| 单路失败显式报错，不伪装成空结果 | 已完成 |
| 四策略统一离线评估（Hit@k / MRR / 逐查询排名） | 已完成 |

### 四种策略

| 模式 | 召回方式 | 融合 | 是否加载 BGE |
| --- | --- | --- | --- |
| `keyword`（默认） | 原有词项重叠 + 章节加权 | 无 | 否 |
| `bm25` | BM25 词项打分 | 无 | 否 |
| `vector` | BGE + FAISS 余弦相似度 | 无 | 是 |
| `hybrid` | BM25 + BGE/FAISS 两路召回 | 无权重 RRF | 是 |

`keyword` 和 `bm25` 都不会导入 `sentence_transformers` 或 `torch`。只有
`vector` / `hybrid` 会初始化嵌入模型与 FAISS 索引；`hybrid` 首次运行需要
下载 BGE 模型（约 130MB），这一点与 `vector` 相同。

### BM25 分词

BM25 面向英文论文段落，分词规则是显式且可测试的：

* NFKC 归一化并转小写；
* 去掉常见英文虚词（the / and / how / do / not / no 等），保留实词、
  指标、数据集与技术名称；
* 连字符、下划线和斜杠同时产生原词、拆分词与合并词，例如
  `light-weight` → `light-weight` / `light` / `weight` / `lightweight`；
* `U.S.A.` → `usa`，`e.g.` / `i.e.` 折叠为 `eg` / `ie`；
* `94.2`、`v1.5`、`int8` 等数字/版本/型号保持完整；
* 不做词干化，也不做同义词映射。

因此 BM25 擅长精确术语、缩写和数字匹配，但**不理解语义同义词**。
中文分词不是本阶段目标；中文查询应先转成英文，或改用多语言 BGE 模型。

### RRF

融合只使用排名，不使用 BM25 原始分数或向量余弦相似度：

```
RRF_score(d) = Σ_i 1 / (k + rank_i(d))
```

`rank_i` 从 1 开始，默认 `k=60`。段落唯一标识是
`(paper_id, paragraph_id)`；同一段落出现在多路结果中时合并分数，在同一路
结果中重复出现时只计算第一次排名。相同 RRF 分数先按最佳单路排名、
再按 `(paper_id, paragraph_id)` 升序稳定排序。

`--candidate-k` 控制每路召回池大小，最终仍按 `--top-k` 截断。这样可以在
不改变最终输出条数的前提下，让 RRF 看到更完整的候选排名。

### 四策略评估

评估使用同一份合成语料和同一套相关性标注，不修改任何标注：

`keyword` 沿用阶段四 A 评估中的纯词项重叠基线（不含章节加权），
以保持与旧结果可直接比较；生产工作流中的 `keyword` 模式仍使用原有的
章节加权与每篇论文选取逻辑。

```powershell
python -m researchpilot.evaluation --embedding hashing --out reports/retrieval_eval_hashing.md
python -m researchpilot.evaluation --embedding bge --out reports/retrieval_eval_bge.md `
    --json-out reports/retrieval_eval_bge.json
```

Hit@3 衡量前 3 条中是否至少有一个标注相关段落；MRR 是第一条相关段落
排名倒数的均值。两者都不能单独代表真实学术语料上的性能，合成语料的结论
只用于验证检索管线与相对变化。

本次在现有 8 段合成语料、6 条查询、`top_k=3`、`candidate_k=8`、`k=60`
上的 BGE 结果：

| 策略 | Hit@3 | MRR |
| --- | --- | --- |
| keyword | 0.83 | 0.75 |
| BM25 | 0.83 | 0.83 |
| vector（BGE） | 1.00 | 0.69 |
| hybrid | 1.00 | 0.81 |

逐查询排名（关键词 / BM25 / 向量 / 混合）：

| 查询类型 | 关键词 | BM25 | 向量 | 混合 |
| --- | --- | --- | --- | --- |
| semantic_paraphrase（slowly spreading clouds） | 未命中 | 未命中 | 3 | 3 |
| semantic_paraphrase（scarce annotations） | 1 | 1 | 1 | 1 |
| semantic_paraphrase（compression on embedded） | 1 | 1 | 1 | 1 |
| term_match（accuracy and speed） | 1 | 1 | 2 | 1 |
| term_match（temporal attention） | 1 | 1 | 1 | 1 |
| cross_paper（small devices） | 2 | 1 | 3 | 2 |

混合检索相对单路的变化：对 keyword 为 Hit@3 `+0.17`、MRR `+0.06`；
对 BM25 为 Hit@3 `+0.17`、MRR `-0.03`；对 vector 为 Hit@3 `0.00`、MRR `+0.11`。
BM25 与混合检索都未命中第一条语义改写查询；混合检索在 cross_paper 查询上
从 BM25 的第 1 名退到第 2 名，因为 RRF 更偏好两路共同召回的段落。
把 `candidate_k` 从 8 降到 3 后，四种策略的 Hit@3 与 MRR 不变；在这份极小语料上，
混合收益不是靠扩大候选池“刷”出来的。
这些数字只描述当前合成语料，不能外推为真实论文上的性能。

## 阶段四 C：真实论文检索评估

> **当前仓库不包含真实论文、PDF 或人工标注**，因此本阶段没有产生真实评估指标。
> 已交付的是可复现、可审计的数据规范、加载器、校验器、评估器与报告流程；
> 合成语料结果继续只用于阶段四 B 回归。

| 能力 | 状态 |
| --- | --- |
| 真实论文/段落数据模型（复用 `Paper` / `PaperParagraph`） | 已完成 |
| PDF SHA-256、数据集指纹、解析器版本/配置记录 | 已完成 |
| JSONL / JSON 数据集加载 | 已完成 |
| 引用完整性、重复项、空文本、页码、PDF 哈希校验 | 已完成 |
| confirmed / candidate 标注区分 | 已完成 |
| 四策略统一评估：Hit@1/3/5、MRR、Recall@3/5 | 已完成 |
| 逐查询相关段落排名、失败查询、类别维度、运行时间 | 已完成 |
| 离线 CLI（`--dataset` / `--validate-only`） | 已完成 |
| 真实论文语料与真实指标 | **当前环境没有数据，未运行** |

### 数据目录

真实数据放在 `eval_data/real/<dataset>/`，默认被 `.gitignore` 忽略，避免
误提交 PDF、段落全文或受许可限制的标注。格式、标注协议和示例见
[eval_data/README.md](eval_data/README.md)。

最小目录：

```text
eval_data/real/<dataset>/
├── dataset.json       # 可选：名称、版本、许可、标注协议
├── corpus.jsonl       # 每行一篇论文 + 已解析段落
├── queries.jsonl      # 每行一条查询 + 相关性标注
└── pdfs/              # 可选；默认不提交
```

`corpus.jsonl` 记录论文 ID、标题、年份、来源 URL、PDF SHA-256、许可、
解析器版本/配置，以及带章节和页码的段落原文。`queries.jsonl` 记录唯一查询 ID、
查询文本、类别、人工理由和 `confirmed` / `candidate` 标注。

### 标注与指标

* 只有 `confirmed` 标注参与指标；`candidate` 只保留用于复核。
* 没有 confirmed 标注的查询会列入“未计分查询”，不进入 Hit@K、MRR、
  Recall@K 的任何分母。
* Hit@K 衡量前 K 条中是否至少有一个 confirmed 相关段落。
* `MRR@top_k` 取前 `top_k` 条中首个 confirmed 相关段落的排名倒数，未命中记为 0。
* Recall@K 是前 K 条命中的 confirmed 段落数除以该查询全部 confirmed 段落数。
* 产品检索与真实、合成评估共用版本化文档快照和排序器。`keyword` 按词项重叠数排序，
  产品选取给模型的上下文时另行补充章节覆盖。
* 真实评估使用 `--paper-id` 时，从选中论文构建快照和索引，并按该范围统计标注。
  JSON 和 Markdown 均记录快照 ID，可与研究报告对照。
* 报告区分“最终排名没有相关段落”“论文没有可用段落”“全文不可用”
  “解析失败/空文本”与“检索执行异常”；后几类不会伪装成正常的零分结果。

### 命令

```powershell
# 只校验数据；不会加载 BGE
python -m researchpilot.evaluation `
    --dataset eval_data/real/<dataset> --validate-only

# 真实语料评估；默认需要 BGE，建议使用已缓存或本地模型目录
python -m researchpilot.evaluation `
    --dataset eval_data/real/<dataset> `
    --embedding bge `
    --model D:\models\bge-small-en-v1.5 `
    --index-dir data/index `
    --top-k 5 --candidate-k 20 --rrf-k 60 `
    --out reports/retrieval_eval_real_<dataset>.md `
    --json-out reports/retrieval_eval_real_<dataset>.json

# 完全离线管线自检；Hashing 不代表语义效果
python -m researchpilot.evaluation `
    --dataset eval_data/real/<dataset> --embedding hashing --json
```

真实评估默认 `top_k=5`，因为报告固定包含 Hit@5 与 Recall@5。`top_k` 也限定逐查询最终排名的条数。
`candidate_k` 是混合策略中每路的候选池深度，必须不小于 `top_k`。默认在内存中构建向量索引。
使用 `--index-dir` 可复用同一文档快照及嵌入模型的磁盘索引，使用 `--rebuild-index` 可重新生成当前索引。
真实评估不会自动覆盖
阶段四 B 的合成报告文件名；
如确需覆盖，必须显式加 `--force`。

## 阶段六：单篇真实论文端到端验证

阶段六 A/B 复用现有 arXiv 元数据、`PdfFetcher`、PyMuPDF 解析器、四种段落检索
中的 `keyword`/`bm25`、LangGraph 工作流与报告渲染，不另写下载或分析管线。

核心边界：

* 获取时只处理一篇论文，支持 `--arxiv-id` 精确获取或 `--query` 可复现检索；
* 记录标题、作者、年份、摘要页、PDF URL、获取时间、PDF SHA-256、解析器版本、
  数据集指纹与许可状态；无法确认许可时明确写 `unknown`；
* PDF、段落原文、数据集和运行输出默认位于 `.gitignore` 覆盖的本地目录；
* 运行阶段固定数据集中的论文，不会因 Planner 改写查询而换成其他论文；
* 五问默认只作为验证模板，不包含 `confirmed` 相关性标注，因此不计算
  Hit@K、MRR 或 Recall@K；
* 默认生成报告和 `machine_verification.json`，人工复核状态为 `not_requested`。
  加上 `--human-review` 会额外生成 `human_review.pending.json`，复核状态为 `pending`。
  两种模式均保留自动核验和每条结论的核验状态。

`real-run --timeout` 为每个问题设定独立时限。超时会写入该问题的报告和状态，随后继续处理下一问。
按 `Ctrl+C` 可中断批次，已写入的逐问报告可继续查看。

### 获取与运行

```powershell
# 精确获取一篇真实 arXiv 论文并固化本地数据集
python -m researchpilot real-acquire `
    --arxiv-id 2011.04863 `
    --dataset-dir eval_data/real/pilot_smoke_detection

# 或使用可复现检索查询（默认只选 1 篇）
python -m researchpilot real-acquire `
    --query "industrial smoke detection" `
    --dataset-dir eval_data/real/pilot_smoke_detection_query

# 逐条运行数据集中的验证问题；offline 不需要 API Key
python -m researchpilot real-run `
    --dataset eval_data/real/pilot_smoke_detection `
    --out-dir reports/real_pilot_smoke_detection `
    --retrieval keyword --fulltext-paragraphs 12

# 使用真实模型；失败会按 provider/model/verification 类别写入结构化错误
python -m researchpilot real-run `
    --dataset eval_data/real/pilot_smoke_detection `
    --out-dir reports/real_pilot_smoke_detection `
    --mode live --retrieval keyword --fulltext-paragraphs 12 --force

# 需要人工复核时，运行验证并额外导出待填模板
python -m researchpilot real-run `
    --dataset eval_data/real/pilot_smoke_detection `
    --out-dir reports/real_pilot_smoke_detection_review `
    --retrieval keyword --fulltext-paragraphs 12 --human-review
```

### 输出文件

```text
reports/real_pilot_smoke_detection/
├── real_validation_report.md      # 汇总：真实来源、哈希、运行配置、逐问状态
├── machine_verification.json      # 自动规则/模型辅助核验，不是人工结论
├── human_review.pending.json      # 仅在 --human-review 模式生成，含段落、回答与证据包
├── run_manifest.json              # 运行清单与数据集指纹
├── q01-core-method.md/.json
├── q02-model-inputs.md/.json
├── q03-data-and-metrics.md/.json
├── q04-reported-results.md/.json
└── q05-reproduction-gaps.md/.json
```

`real-run` 的机器核验会检查：段落是否来自真实 PDF 语料、引用段落是否存在、
摘录是否能逐字定位、页码/章节是否一致、是否出现被引证据之外的数值，以及
工作流错误类别。即使全部机械检查通过，也可能因为语义支持不足、结论级引用缺失
或信息冲突而标记为 `completed_with_issues`；这不等于人工复核完成。

### 当前本地试点

本地工作区已获取并解析：

* arXiv `2011.04863`，STCNet: Spatio-Temporal Cross Network for Industrial
  Smoke Detection（2020）；
* 10 页、164 段，PyMuPDF `1.28.2`；
* PDF SHA-256：
  `da86781a5dea105c1176b7d5b8b1c0134f912f58fcc6b02907d750bccb9a512b`；
* 数据集指纹：
  `40b81c39bbc181b18b9d83acece5d21c72246fef03cf006b607da954f679dea5`。

这组本地文件用于端到端验证，默认不纳入 Git。当前没有人工 `confirmed` 标注，
也没有人工复核者填写 `human_review.pending.json`，因此仍不能报告真实检索指标
或把自动核验称为人工验证。

## 测试

```powershell
pytest                      # 默认：全部离线，无需任何密钥
pytest -m live              # 额外跑真实 API 调用（需密钥 + ENABLE_LIVE_TESTS=1）
ruff format --check .       # 格式检查
ruff check .                # 静态检查
```

## 设计说明

### 1. 为什么配置要集中解析

业务代码里散落的 `os.environ.get("...")` 有三个问题：默认值无处维护、缺失时只能
在调用点崩溃、密钥容易顺手写进日志。因此所有配置都由 `Settings` 一层收口：

* **分层覆盖**（显式参数/环境变量 > `.env` > 供应商预设）让“换一家供应商”变成改一个变量，
  而不是改代码；
* **快速失败**：供应商不存在、缺 Key、缺 Base URL、超时值非法，都在启动阶段抛出带修复
  建议的 `ConfigError`，而不是等到第一次调用模型；
* **密钥不参与 repr**：`Settings.api_key` 是 `SecretStr`，`ResolvedLLMConfig.api_key`
  标记 `repr=False`，另有 `redacted()` 供日志使用。测试里对此有专门断言。

### 2. 为什么 Provider 要抽象成可替换

上层需要的是“给我一次带工具的对话结果”，而不是“某个厂商的 HTTP 细节”。因此：

* 上层只依赖 `LLMProvider` 契约与 `llm/types.py` 里的领域类型；
* 供应商差异（请求构造、错误码语义、响应结构）只存在于方言实现里，
  新增供应商 = 加一个方言实现 + 在注册表登记；
* **能力声明与实测分离**：预设里的“支持工具调用”只是文档声明，
  真实结论一律以 `probe-tooling` 的实测响应为准（`supported` / `unsupported` /
  `inconclusive` 三态，网络故障不会被伪造成“不支持”）；
* **依赖可注入**：Provider 接受外部 `httpx.AsyncClient`，并只关闭自己创建的客户端。

### 3. 为什么测试要能脱离真实密钥

单元测试的价值在于“随时可跑、结果确定”。如果测试依赖真实 Key，就会带来三个后果：
CI 无法运行、成本与额度受限、结论受网络波动影响。因此测试做了三层隔离：

1. **环境隔离**：自动清理进程内的 `RESEARCHPILOT_*` 与 `*_API_KEY`；
2. **文件隔离**：把工作目录切到临时目录，避免读到开发者真实的 `.env`；
3. **传输隔离**：用 `httpx.MockTransport` 替换 HTTP 传输层——这样
   **真实的请求构造、重试、错误归类、响应解析代码路径都被覆盖**，但一次网络调用都不发。

真实调用并没有被放弃，而是被隔离成 `tests/test_live_api.py`（`-m live` 才收集，
且需显式开启开关），用于捕捉 mock 覆盖不到的失败模式：鉴权、限流、能力差异。

## 阶段五：证据驱动分析、核验与复现可行性

| 能力 | 状态 |
| --- | --- |
| 全文优先分析（按研究问题 + 章节覆盖挑选段落） | 已完成 |
| 结论级证据状态 `supported` / `inferred` / `unknown` | 已完成 |
| 结论—段落锚点关联与逐字摘录 | 已完成 |
| 论文/段落存在性、页码与章节一致性核验 | 已完成 |
| 摘要/全文摘录一致性核验 | 已完成 |
| 数值是否出现在被引证据中的核验 | 已完成 |
| 结论越界、证据冲突、语义支持风险标记 | 已完成 |
| 已验证/无效/不匹配/需复核引用分类 | 已完成 |
| 12 维结构化复现评估与信息来源分级 | 已完成 |
| Markdown / JSON 报告中的证据分层 | 已完成 |

### 分析数据流

```text
plan_research
  → retrieve_papers
  → fetch_fulltext（下载/解析 + 选择分析证据段落）
  → analyze_papers / assess_reproduction（并行）
  → aggregate_results
  → verify_evidence
  → generate_report
```

没有新增重复节点：`fetch_fulltext` 在现有职责内同时产出
`evidence_paragraphs`，供分析与复现评估复用。选取策略先执行配置的
`keyword` / `bm25` / `vector` / `hybrid` 检索，再补入 Abstract、Introduction、
Related Work、Method、Experiments、Results、Discussion、Conclusion 的代表段落；
检索通道失败时会记录结构化告警并回退到关键词选取。

### 结论与证据

`PaperAnalysis` 保留原有字段，并新增：

* `research_background`、`prior_work_limitations`；
* `architecture`、`key_components`；
* `datasets`、`experimental_setup`、`evaluation_metrics`；
* `main_results`、`ablation_studies`、`unanswered_questions`；
* `analyzed_paragraph_ids`；
* `claims: list[AnalysisClaim]`。

每条 `AnalysisClaim` 包含 `category`、`statement`、`status` 和
`evidence_refs`。`evidence_refs` 复用现有紧凑锚点：

* 全文段落：`paper_id#paragraph_id`；
* 摘要/题录：`paper_id`、`source_url` 或 `doi`；
* `evidence_details` 继续保存 `section`、`page_start`、`page_end` 和逐字
  `quote`，不另建一套引用模型。

### 核验规则

确定性检查负责：

1. 引用的论文和段落是否存在；
2. 段落章节与页码是否和引用记录一致；
3. 摘录是否逐字出现在对应段落/摘要中；
4. 结论引用的锚点是否有结构化证据；
5. 结论中的数值是否出现在被引证据中；
6. 是否出现“所有/始终/首次/证明”等缺乏证据支撑的概括；
7. 同一论文的结果结论是否出现不一致指标值；
8. 复现评估是否把未检查的代码访问性写成事实。

模型复核只判断语义支持、越界与冲突，**不能覆盖**确定性的无效引用或摘录不匹配。
字符串可定位只说明引用存在，结论会先标为 `needs_human_review`；只有模型复核给出
`verified` 后才进入已验证集合。模型自述的 `passed=true` 也会被重新计算：

```text
passed = 无高危问题
         且 无 requires_rework
         且 无待语义复核结论
         且 无证据冲突
```

`VerificationResult` 分别保存：

* `verified_citations` / `invalid_citations` / `mismatched_citations`；
* `needs_review_citations`；
* `claim_verifications`；
* `insufficient_evidence_claims`；
* `needs_human_review_claims`；
* 原有 `issues`、`unsupported_claims`、`missing_evidence` 与执行轨迹。

### 复现评估维度

`ReproductionAssessment` 保留原字段，并新增 12 个维度的
`ReproductionItem`：代码、数据集、环境、架构、训练/验证/测试流程、指标、
硬件、计算资源、工程风险、最小复现范围、比较控制变量、未确认信息。

每个维度的 `provenance` 只能是：

| 取值 | 报告标签 | 含义 |
| --- | --- | --- |
| `paper` | 论文明确提供 | 论文材料直接说明 |
| `external_source` | 外部来源 | 代码仓库或官方文档；当前流程未自动读取 |
| `estimated` | 估计（非事实） | 根据现有信息作出的估计 |
| `unverified` | 尚未核实 | 未确认的信息 |

代码链接只表示“元数据中存在链接”，不表示匿名可访问；数据集许可不明确时列为风险，
不会自动假定可下载。训练时间、显存和性能数字若没有原文或外部证据支持，不会被标成已确认。

### 测试夹具与报告

阶段五测试使用 `tests/stage5_fixture.py` 与 `tests/fixtures/stage5/README.md`
中的人工夹具，论文标题固定以 `[TEST FIXTURE ONLY]` 开头。夹具不进入
`eval_data/real/`，也不代表真实论文或真实评估结果。

生成完整离线验收报告：

```powershell
$env:TEMP = (Resolve-Path .tmp\pytest-temp).Path
$env:TMP = $env:TEMP
python -m pytest tests/test_stage5_evidence_analysis.py
```

端到端测试会同时验证 Markdown 报告、JSON 可序列化、证据分层、复现来源标签与
无网络/无 API Key 运行。

本仓库保存了一份由该夹具实际生成的工程验收样例：

* `reports/stage5_fixture_validation_report.md`
* `reports/stage5_fixture_validation_result.json`

这两份文件只证明工作流能够产出可追溯报告，**不代表真实论文分析质量**。

## 已知限制

* 目前只实现了 **OpenAI 兼容** 一种线上方言 + **echo** 离线替身。
  Anthropic Messages API 等非兼容方言尚未实现（接口已预留，见“扩展方式”）。
* 未实现流式输出（`stream=False`）、JSON mode、多模态输入。
* 预设中的默认模型名来自编写时的公开文档，**未逐一在线核实**，可能过期。
* 工具调用能力探测只覆盖“单轮、单工具、`tool_choice=auto`”这一条最小路径，
  不代表并行工具调用、强制指定工具等进阶能力。
* 健康检查依赖 `/models` 端点，端点缺失时会退化为一次 `max_tokens=1` 的对话
  （该路径会产生一次极小的计费调用）。
* **论文元数据检索**仍是关键词启发式（中文二元组 + 极小中英对照表 +
  标题/关键词/摘要加权）；全文段落已支持 `vector` / `bm25` / `hybrid`，
  但论文候选集的召回仍可能受这层启发式影响。
* **BM25 不理解语义同义词**：它只匹配词项；`automobile` 不会自动匹配 `car`。
  当前分词以英文为主，中文查询在 `bm25` 模式下通常会得到空词项。
* **hybrid 会加载 BGE 模型**：它比 `keyword` / `bm25` 多一次模型加载与两路检索；
  首次使用还需下载模型。单路异常会显式报错，不会返回伪造的空结果。
* **RRF 是无权重版本**：BM25 与向量两路贡献相同，没有学习排序或可训练权重；
  `--rrf-k` 与 `--candidate-k` 是仅有的两个混合检索调节项。
* **全文解析只提取文本**：表格、公式、图片与脚注没有结构化解析；
  扫描版 PDF 无文本层时标记 `empty_text`，本阶段不做 OCR。
* **段落切分是启发式的**：按标题行与句末断段，可能把一段拆成多段，
  也可能把小标题并入正文。`paragraph_id` 在同一次解析内稳定，但不保证跨版本一致。
* **页码是 PDF 页面序号**，不等于期刊页码。
* PDF 缓存只校验 `%PDF-` 魔数与可解析性，不校验是否与最新版本一致；
  需要强制刷新时删除缓存目录或调用 `force=True`。
* **BGE 默认模型是英文的**（`bge-small-en-v1.5`）：中文查询的语义召回会明显变弱；
  中文场景需要先把查询转成英文，或换成多语言模型。
* 向量/混合模式首次使用需要下载模型（约 130MB）；`sentence-transformers` + `torch`
  会让虚拟环境增大约 1–2GB。`keyword` / `bm25` 模式不加载这些依赖。
* 单次检索限定在当前文档快照。磁盘可保留不同快照的向量缓存，供相同语料的后续任务复用。
* `IndexFlatIP` 是暴力检索，段落数上千时仍可接受，但不适合百万级语料。
* `--source arxiv` 可读取元数据与摘要，并按 `--fulltext auto` 下载/解析带
  `pdf_url` 的论文；arXiv 不覆盖全部出版物，“未检索到”不代表领域内没有相关论文。
* `--source mock` 的论文数据是**模拟数据**（`example.invalid`），不能当作真实文献。
* arXiv 对同一 IP 有频率限制，常见 `HTTP 429`；被限流时工作流会明确失败，不会伪造结果。
* 报告由模板渲染，不经过模型润色，因此语言朴素但结构稳定、免责声明不会被漏掉。
* 返工只重跑分析/评估，不会重新检索；检索本身的问题需要换查询或换数据源。
* `MemorySaver` 仅提供进程内状态保存，重启后不可恢复。
* **本地真实试点已存在，但没有人工相关性标注**：真实 PDF 与段落数据默认被
  `.gitignore` 忽略；五个问题不产生 Hit@K / MRR / Recall@K。合成结果不能代替
  真实结论，自动核验也不能代替人工复核。
* 真实评估的 PDF 哈希只有在 `pdf_path` 指向本地文件时才会重新计算比对；
  若只提供 `pdf_sha256`，报告能记录哈希，但无法证明当前 PDF 内容仍一致。
* 标注需要人工复核；本阶段没有标注 UI、主动学习或自动生成真值的流程。
* `eval_data/real/*` 默认不进入 Git，共享真实数据前必须确认许可与再分发范围。
* 阶段五的语义支持判断依赖模型复核；离线模式使用确定性规则替身，
  只能验证流程，不能代表真实模型的语义判断质量。
* 当前不会访问代码仓库、数据集页面或许可证文本；代码/数据的“可访问性”和
  许可状态默认只能是未核实或风险项。
* 证据冲突检测是保守启发式，只对同类型结果结论中的同名指标做数值比较；
  不同数据集、数据划分和统计口径仍需人工判断。
* 模型复核失败时只执行确定性核验，报告中的未复核结论会保留，
  不会因为降级路径而自动标记为已验证。
* 阶段五没有实现 OCR、表格/公式结构解析、跨论文因果推断、自动运行外部代码
  或自动申请受限数据集。
* 阶段六只验证一篇论文、一种检索模式与五个模板问题；这足以检查端到端链路，
  但不足以估计领域性能，也不构成人工相关性标注。
* `real-run --mode live` 的实际语义核验仍依赖模型与确定性规则。模型输出被
  `max_tokens` 截断、JSON 结构不合法或引用语义不匹配时，会在报告与 JSON 中
  保留错误类别，不会自动改写为通过。

### 扩展方式

新增一个供应商或方言：

```python
# 1) 新方言：继承 LLMProvider 并实现 chat()
class MyDialectProvider(LLMProvider):
    dialect = "my_dialect"
    ...


# 2) 注册
from researchpilot.llm.registry import register_dialect

register_dialect("my_dialect", MyDialectProvider)

# 3) 在 config.PRESETS 里加一条预设，指向该 dialect
```

## 阶段四 B 实现备注

* BM25 使用 `rank_bm25` 的 **BM25L** 变体。选择它而不是 `BM25Okapi` 的原因：
  Okapi 的 IDF 在“两段语料、一个词只出现在一段”这类极小语料上会退化为 0，
  精确命中也不得分；BM25L 的 IDF 始终为正，更适合按论文/段落过滤的小规模检索。
* RRF 保持无权重：没有学习排序、没有可训练权重，也没有把 BM25 与余弦分数直接相加。
* 段落更新时，BM25 与 FAISS 都在同一次 `FullTextService.prepare()` 中从同一批
  `usable` 段落重建；任一索引失败会记录到 `index_errors`，并在实际检索时显式报错。
* 合成评估只能说明“在这 8 个段落、6 个查询上的管线行为”，不能外推为真实论文性能。

后续阶段（四 C）更值得优先做的是：引入有明确许可与标注规则的真实论文段落评估集、
补充查询重写或多语言检索，并在真实评估集上再判断是否需要 Cross-Encoder 重排序；
长期索引与远程向量数据库仍不是当前瓶颈。

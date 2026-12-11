"""Streamlit 页面实现。

页面只负责输入、展示与交互；工作流调用和报告落盘位于
``researchpilot.web.services``，业务逻辑不依赖 Streamlit。
"""

from __future__ import annotations

import asyncio
import html
import json
from pathlib import Path
from typing import Any

import streamlit as st

from researchpilot.config import load_settings
from researchpilot.findings import (
    CLAIM_CATEGORY_LABELS,
    EVIDENCE_SOURCE_LABELS,
    PENDING_VERDICT_LABEL,
    ClaimFinding,
    EvidenceFinding,
    read_findings,
)
from researchpilot.schemas import VerificationResult
from researchpilot.web.history import ReportCatalog, ReportEntry, TaskHistory, TaskRecord
from researchpilot.web.presentation import (
    citation_verdict_display,
    claim_status_display,
    claim_verdict_display,
    pdf_status_display,
    pop_pending_submission,
    queue_pending_submission,
    safe_http_url,
    task_status_display,
    verification_overview,
)
from researchpilot.web.services import (
    ResearchRequest,
    ResearchRequestError,
    ResearchService,
    RunServiceResult,
    build_system_status,
    sanitize_error_message,
)

PAGES = ("研究工作台", "论文浏览", "研究结果", "报告中心", "系统状态与配置")

CSS = """
<style>
:root {
  --rp-border: #dbe3ef;
  --rp-muted: #64748b;
  --rp-blue: #2563eb;
}
.block-container {
  max-width: 1280px;
  padding-top: 2rem;
  padding-bottom: 4rem;
}
[data-testid="stSidebar"] {
  border-right: 1px solid var(--rp-border);
}
.rp-kicker {
  color: var(--rp-blue);
  font-size: .78rem;
  font-weight: 700;
  letter-spacing: .10em;
  text-transform: uppercase;
  margin-bottom: .25rem;
}
.rp-subtitle {
  color: var(--rp-muted);
  font-size: 1rem;
  margin-top: -.4rem;
  margin-bottom: 1.4rem;
}
.rp-chip {
  display: inline-block;
  border-radius: 999px;
  padding: .18rem .62rem;
  font-size: .76rem;
  font-weight: 650;
  border: 1px solid transparent;
  margin: .08rem 0;
}
.rp-chip.passed { color: #166534; background: #ecfdf3; border-color: #bbf7d0; }
.rp-chip.failed { color: #b42318; background: #fff1f0; border-color: #fecaca; }
.rp-chip.pending { color: #92400e; background: #fffbeb; border-color: #fde68a; }
.rp-chip.running { color: #1d4ed8; background: #eff6ff; border-color: #bfdbfe; }
.rp-chip.muted { color: #475569; background: #f1f5f9; border-color: #e2e8f0; }
.rp-meta { color: var(--rp-muted); font-size: .88rem; }
div[data-testid="stMetric"] {
  background: rgba(255, 255, 255, .78);
  border: 1px solid var(--rp-border);
  border-radius: 12px;
  padding: .6rem .8rem;
}
</style>
"""


def _chip(label: str, tone: str) -> str:
    safe_tone = tone if tone in {"passed", "failed", "pending", "running", "muted"} else "muted"
    return f'<span class="rp-chip {safe_tone}">{html.escape(str(label), quote=True)}</span>'


def _show_chip(label: str, tone: str) -> None:
    st.markdown(_chip(label, tone), unsafe_allow_html=True)


def _project_root(value: str | Path) -> Path:
    return Path(value).expanduser().resolve()


def _load_settings(root: Path):
    env_file = root / ".env"
    return load_settings(env_file if env_file.is_file() else None)


def _page_header(title: str, subtitle: str, kicker: str = "RESEARCHPILOT") -> None:
    st.markdown(f'<div class="rp-kicker">{html.escape(kicker)}</div>', unsafe_allow_html=True)
    st.title(title)
    st.markdown(f'<div class="rp-subtitle">{html.escape(subtitle)}</div>', unsafe_allow_html=True)


def _task_label(task: TaskRecord) -> str:
    label, _ = task_status_display(task.status)
    query = task.query.strip() or "（无研究问题）"
    return f"{query[:48]} · {label} · {task.started_at[:16]}"


def _task_result(history: TaskHistory, task_id: str | None) -> dict[str, Any] | None:
    if not task_id:
        return None
    try:
        return history.load_result(task_id)
    except (OSError, ValueError):
        return None


def _task_selector(
    history: TaskHistory,
    *,
    key: str,
    with_results_only: bool = True,
) -> TaskRecord | None:
    tasks = history.list_tasks()
    if with_results_only:
        tasks = [task for task in tasks if task.json_path]
    if not tasks:
        st.info("还没有可查看的 Web 任务。请先在“研究工作台”发起一次研究。")
        return None
    by_id = {task.task_id: task for task in tasks}
    preferred = st.session_state.get("selected_task_id")
    options = [task.task_id for task in tasks]
    index = options.index(preferred) if preferred in by_id else 0
    selected = st.selectbox(
        "选择任务",
        options,
        index=index,
        format_func=lambda task_id: _task_label(by_id[task_id]),
        key=key,
    )
    st.session_state["selected_task_id"] = selected
    return by_id[selected]


def _authors(paper: dict[str, Any]) -> str:
    names = [str(item) for item in paper.get("authors") or [] if str(item).strip()]
    return "、".join(names) if names else "数据源未提供作者信息"


def _abstract_text(paper: dict[str, Any]) -> str:
    return str(paper.get("abstract") or "").strip() or "数据源未提供摘要。"


def _list_text(items: Any, *, empty: str = "现有材料未提供") -> str:
    values = [str(item).strip() for item in (items or []) if str(item).strip()]
    return "；".join(values) if values else empty


def _render_research_form(settings) -> None:
    source_options = ["arxiv", "mock"]
    source_default = settings.paper_source if settings.paper_source in source_options else "arxiv"
    retrieval_options = ["keyword", "bm25", "vector", "hybrid"]
    retrieval_default = (
        settings.retrieval_mode if settings.retrieval_mode in retrieval_options else "keyword"
    )
    fulltext_options = ["auto", "off"]
    fulltext_default = (
        settings.fulltext_mode if settings.fulltext_mode in fulltext_options else "auto"
    )
    max_papers_cap = max(1, min(int(settings.arxiv_max_results), 100))
    default_max_papers = min(8, max_papers_cap)

    with st.form("research_form"):
        query = st.text_area(
            "研究主题或研究问题",
            placeholder="例如：How do temporal features improve wildfire smoke detection?",
            height=120,
            help="问题会交给现有研究规划 Agent；页面加载不会自动调用模型。",
        )
        first, second, third = st.columns(3)
        with first:
            source = st.selectbox(
                "论文来源",
                source_options,
                index=source_options.index(source_default),
                format_func=lambda value: {
                    "arxiv": "arXiv（真实论文）",
                    "mock": "Mock（本地模拟数据）",
                }[value],
            )
        with second:
            mode = st.selectbox(
                "工作流模式",
                ["offline", "live"],
                index=0,
                format_func=lambda value: {
                    "live": "Live（真实模型）",
                    "offline": "Offline（确定性替身）",
                }[value],
                help="与 CLI 默认一致，Offline 不读取密钥、不调用真实模型。",
            )
        with third:
            max_papers = st.slider(
                "最大论文数",
                min_value=1,
                max_value=max_papers_cap,
                value=default_max_papers,
            )

        fourth, fifth = st.columns(2)
        with fourth:
            retrieval = st.selectbox(
                "全文段落检索",
                retrieval_options,
                index=retrieval_options.index(retrieval_default),
                format_func=lambda value: {
                    "keyword": "Keyword（关键词）",
                    "bm25": "BM25",
                    "vector": "Vector（BGE + FAISS）",
                    "hybrid": "Hybrid（BM25 + BGE + RRF）",
                }[value],
            )
        with fifth:
            fulltext = st.selectbox(
                "PDF 全文",
                fulltext_options,
                index=fulltext_options.index(fulltext_default),
                format_func=lambda value: {
                    "auto": "自动获取并解析",
                    "off": "关闭，仅用标题与摘要",
                }[value],
            )

        with st.expander("高级参数", expanded=False):
            row1, row2, row3 = st.columns(3)
            with row1:
                paragraphs = st.slider("每篇全文段落数", 1, 30, 10)
                retries = st.slider("证据返工上限", 0, 3, 1)
            with row2:
                candidate_k = st.number_input(
                    "Hybrid 候选池大小",
                    min_value=5,
                    max_value=100,
                    value=max(5, min(int(settings.retrieval_candidate_k), 100)),
                )
                model_calls = st.slider("模型调用预算", 4, 80, 24)
            with row3:
                rrf_k = st.number_input(
                    "RRF 常数 k",
                    min_value=0,
                    max_value=1000,
                    value=max(0, min(int(settings.rrf_k), 1000)),
                )
                timeout = st.slider("工作流时长上限（秒）", 30, 600, 120, step=30)

        submitted = st.form_submit_button("开始研究", type="primary", use_container_width=True)

    if submitted:
        request = ResearchRequest(
            query=query,
            mode=mode,
            source=source,
            retrieval=retrieval,
            max_papers=max_papers,
            fulltext=fulltext,
            fulltext_paragraphs=paragraphs,
            rrf_k=int(rrf_k),
            candidate_k=int(candidate_k),
            max_retries=retries,
            max_model_calls=model_calls,
            max_seconds=float(timeout),
        )
        try:
            request.validate()
        except ResearchRequestError as exc:
            st.error(str(exc))
        else:
            if retrieval in {"bm25", "vector", "hybrid"} and fulltext == "off":
                st.warning("当前检索模式需要全文段落，但全文获取已关闭；结果将退回摘要范围。")
            if queue_pending_submission(st.session_state, request.to_public_dict()):
                st.rerun()
            else:
                st.info("已有待执行任务，本次提交未重复入队。")


def _execute_pending(service: ResearchService) -> None:
    payload = pop_pending_submission(st.session_state)
    if payload is None:
        return
    request = ResearchRequest.from_mapping(payload)
    with st.status("Agent 工作流正在运行", expanded=True) as status:
        st.write("正在检索论文、执行论文分析与复现评估，并按配置获取全文和核验证据。")
        st.caption("首次运行向量检索可能需要加载 BGE 模型；请保持页面打开。")
        try:
            outcome = asyncio.run(service.run(request))
        except Exception as exc:
            status.update(label="运行失败", state="error", expanded=True)
            st.error(f"无法启动研究工作流：{type(exc).__name__}: {sanitize_error_message(exc)}")
            return

        if outcome.error:
            status.update(label="任务失败", state="error", expanded=True)
            st.error(outcome.error)
        elif outcome.task.status == "completed":
            status.update(label="研究完成，结果已保存", state="complete", expanded=False)
        elif outcome.task.status == "timed_out":
            status.update(label="研究超时，已保存当前结果", state="error", expanded=True)
        else:
            status.update(label="工作流已结束，但未成功完成", state="error", expanded=True)

    st.session_state["selected_task_id"] = outcome.task.task_id
    _render_run_outcome(outcome)


def _render_run_outcome(outcome: RunServiceResult) -> None:
    task = outcome.task
    label, tone = task_status_display(task.status)
    _show_chip(label, tone)
    st.caption(f"任务 ID：`{task.task_id}` · 输出目录：`{task.output_dir}`")
    for warning in outcome.warnings:
        st.warning(warning)
    if outcome.error:
        return
    workflow = outcome.workflow
    if workflow is None:
        st.error("工作流没有返回可展示结果。")
        return
    state = workflow.state if isinstance(workflow.state, dict) else {}
    papers = list(state.get("papers") or [])
    analyses = list(state.get("paper_analyses") or [])
    verification = verification_overview(read_findings(state))
    metric1, metric2, metric3 = st.columns(3)
    metric1.metric("工作流状态", workflow.status)
    metric2.metric("论文 / 分析", f"{len(papers)} / {len(analyses)}")
    metric3.metric("证据核验", verification["label"])
    if task.status == "timed_out":
        st.warning("工作流已达到时长上限。")
    elif not papers:
        st.info("本次没有检索到论文；工作流没有用虚构论文填充结果。")
    if task.report_path:
        st.caption("Markdown 与 JSON 结果已写入任务历史，可在“研究结果”或“报告中心”查看。")
        with st.expander("快速预览 Markdown 报告", expanded=False):
            st.markdown(workflow.report_markdown, unsafe_allow_html=False)


def _render_workbench(settings, service: ResearchService) -> None:
    _page_header(
        "研究工作台",
        "配置参数并启动现有多 Agent 工作流；结果自动保存到本地任务历史。",
    )
    _render_research_form(settings)
    _execute_pending(service)

    st.divider()
    st.subheader("最近任务")
    tasks = service.list_tasks()
    if not tasks:
        st.caption("还没有任务记录。")
        return
    rows = []
    for task in tasks[:12]:
        status_label, _ = task_status_display(task.status)
        rows.append(
            {
                "任务 ID": task.task_id,
                "类型": task.task_type,
                "研究问题": task.query,
                "状态": status_label,
                "开始时间": task.started_at,
                "结束时间": task.ended_at or "—",
            }
        )
    st.dataframe(rows, use_container_width=True, hide_index=True)


def _render_papers(history: TaskHistory) -> None:
    _page_header("论文浏览", "查看任务实际检索到的论文、PDF 状态与已有分析。")
    task = _task_selector(history, key="papers_task")
    if task is None:
        return
    result = _task_result(history, task.task_id)
    state = (result or {}).get("state") or {}
    papers = list(state.get("papers") or [])
    findings_by_paper = {paper.paper_id: paper for paper in read_findings(state).papers}
    fulltext_status = state.get("fulltext_status") or {}
    if not papers:
        st.info("该任务没有论文结果。")
        return

    for index, paper in enumerate(papers, start=1):
        paper_id = str(paper.get("paper_id") or "")
        with st.container(border=True):
            st.subheader(f"{index}. {paper.get('title') or '未提供标题'}")
            st.caption(
                f"{_authors(paper)} · {paper.get('year') or '年份未知'} · "
                f"{paper.get('source') or '来源未知'}"
            )
            pdf_label, pdf_tone = pdf_status_display(fulltext_status, paper_id)
            _show_chip(pdf_label, pdf_tone)
            findings = findings_by_paper.get(paper_id)
            if findings and findings.claims:
                _show_chip("已有结论记录", "passed")
            else:
                _show_chip("暂无结论记录", "pending")
            links = []
            source_url = safe_http_url(paper.get("source_url"))
            pdf_url = safe_http_url(paper.get("pdf_url"))
            if source_url:
                links.append(f"[论文来源]({source_url})")
            if pdf_url:
                links.append(f"[PDF]({pdf_url})")
            st.markdown(" · ".join(links) if links else "数据源未提供可访问链接。")
            with st.expander("摘要", expanded=False):
                st.write(_abstract_text(paper))

    st.divider()
    st.subheader("单篇论文详情")
    by_id = {str(paper.get("paper_id") or ""): paper for paper in papers}
    options = list(by_id)
    selected_id = st.selectbox(
        "选择论文",
        options,
        format_func=lambda paper_id: str(by_id[paper_id].get("title") or paper_id),
        key="paper_detail",
    )
    paper = by_id[selected_id]
    paper_findings = findings_by_paper.get(selected_id)
    st.write(f"**作者**：{_authors(paper)}")
    st.write(f"**年份**：{paper.get('year') or '数据源未提供'}")
    st.write(f"**论文 ID**：`{selected_id}`")
    if paper_findings:
        _render_claims(paper_findings.claims)
    else:
        st.info("该论文没有可展示的结构化分析。")


def _render_evidence(evidence: list[EvidenceFinding]) -> None:
    if not evidence:
        st.info("没有记录证据引用。")
        return
    for item in evidence:
        detail = item.reference
        checked = item.verification
        with st.container(border=True):
            st.text(item.anchor)
            if detail:
                location = [EVIDENCE_SOURCE_LABELS[detail.source_type]]
                if detail.section:
                    location.append(detail.section)
                if detail.page_start:
                    page = f"p.{detail.page_start}"
                    if detail.page_end and detail.page_end != detail.page_start:
                        page += f"–{detail.page_end}"
                    location.append(page)
                st.caption(" · ".join(location))
            _show_chip(*citation_verdict_display(checked.verdict if checked else None))
            if checked:
                st.caption(f"核验来源 {checked.source}")
                st.text(checked.reason)
            if detail and detail.quote:
                st.text(detail.quote)
            else:
                st.caption("该证据没有摘录文本。")


def _render_claims(claims: list[ClaimFinding]) -> None:
    if not claims:
        st.info("该分析没有返回结论级证据记录。")
        return
    for item in claims:
        claim = item.claim
        checked = item.verification
        with st.container(border=True):
            st.write(f"**{claim.claim_id} · {CLAIM_CATEGORY_LABELS[claim.category]}**")
            st.text(claim.statement)
            label, _ = claim_status_display(claim.status)
            st.caption(f"分析标记 {label}")
            if claim.evidence_refs:
                st.caption("证据锚点 " + "、".join(claim.evidence_refs))
            if checked:
                _show_chip(*claim_verdict_display(checked.verdict))
                st.caption(f"核验来源 {checked.source}")
                st.text(checked.reason)
            else:
                _show_chip(PENDING_VERDICT_LABEL, "pending")


def _render_reproduction(paper_id: str, state: dict[str, Any]) -> None:
    assessments = {
        str(item.get("paper_id")): item
        for item in state.get("reproduction_assessments") or []
        if isinstance(item, dict)
    }
    assessment = assessments.get(paper_id)
    if not assessment:
        st.info("没有可用的复现评估结果。")
        return
    st.write(f"**代码状态**：{assessment.get('code_availability') or '未知'}")
    st.write(f"**数据集状态**：{assessment.get('dataset_availability') or '未知'}")
    st.write(f"**算力需求**：{assessment.get('compute_requirements') or '论文未明确说明'}")
    st.write(f"**估计难度**：{assessment.get('estimated_difficulty') or 'unknown'}")
    dimensions = list(assessment.get("dimensions") or [])
    if dimensions:
        for item in dimensions:
            st.write(f"**{item.get('dimension') or 'unknown'}**：{item.get('summary') or '未提供'}")
            st.caption(
                f"信息来源：{item.get('provenance') or 'unverified'} · "
                f"证据：{_list_text(item.get('evidence_refs'), empty='无')}"
            )
    else:
        st.info("没有返回 12 维复现评估项。")
    st.write(f"**信息缺口**：{_list_text(assessment.get('unknowns'))}")
    st.write(f"**风险**：{_list_text(assessment.get('reproduction_risks'))}")
    st.write(f"**建议**：{assessment.get('recommendation') or '未提供'}")


def _render_verification_summary(verification: VerificationResult | None) -> None:
    with st.expander("机器核验明细", expanded=False):
        if verification is None:
            st.info("本次结果没有机器核验记录。")
            return
        st.write(f"**核验范围**：{verification.scope}")
        st.write(f"**是否建议返工**：{'是' if verification.retry_recommended else '否'}")
        st.write(f"**语义支持说明**：{verification.semantic_support_note}")
        st.write(
            f"**引用核验计数**：已验证 {len(verification.verified_citations)}，"
            f"无效 {len(verification.invalid_citations)}，"
            f"不匹配 {len(verification.mismatched_citations)}，"
            f"需复核 {len(verification.needs_review_citations)}"
        )
        if verification.issues:
            for issue in verification.issues:
                st.write(
                    f"**{issue.issue_type}** · {issue.paper_id or '—'} · "
                    f"{issue.severity} · {issue.description}"
                )
        else:
            st.info("没有返回核验问题记录。")
        st.write(f"**无来源断言**：{_list_text(verification.unsupported_claims)}")
        st.write(f"**缺失证据**：{_list_text(verification.missing_evidence)}")
        st.write(f"**需人工复核的结论**：{_list_text(verification.needs_human_review_claims)}")


def _render_results(history: TaskHistory) -> None:
    _page_header("研究结果", "按现有结构化 schema 展示分析、证据、复现信息与机器核验。")
    task = _task_selector(history, key="results_task")
    if task is None:
        return
    result = _task_result(history, task.task_id)
    if result is None:
        st.warning("该任务没有找到 result.json。")
        return
    state = result.get("state") or {}
    workflow_status = str(result.get("status") or task.workflow_status or "unknown")
    findings = read_findings(state)
    overview = verification_overview(findings)
    papers = list(state.get("papers") or [])
    findings_by_paper = {paper.paper_id: paper for paper in findings.papers}
    question = str(
        (state.get("research_plan") or {}).get("research_question")
        or state.get("user_query")
        or task.query
    )
    st.write(f"**研究问题**：{question}")
    snapshot = state.get("retrieval_snapshot")
    if snapshot:
        st.caption(f"检索快照 `{snapshot['snapshot_id']}`（{snapshot['paragraph_count']} 段）")
    metric1, metric2, metric3 = st.columns(3)
    metric1.metric("工作流状态", workflow_status)
    metric2.metric("论文数量", len(papers))
    metric3.metric("证据核验", overview["label"])
    _show_chip(overview["label"], overview["tone"])
    st.caption("机器核验用于辅助判断；本页面不把自动核验称为人工复核。")
    if overview["summary"]:
        st.write(overview["summary"])
    if not papers:
        if workflow_status == "timed_out":
            st.info("工作流在返回论文前已超时。当前报告可在报告中心查看。")
        else:
            st.info("本次没有检索到论文。失败报告与错误信息可在报告中心查看。")
        _render_verification_summary(findings.verification)
        return

    tabs = st.tabs([f"论文 {index}" for index in range(1, len(papers) + 1)])
    for tab, paper in zip(tabs, papers, strict=True):
        paper_id = str(paper.get("paper_id") or "")
        paper_findings = findings_by_paper.get(paper_id)
        with tab:
            st.subheader(str(paper.get("title") or paper_id))
            st.subheader("结论级证据")
            _render_claims(paper_findings.claims if paper_findings else [])
            st.divider()
            st.subheader("原文证据与核验状态")
            _render_evidence(paper_findings.evidence if paper_findings else [])
            st.divider()
            st.subheader("复现条件与信息缺口")
            _render_reproduction(paper_id, state)

    _render_verification_summary(findings.verification)
    with st.expander("运行轨迹与模型调用", expanded=False):
        trace = result.get("trace") or []
        if trace:
            st.dataframe(trace, use_container_width=True, hide_index=True)
        else:
            st.info("没有返回执行轨迹。")
        st.json(result.get("model_stats") or {})


def _report_label(entry: ReportEntry) -> str:
    title = (entry.query or entry.title or "未命名报告").replace("\n", " ")
    return f"{title[:64]} · {entry.generated_at[:16]}"


def _render_reports(catalog: ReportCatalog) -> None:
    _page_header("报告中心", "浏览和下载实际落盘的 Markdown/JSON 文件，不临时生成报告。")
    reports = catalog.list_reports()
    if not reports:
        st.info("报告目录中还没有 Markdown 报告。")
        return
    by_id = {entry.report_id: entry for entry in reports}
    selected = st.selectbox(
        "选择报告",
        list(by_id),
        format_func=lambda report_id: _report_label(by_id[report_id]),
        key="report_choice",
    )
    entry = by_id[selected]
    st.subheader(entry.title)
    if entry.task_id:
        status_label = (
            task_status_display(entry.task_status or "")[0] if entry.task_status else "未知"
        )
        st.write(f"**任务 ID**：`{entry.task_id}`")
        st.write(f"**任务状态**：{status_label}")
    else:
        st.info("该文件没有对应的 Web 任务元数据，是报告目录中已有的文件报告。")
    st.write(f"**研究问题**：{entry.query or '元数据未提供'}")
    st.write(f"**{entry.generated_at_source}**：{entry.generated_at}")

    markdown_bytes = catalog.read_bytes(entry.markdown_relative_path)
    json_bytes = catalog.read_bytes(entry.json_relative_path) if entry.json_relative_path else None
    download1, download2 = st.columns(2)
    download1.download_button(
        "下载 Markdown",
        data=markdown_bytes,
        file_name=Path(entry.markdown_relative_path).name,
        mime="text/markdown",
        use_container_width=True,
    )
    if json_bytes is not None and entry.json_relative_path:
        download2.download_button(
            "下载 JSON",
            data=json_bytes,
            file_name=Path(entry.json_relative_path).name,
            mime="application/json",
            use_container_width=True,
        )
    else:
        download2.button("该报告没有配对 JSON", disabled=True, use_container_width=True)

    with st.container(height=720, border=True):
        st.markdown(markdown_bytes.decode("utf-8"), unsafe_allow_html=False)
    if json_bytes is not None:
        with st.expander("查看 JSON 内容", expanded=False):
            try:
                st.json(json.loads(json_bytes.decode("utf-8")))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                st.error(f"JSON 无法解析：{exc}")


def _render_system(settings, root: Path) -> None:
    _page_header("系统状态与配置", "只显示配置是否存在，不显示任何密钥值。")
    status = build_system_status(settings, root)
    first, second, third = st.columns(3)
    first.metric("模型配置", "完整" if status.config_ok else "需要处理")
    second.metric("后端初始化", "正常" if status.backend_ok else "失败")
    third.metric("向量索引", "存在" if status.index_exists else "未建立")

    st.subheader("模型配置")
    st.write(f"**Provider**：`{status.provider}`")
    st.write(f"**Model**：`{status.model or '未解析'}`")
    st.write(f"**Base URL**：`{status.base_url or '未配置'}`")
    key_state = (
        "无需配置"
        if not status.api_key_required
        else ("已配置（值已隐藏）" if status.api_key_configured else "未配置")
    )
    st.write(f"**API Key**：{key_state}")
    if status.api_key_envs:
        st.caption("可通过以下变量提供密钥：" + "、".join(status.api_key_envs))
    if status.config_error:
        st.error(f"配置检查失败：{status.config_error}")
        st.info("请修改项目根目录 `.env` 或系统环境变量后重新读取配置。不要在本页面输入密钥。")
    else:
        st.success("模型配置解析成功。此检查不代表已发起真实模型请求。")

    st.subheader("后端与规范")
    st.write(f"**论文来源**：`{status.paper_source}`")
    st.write(f"**检索模式**：`{status.retrieval_mode}`")
    st.write(f"**全文模式**：`{status.fulltext_mode}`")
    if status.backend_ok:
        st.success("研究工作流模块与论文数据源可初始化。")
    else:
        st.error(f"后端初始化失败：{status.backend_error or '未知错误'}")

    st.subheader("目录")
    path_rows = [
        {"项目": "Web 任务与报告", "路径": status.output_dir},
        {"项目": "PDF 缓存", "路径": status.pdf_cache_dir},
        {"项目": "向量索引", "路径": status.index_dir},
    ]
    st.dataframe(path_rows, use_container_width=True, hide_index=True)
    if st.button("重新读取配置"):
        st.rerun()


def run_app(project_root: str | Path) -> None:
    st.set_page_config(
        page_title="ResearchPilot 研究工作台",
        page_icon="📚",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CSS, unsafe_allow_html=True)
    root = _project_root(project_root)
    settings = _load_settings(root)
    history = TaskHistory(root / "reports" / "web_tasks")
    catalog = ReportCatalog(root / "reports")
    service = ResearchService(settings, history)

    with st.sidebar:
        st.markdown("## ResearchPilot")
        st.caption("多 Agent 论文研究工作台")
        page = st.radio("导航", PAGES, label_visibility="collapsed", key="nav_page")
        st.divider()
        tasks = service.list_tasks()
        st.caption(f"任务记录：{len(tasks)} 条")
        running = sum(1 for task in tasks if task.status == "running")
        if running:
            st.caption(f"运行中：{running} 条（同步执行，请保持页面打开）")
        st.caption("报告保存在项目 `reports/` 目录。")

    if page == "研究工作台":
        _render_workbench(settings, service)
    elif page == "论文浏览":
        _render_papers(history)
    elif page == "研究结果":
        _render_results(history)
    elif page == "报告中心":
        _render_reports(catalog)
    else:
        _render_system(settings, root)


__all__ = ["run_app"]

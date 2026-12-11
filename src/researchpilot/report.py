"""研究报告的 Markdown 渲染。

报告由模板生成而不是再调用一次模型，原因有三：

1. 模板能保证免责声明、数据来源和局限说明**不会**被模型漏掉；
2. 结构稳定，便于离线测试断言；
3. 少一次模型调用，直接降低成本。
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from researchpilot.findings import (
    CITATION_VERDICT_LABELS,
    CLAIM_CATEGORY_LABELS,
    CLAIM_STATUS_LABELS,
    CLAIM_VERDICT_LABELS,
    EVIDENCE_SOURCE_LABELS,
    PENDING_VERDICT_LABEL,
    PaperFindings,
    ResearchFindings,
    read_findings,
)
from researchpilot.schemas import VerificationResult

DISCLAIMER = (
    "> **数据来源声明**：本报告基于**本地模拟论文数据集**生成，"
    "所有 `source_url` 均指向不可解析的 `example.invalid` 域名。"
    "**这不是真实文献调研结果**，不得用于学术引用或事实判断。"
)

ARXIV_DISCLAIMER = (
    "> **数据来源声明**：论文元数据与摘要来自 **arXiv API**（真实数据）。"
    "本阶段**未下载或解析 PDF 全文**，方法分析与复现评估均是基于摘要的初步判断，"
    "不构成对论文全文的核实，请以原文为准。"
)

ARXIV_FULLTEXT_DISCLAIMER = (
    "> **数据来源声明**：论文元数据与摘要来自 **arXiv API**，部分 PDF 已解析为"
    "带页码的文本段落。全文解析未覆盖图表、公式和排版，证据核验也不等于人工复现，"
    "请以原文为准。"
)

TEST_FIXTURE_DISCLAIMER = (
    "> **测试夹具声明**：本报告使用 `[TEST FIXTURE ONLY]` 标记的人工测试论文与段落，"
    "仅验证 ResearchPilot 的工程流程、证据定位与报告渲染。"
    "它不代表真实论文分析质量、真实检索效果或任何学术结论。"
)

_MAX_ITEMS = 8
_PROVENANCE_LABELS = {
    "paper": "论文明确提供",
    "external_source": "外部来源",
    "estimated": "估计（非事实）",
    "unverified": "尚未核实",
}


def _cell(value: Any) -> str:
    text = "" if value is None else str(value)
    return text.replace("|", "\\|").replace("\n", " ").strip()


def _bullets(items: list[str], *, empty: str = "无", limit: int | None = _MAX_ITEMS) -> str:
    if not items:
        return f"- {empty}"
    return "\n".join(f"- {item}" for item in items[:limit])


def _disclaimer(
    papers: list[dict[str, Any]],
    *,
    source: str | None = None,
    fulltext_parsed: int = 0,
) -> str:
    sources = {str(paper.get("source") or "mock") for paper in papers}
    if "test_fixture" in sources:
        return TEST_FIXTURE_DISCLAIMER
    if source == "arxiv" or sources == {"arxiv"}:
        if fulltext_parsed:
            return ARXIV_FULLTEXT_DISCLAIMER
        return ARXIV_DISCLAIMER
    return DISCLAIMER


def _link(url: Any, label: str) -> str:
    text = str(url or "").strip()
    return f"[{label}]({text})" if text else "—"


def _authors_display(authors: Any) -> str:
    names = [str(name) for name in authors or [] if str(name).strip()]
    if not names:
        return "未提供"
    if len(names) <= 3:
        return "、".join(names)
    return "、".join(names[:3]) + f" 等 {len(names)} 人"


def _provenance_lines(paper: dict[str, Any], analysis: dict[str, Any] | None = None) -> list[str]:
    """每篇论文的来源与证据边界。"""
    source = str(paper.get("source") or "mock")
    lines = [
        f"- **作者**：{_cell(_authors_display(paper.get('authors')))}",
        f"- **来源**：`{_cell(source)}`（{'真实元数据' if source == 'arxiv' else '模拟数据'}）",
    ]
    if paper.get("published_date"):
        lines.append(f"- **发布时间**：{_cell(paper['published_date'])}")
    label = "arXiv ID" if source == "arxiv" else "论文 ID"
    lines.append(f"- **{label}**：`{_cell(paper.get('paper_id'))}`")
    if paper.get("categories"):
        lines.append("- **分类**：" + _cell("、".join(paper["categories"])))
    if paper.get("source_url"):
        lines.append(f"- **摘要页**：{paper['source_url']}")
    if paper.get("pdf_url"):
        lines.append(f"- **PDF**：{paper['pdf_url']}")
    basis = (analysis or {}).get("analysis_basis") or "abstract"
    analyzed_ids = list((analysis or {}).get("analyzed_paragraph_ids") or [])
    lines.append(
        f"- **当前分析依据**：全文段落节选 {len(analyzed_ids) or '若干'} 段"
        "（可追溯到页码；并非整篇排版、图表或公式核验）"
        if basis == "fulltext"
        else "- **当前分析依据**：仅基于标题与摘要；**未获取或解析全文**"
    )
    return lines


def _claim_lines(findings: PaperFindings) -> list[str]:
    if not findings.claims:
        return ["", "_没有结论级证据记录。_"]
    lines = [
        "",
        "**结论级证据状态**",
        "",
        "| 结论 ID | 类型 | 结论 | 分析标记 | 证据锚点 | 机器核验 | 核验理由 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for item in findings.claims:
        claim = item.claim
        checked = item.verification
        category = CLAIM_CATEGORY_LABELS[claim.category]
        verdict = CLAIM_VERDICT_LABELS[checked.verdict] if checked else PENDING_VERDICT_LABEL
        reason = f"{checked.reason}（{checked.source}）" if checked else "—"
        lines.append(
            f"| {_cell(claim.claim_id)} | {category} | {_cell(claim.statement)} | "
            f"{CLAIM_STATUS_LABELS[claim.status]} | "
            f"{_cell('；'.join(claim.evidence_refs) or '—')} | {verdict} | {_cell(reason)} |"
        )
    return lines


def _evidence_lines(findings: PaperFindings) -> list[str]:
    """把段落级证据渲染成可核对的条目。"""
    if not findings.evidence:
        return []
    lines = ["", "**证据引用与核验**", ""]
    for evidence in findings.evidence:
        detail = evidence.reference
        checked = evidence.verification
        verdict = CITATION_VERDICT_LABELS[checked.verdict] if checked else PENDING_VERDICT_LABEL
        location: list[str] = []
        if detail:
            location.append(EVIDENCE_SOURCE_LABELS[detail.source_type])
            if detail.section:
                location.append(detail.section)
            if detail.page_start:
                page = f"p.{detail.page_start}"
                if detail.page_end and detail.page_end != detail.page_start:
                    page += f"–{detail.page_end}"
                location.append(page)
        location.append(verdict)
        quote = ""
        if detail and detail.quote:
            label = (
                "原文证据摘录"
                if detail.source_type == "fulltext" and checked and checked.verdict == "verified"
                else "引用摘录"
            )
            quote = f" {label}：「{_cell(detail.quote)}」"
        lines.append(f"- `{_cell(evidence.anchor)}`（{_cell(' · '.join(location))}）{quote}")
        if checked:
            lines.append(f"  - {_cell(checked.reason)}（{checked.source}）")
    return lines


def _fulltext_stats(fulltext_status: dict[str, Any]) -> dict[str, int]:
    entries = list(fulltext_status.values())
    return {
        "requested": len(entries),
        "parsed": sum(1 for item in entries if item.get("status") == "parsed"),
        "pages": sum(int(item.get("page_count") or 0) for item in entries),
        "paragraphs": sum(int(item.get("paragraph_count") or 0) for item in entries),
        "unavailable": sum(
            1
            for item in entries
            if item.get("status")
            in {
                "download_failed",
                "parse_failed",
                "empty_text",
                "not_available",
                "not_requested",
            }
        ),
    }


def _papers_table(papers: list[dict[str, Any]]) -> str:
    if not papers:
        return "_未检索到任何候选论文。_"
    lines = [
        "| # | 标题 | 年份 | 来源 | 论文 ID | 摘要页 | PDF |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for index, paper in enumerate(papers, start=1):
        lines.append(
            "| {idx} | {title} | {year} | {source} | `{pid}` | {abs} | {pdf} |".format(
                idx=index,
                title=_cell(paper.get("title")),
                pid=_cell(paper.get("paper_id")),
                year=_cell(paper.get("year")),
                source=_cell(paper.get("source") or "mock"),
                abs=_link(paper.get("source_url"), "摘要页"),
                pdf=_link(paper.get("pdf_url"), "PDF"),
            )
        )
    return "\n".join(lines)


def _difficulty_table(papers: list[dict[str, Any]], assessments: dict[str, dict[str, Any]]) -> str:
    lines = [
        "| 论文 | 代码 | 数据集 | 算力需求 | 难度 | 主要风险 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for paper in papers:
        item = assessments.get(paper["paper_id"])
        if item is None:
            lines.append(f"| {_cell(paper.get('title'))} | — | — | — | unknown | 未完成复现评估 |")
            continue
        risks = "；".join(item.get("reproduction_risks") or []) or "—"
        lines.append(
            "| {title} | {code} | {data} | {compute} | {diff} | {risks} |".format(
                title=_cell(paper.get("title")),
                code=_cell(item.get("code_availability")),
                data=_cell(item.get("dataset_availability")),
                compute=_cell(item.get("compute_requirements")),
                diff=_cell(item.get("estimated_difficulty")),
                risks=_cell(risks),
            )
        )
    return "\n".join(lines)


def _analysis_sections(
    papers: list[dict[str, Any]],
    analyses: dict[str, dict[str, Any]],
    findings: ResearchFindings,
) -> str:
    by_paper = {item.paper_id: item for item in findings.papers}
    blocks: list[str] = []
    for paper in papers:
        paper_id = paper["paper_id"]
        analysis = analyses.get(paper_id)
        paper_findings = by_paper.get(paper_id)
        lines = [f"### {paper.get('title')}", "", *_provenance_lines(paper, analysis)]
        if paper_findings is None:
            lines.extend(["", "- **状态**：未完成分析（节点失败或未返回）"])
        else:
            if analysis and analysis.get("confidence") is not None:
                lines.append(f"- **置信度（启发式自评）**：{analysis['confidence']}")
            lines.extend(_claim_lines(paper_findings))
            lines.extend(_evidence_lines(paper_findings))
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks) if blocks else "_无分析结果。_"


def _verification_section(verification: VerificationResult | None) -> str:
    if verification is None:
        return "_未执行证据核验。_"
    issues = verification.issues
    scope = verification.scope
    scope_label = {
        "abstract_only": "仅标题与摘要（`abstract_only`）",
        "fulltext": "全文段落（`fulltext`）",
        "mixed": "部分论文含全文（`mixed`）",
    }.get(scope, scope)
    scope_suffix = (
        "未读取全文、图表或网页" if scope == "abstract_only" else "未读取图表、公式或网页"
    )
    if verification.passed and issues:
        status = "机器核验通过（无高危/需返工问题，仍有提示项）"
    elif verification.passed:
        status = "机器核验通过"
    else:
        status = "机器核验未通过"
    issue_lines = [
        "| 类型 | 论文 | 严重度 | 需要返工 | 说明 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for issue in issues:
        issue_lines.append(
            "| {t} | {p} | {s} | {r} | {d} |".format(
                t=_cell(issue.issue_type),
                p=_cell(issue.paper_id or "—"),
                s=issue.severity,
                r="是" if issue.requires_rework else "否",
                d=_cell(issue.description),
            )
        )
    return "\n".join(
        [
            f"- **核验结论**：{status}",
            f"- **核验范围**：{scope_label}；{scope_suffix}",
            "- **是否建议返工**：" + ("是" if verification.retry_recommended else "否"),
            f"- **核验摘要**：{verification.verification_summary}",
            "- **引用核验计数**："
            f"已验证 {len(verification.verified_citations)}；"
            f"无效 {len(verification.invalid_citations)}；"
            f"不匹配 {len(verification.mismatched_citations)}；"
            f"需复核 {len(verification.needs_review_citations)}",
            f"- **语义支持说明**：{verification.semantic_support_note}",
            "",
            "**问题清单**",
            "",
            "\n".join(issue_lines) if issues else "_未发现问题。_",
            "",
            "**无来源断言**",
            "",
            _bullets(verification.unsupported_claims, limit=None),
            "",
            "**缺失证据**",
            "",
            _bullets(verification.missing_evidence, limit=None),
            "",
            "**需人工复核的结论**",
            "",
            _bullets(verification.needs_human_review_claims, limit=None),
        ]
    )


def _reproduction_sections(
    papers: list[dict[str, Any]], assessments: dict[str, dict[str, Any]]
) -> str:
    blocks: list[str] = []
    for paper in papers:
        assessment = assessments.get(paper["paper_id"])
        if assessment is None:
            continue
        lines = [
            f"### {paper.get('title')}",
            "",
            f"- **代码状态**：{assessment.get('code_availability')} / "
            f"访问性 {assessment.get('code_access_status')}",
            f"- **数据集状态**：{assessment.get('dataset_availability')} / "
            f"访问性 {assessment.get('dataset_access_status')}",
            f"- **许可状态**：{assessment.get('license_status')}",
            f"- **建议**：{assessment.get('recommendation')}",
            "",
            "| 维度 | 信息来源 | 评估 | 证据 |",
            "| --- | --- | --- | --- |",
        ]
        for item in assessment.get("dimensions") or []:
            provenance = str(item.get("provenance") or "unverified")
            lines.append(
                "| {dimension} | {provenance} | {summary} | {refs} |".format(
                    dimension=_cell(item.get("dimension")),
                    provenance=_cell(_PROVENANCE_LABELS.get(provenance, provenance)),
                    summary=_cell(item.get("summary")),
                    refs=_cell("；".join(item.get("evidence_refs") or []) or "—"),
                )
            )
        if assessment.get("unknowns"):
            lines.extend(["", "**尚未确认**", "", _bullets(assessment["unknowns"])])
        if assessment.get("next_steps"):
            lines.extend(["", "**下一步调查**", "", _bullets(assessment["next_steps"])])
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks) if blocks else "_没有可用的复现评估。_"


def _recommendations(
    papers: list[dict[str, Any]],
    assessments: dict[str, dict[str, Any]],
    *,
    is_arxiv: bool = False,
) -> str:
    easy_like = [
        paper
        for paper in papers
        if (assessments.get(paper["paper_id"]) or {}).get("estimated_difficulty")
        in {"easy", "medium"}
    ]
    hard_like = [
        paper
        for paper in papers
        if (assessments.get(paper["paper_id"]) or {}).get("estimated_difficulty")
        in {"hard", "unknown"}
    ]
    lines = []
    if easy_like:
        lines.append(
            "- **优先复现**："
            + "、".join(paper.get("title", "") for paper in easy_like)
            + "（代码或数据信息相对完整）"
        )
    if hard_like:
        lines.append(
            "- **谨慎复现**："
            + "、".join(paper.get("title", "") for paper in hard_like)
            + "（存在代码/数据/算力信息缺口）"
        )
    if not lines:
        lines.append("- 暂无足够信息给出复现优先级建议。")
    lines.append(
        "- **下一步**：获取并解析 PDF 全文后，重新核验当前基于摘要的结论。"
        if is_arxiv
        else "- **下一步**：接入真实学术 API 与全文后，重新执行本工作流以替换模拟结论。"
    )
    return "\n".join(lines)


def render_report(state: dict[str, Any]) -> str:
    """渲染最终研究报告（Markdown）。"""
    plan = state.get("research_plan") or {}
    papers = list(state.get("papers") or [])
    analyses = {item["paper_id"]: item for item in state.get("paper_analyses") or []}
    assessments = {item["paper_id"]: item for item in state.get("reproduction_assessments") or []}
    findings = read_findings(state)
    verification = findings.verification
    data_note = state.get("data_source_note") or "本地模拟数据集"
    search = state.get("search_outcome") or {}
    outcome_status = search.get("status", "unknown")
    considered = search.get("considered", len(papers))
    search_errors = list(search.get("errors") or [])
    fulltext_stats = _fulltext_stats(state.get("fulltext_status") or {})

    header = [
        "# ResearchPilot 研究报告",
        "",
        _disclaimer(
            papers,
            source=search.get("source"),
            fulltext_parsed=fulltext_stats["parsed"],
        ),
        "",
        f"- **请求 ID**：`{state.get('request_id', 'unknown')}`",
        f"- **生成时间**：{datetime.now().astimezone().isoformat(timespec='seconds')}",
        f"- **工作流状态**：`{state.get('status', 'unknown')}`",
        f"- **证据返工次数**：{state.get('retry_count', 0)}",
        "",
    ]

    overview = [
        "## 1. 研究问题概述",
        "",
        f"**研究问题**：{plan.get('research_question', state.get('user_query', ''))}",
        "",
        f"**主题**：{plan.get('topic', '—')}　"
        f"**年份范围**：{plan.get('year_from', '—')}–{plan.get('year_to', '—')}",
        "",
        "**研究目标**",
        "",
        _bullets(list(plan.get("research_goals") or [])),
        "",
        "**约束**",
        "",
        _bullets(list(plan.get("constraints") or [])),
        "",
    ]

    retrieval = [
        "## 2. 检索范围与数据来源",
        "",
        f"- **数据来源**：{data_note}",
        f"- **候选论文数**：{len(papers)}",
        f"- **检索状态**：`{outcome_status}`（候选池 {considered} 条，最终返回 {len(papers)} 条）",
        "- **检索查询**：" + "；".join(plan.get("search_queries") or ["—"]),
        "- **证据范围**："
        + (
            "全文段落 + 标题摘要" if fulltext_stats["parsed"] else "仅标题与摘要（`abstract_only`）"
        ),
        "- **证据分层**：全文段落、摘要、外部来源（仅链接，未读取）与模型推断分别标记；"
        "推断不能当作原文事实。",
    ]
    if fulltext_stats["requested"]:
        retrieval.append(
            f"- **全文获取**：{fulltext_stats['parsed']}/{fulltext_stats['requested']} 篇已解析"
            f"（{fulltext_stats['pages']} 页 / {fulltext_stats['paragraphs']} 段）；"
            f"失败或不可用 {fulltext_stats['unavailable']} 篇"
        )
    else:
        retrieval.append("- **全文获取**：未启用，或候选论文没有可下载的 PDF")
    if search_errors:
        retrieval.append("- **部分解析告警**：" + "；".join(search_errors[:3]))
    snapshot = state.get("retrieval_snapshot")
    if snapshot:
        retrieval.append(
            f"- **检索快照**：`{snapshot['snapshot_id']}`（{snapshot['paragraph_count']} 段）"
        )
    retrieval.append("")

    if not papers:
        retrieval.append(
            "> **未检索到匹配论文。** 工作流没有用虚构论文填补结果，"
            "建议放宽年份范围或更换检索词后重试。"
        )
        retrieval.append("")

    has_fulltext = fulltext_stats["parsed"] > 0
    evidence_limit = (
        "- 部分论文已解析全文文本，但表格、公式与图表未单独解析；页码为 PDF 页面序号。"
        if has_fulltext
        else "- 只有标题与摘要，没有全文、实验表格或附录，核验结论仅限摘要范围。"
    )
    has_arxiv = search.get("source") == "arxiv" or any(
        str(paper.get("source") or "mock") == "arxiv" for paper in papers
    )
    if has_arxiv:
        limitations = [
            "- 论文元数据与摘要来自 **arXiv API**；arXiv 不覆盖全部学术出版物，"
            "“未检索到”不代表该领域没有相关论文。",
            evidence_limit,
            "- 论文候选集的相关性排序是关键词启发式（标题/关键词/摘要加权）；"
            "全文段落检索可另行选择关键词、BM25、向量或混合模式。",
            "- 复现难度是基于元数据的初步估计，未经实际复现验证。",
        ]
    else:
        limitations = [
            "- 论文数据为**模拟数据**，不代表真实发表文献。",
            evidence_limit,
            "- 未接入真实学术 API，检索结果不代表领域研究现状。",
            "- 论文候选集的相关性排序是关键词启发式；全文段落检索可另行选择"
            "关键词、BM25、向量或混合模式。",
            "- 复现难度是基于元数据的启发式判断，未经实际复现验证。",
        ]

    body = [
        "## 3. 候选论文列表",
        "",
        _papers_table(papers),
        "",
        "## 4. 论文方法与贡献对比",
        "",
        _analysis_sections(papers, analyses, findings),
        "",
        "## 5. 复现难度与风险对比",
        "",
        _difficulty_table(papers, assessments),
        "",
        _reproduction_sections(papers, assessments),
        "",
        "## 6. 证据核验结果",
        "",
        _verification_section(verification),
        "",
        "## 7. 研究建议",
        "",
        _recommendations(papers, assessments, is_arxiv=has_arxiv),
        "",
        "## 8. 局限性与待补充证据",
        "",
        *limitations,
    ]
    return "\n".join([*header, *overview, *retrieval, *body]) + "\n"


def _failure_disclaimer(state: dict[str, Any]) -> str:
    papers = list(state.get("papers") or [])
    if papers:
        source = (state.get("search_outcome") or {}).get("source")
        return _disclaimer(papers, source=source)
    return "> **数据来源声明**：本次工作流未获取到任何论文数据，报告不包含论文结论。"


def _failure_advice(errors: list[dict[str, Any]]) -> list[str]:
    categories = {str(error.get("category") or "") for error in errors}
    advice: list[str] = []
    if any(category.startswith("paper_source") for category in categories):
        advice.append(
            "- 检查网络连通性；arXiv 可能限流（HTTP 429），请稍后重试或改用 `--source mock`。"
        )
    if any(category.startswith("provider") for category in categories):
        advice.append("- 检查 `.env` 中的 Provider / Model / API Key 配置。")
    if "model_output_parse" in categories:
        advice.append("- 模型输出不是合法 JSON，可重试一次或降低并发。")
    if "model_budget_exceeded" in categories:
        advice.append("- 提高 `--max-model-calls` 或缩小检索范围。")
    if "workflow_deadline" in categories:
        advice.append("- 缩小检索范围，或提高工作流的时长上限。")
    if not advice:
        advice.append("- 查看错误清单中的错误类别进行排查。")
    if "workflow_deadline" not in categories:
        advice.append("- 本次没有生成任何论文结论，避免误导。")
    return advice


def render_failure_report(state: dict[str, Any], *, reason: str) -> str:
    """渲染失败报告。"""
    errors = list(state.get("errors") or [])
    lines = [
        "# ResearchPilot 研究报告（失败）",
        "",
        _failure_disclaimer(state),
        "",
        f"- **请求 ID**：`{state.get('request_id', 'unknown')}`",
        f"- **工作流状态**：`{state.get('status', 'failed')}`",
        f"- **失败原因**：{reason}",
        "",
        "## 错误清单",
        "",
    ]
    if errors:
        lines.extend(
            [
                "| 节点 | 类别 | 异常 | 说明 |",
                "| --- | --- | --- | --- |",
            ]
        )
        for error in errors[:10]:
            lines.append(
                "| {n} | {c} | {t} | {m} |".format(
                    n=_cell(error.get("node")),
                    c=_cell(error.get("category")),
                    t=_cell(error.get("error_type")),
                    m=_cell(error.get("message")),
                )
            )
    else:
        lines.append("_无结构化错误记录。_")
    findings = read_findings(state)
    if findings.papers:
        papers = list(state.get("papers") or [])
        analyses = {item["paper_id"]: item for item in state.get("paper_analyses") or []}
        lines.extend(["", "## 已有结论与证据", "", _analysis_sections(papers, analyses, findings)])
    if findings.verification is not None:
        lines.extend(["", "## 证据核验结果", "", _verification_section(findings.verification)])
    lines.extend(
        [
            "",
            "## 已完成的节点",
            "",
            _bullets(
                [
                    f"{item.get('node')}（{item.get('status')}）"
                    for item in state.get("execution_trace") or []
                ]
            ),
            "",
            "## 建议",
            "",
            *_failure_advice(errors),
        ]
    )
    return "\n".join(lines) + "\n"

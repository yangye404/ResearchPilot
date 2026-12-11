"""ResearchPilot 命令行入口（阶段一）。

只提供与“模型接入”相关的最小命令，便于在写 Agent 之前先把链路验通：

* ``config``      —— 打印解析后的配置（密钥脱敏），用于排查配置来源；
* ``health``      —— 健康检查：端点、鉴权、模型是否可见；
* ``probe-tools`` —— 实测模型是否支持工具调用协议；
* ``chat``        —— 一次最小对话，用于人工确认。
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from researchpilot.config import Settings, load_settings
from researchpilot.errors import ConfigError, ResearchPilotError
from researchpilot.llm.service import ModelService

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_CONFIG_ERROR = 2


def _add_common_options(parser: argparse.ArgumentParser, *, use_suppress_default: bool) -> None:
    """注册 `--env-file` / `--json`。

    顶层与子命令各注册一份，这样 `researchpilot --json health` 与
    `researchpilot health --json` 都能用。子命令那份用 ``SUPPRESS`` 作为默认值，
    否则子解析器的默认值会把顶层已经解析到的值覆盖掉（argparse 的经典陷阱）。
    """
    default = argparse.SUPPRESS if use_suppress_default else None
    parser.add_argument(
        "--env-file",
        default=default,
        help="指定 .env 路径（默认当前目录）",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        default=default,
        help="以 JSON 输出结果，便于脚本消费",
    )


def _build_parser() -> argparse.ArgumentParser:
    sub_common = argparse.ArgumentParser(add_help=False)
    _add_common_options(sub_common, use_suppress_default=True)

    parser = argparse.ArgumentParser(
        prog="researchpilot",
        description="ResearchPilot 阶段一：配置与模型接入工具",
    )
    _add_common_options(parser, use_suppress_default=False)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("config", parents=[sub_common], help="打印解析后的配置（密钥脱敏）")
    sub.add_parser("health", parents=[sub_common], help="执行模型服务健康检查")
    sub.add_parser("probe-tools", parents=[sub_common], help="实测模型是否支持工具调用协议")

    chat = sub.add_parser("chat", parents=[sub_common], help="发送一次最小对话")
    chat.add_argument("prompt", help="用户输入")
    chat.add_argument("--system", default=None, help="可选 system 提示")

    research = sub.add_parser("research", parents=[sub_common], help="运行多 Agent 研究工作流")
    research.add_argument("query", help="研究问题")
    research.add_argument(
        "--mode",
        choices=["offline", "live"],
        default="offline",
        help="offline=离线确定性替身（默认，无需密钥）；live=真实模型",
    )
    research.add_argument(
        "--source",
        choices=["mock", "arxiv"],
        default=None,
        help="论文数据源：mock=本地模拟（默认）；arxiv=真实 arXiv API",
    )
    research.add_argument(
        "--fulltext",
        choices=["off", "auto"],
        default=None,
        help="全文获取：off=不下载 PDF；auto=仅对带 pdf_url 的论文下载（默认取配置）",
    )
    research.add_argument(
        "--pdf-cache-dir", default=None, help="PDF 缓存目录（默认 data/pdf_cache）"
    )
    research.add_argument(
        "--retrieval",
        choices=["keyword", "vector", "bm25", "hybrid"],
        default=None,
        help=(
            "段落检索方式：keyword=关键词（默认）；vector=BGE + FAISS；"
            "bm25=BM25；hybrid=BM25 + BGE/FAISS + RRF（会加载 BGE 模型）"
        ),
    )
    research.add_argument("--embedding-model", default=None, help="BGE 模型名或本地模型目录")
    research.add_argument("--embedding-device", default=None, help="嵌入设备：cpu（默认）或 cuda")
    research.add_argument("--index-dir", default=None, help="FAISS 索引目录")
    research.add_argument("--top-k", type=int, default=None, help="每篇论文使用的段落数（默认 10）")
    research.add_argument(
        "--rrf-k",
        type=int,
        default=None,
        help="RRF 平滑常数（默认 60，仅 hybrid 使用）",
    )
    research.add_argument(
        "--candidate-k",
        type=int,
        default=None,
        help="hybrid 每路召回池大小（默认 20，最终仍按 --top-k 截断）",
    )
    research.add_argument("--max-papers", type=int, default=8, help="最多返回并分析的论文数")
    research.add_argument("--out", default=None, help="Markdown 报告输出路径")
    research.add_argument("--json-out", default=None, help="JSON 结果输出路径")
    research.add_argument("--show-trace", action="store_true", help="打印节点执行轨迹")
    research.add_argument("--max-retries", type=int, default=1, help="证据返工上限")
    research.add_argument("--max-model-calls", type=int, default=24, help="模型调用预算")
    research.add_argument("--timeout", type=float, default=120.0, help="工作流总时长上限（秒）")

    real_acquire = sub.add_parser(
        "real-acquire",
        parents=[sub_common],
        help="获取单篇真实 arXiv 论文并生成独立验证数据集",
    )
    acquisition_target = real_acquire.add_mutually_exclusive_group(required=True)
    acquisition_target.add_argument("--arxiv-id", help="精确 arXiv ID（可含 abs/pdf URL）")
    acquisition_target.add_argument("--query", help="可复现的 arXiv 检索查询")
    real_acquire.add_argument("--dataset-dir", required=True, help="本地真实数据集目录")
    real_acquire.add_argument("--pdf-cache-dir", default=None, help="PDF 缓存目录")
    real_acquire.add_argument("--license", default=None, help="人工确认的许可/使用限制说明")
    real_acquire.add_argument(
        "--max-results",
        type=int,
        default=1,
        help="查询模式最多选择的论文数（1-5，默认 1）",
    )
    real_acquire.add_argument(
        "--force",
        action="store_true",
        help="显式覆盖该目录中的旧验证文件",
    )

    real_run = sub.add_parser(
        "real-run",
        parents=[sub_common],
        help="在固定真实论文上逐条运行验证问题，输出研究报告与机器核验结果",
    )
    real_run.add_argument("--dataset", required=True, help="real-acquire 生成的数据集目录")
    real_run.add_argument("--paper-id", default=None, help="数据集中有多篇论文时显式选择")
    real_run.add_argument(
        "--out-dir",
        default=None,
        help="验证输出目录（默认 reports/real_validation/<dataset-name>）",
    )
    real_run.add_argument(
        "--mode",
        choices=["offline", "live"],
        default="offline",
        help="offline=确定性替身（默认）；live=真实模型",
    )
    real_run.add_argument(
        "--retrieval",
        choices=["keyword", "bm25"],
        default="keyword",
        help="真实全文段落检索方式（本阶段无需模型）",
    )
    real_run.add_argument(
        "--fulltext-paragraphs",
        type=int,
        default=10,
        help="每个问题提供给分析和复现评估的全文段落数",
    )
    real_run.add_argument("--max-retries", type=int, default=1, help="证据返工上限")
    real_run.add_argument("--max-model-calls", type=int, default=24, help="每个问题的模型调用预算")
    real_run.add_argument("--timeout", type=float, default=120.0, help="每个问题的工作流时长上限")
    real_run.add_argument("--human-review", action="store_true", help="额外生成人工复核模板")
    real_run.add_argument(
        "--force",
        action="store_true",
        help="显式覆盖输出目录中的旧验证结果",
    )
    return parser


def _load_settings(args: argparse.Namespace) -> Settings:
    settings = load_settings(args.env_file)
    logging.basicConfig(
        level=getattr(logging, settings.log_level, logging.INFO),
        format="%(levelname)s %(name)s: %(message)s",
    )
    return settings


def _use_utf8_when_redirected() -> None:
    """重定向/管道输出时固定 UTF-8。

    Windows 上 Python 对**非交互**的标准流使用本地编码（中文系统通常是 GBK），
    而下游消费者（编辑器、CI、jq 等）几乎都按 UTF-8 解析，中文会变成乱码。
    交互式控制台不走这条路径，因此不受影响。
    """
    for stream in (sys.stdout, sys.stderr):
        if stream is None or stream.isatty():
            continue
        # 老版本/特殊流可能没有 reconfigure，忽略即可。
        with contextlib.suppress(AttributeError, ValueError):
            stream.reconfigure(encoding="utf-8")


def _emit(payload: dict, *, as_json: bool, text: str) -> None:
    if as_json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(text)


async def _run(settings: Settings, args: argparse.Namespace) -> int:
    if args.command == "research":
        return await _run_research(settings, args)
    if args.command == "real-acquire":
        return await _run_real_acquire(settings, args)
    if args.command == "real-run":
        return await _run_real_validation(settings, args)

    config = settings.resolve()

    if args.command == "config":
        payload = config.redacted()
        text = "\n".join(f"{key} = {value}" for key, value in payload.items())
        _emit(payload, as_json=args.json, text=text)
        return EXIT_OK

    async with ModelService(config) as service:
        if args.command == "health":
            report = await service.health_check()
            payload = report.to_dict()
            text = (
                f"[{'OK' if report.ok else 'FAIL'}] provider={report.provider} "
                f"model={report.model} latency={payload['latency_ms']}ms\n{report.detail}"
            )
            if report.error:
                text += f"\nerror: {report.error}"
            _emit(payload, as_json=args.json, text=text)
            return EXIT_OK if report.ok else EXIT_ERROR

        if args.command == "probe-tools":
            probe = await service.probe_tool_calling()
            payload = probe.to_dict()
            text = (
                f"status={probe.status} supported={probe.supported} "
                f"provider={probe.provider} model={probe.model}\n{probe.evidence}"
            )
            _emit(payload, as_json=args.json, text=text)
            return EXIT_OK if probe.status == "supported" else EXIT_ERROR

        if args.command == "chat":
            result = await service.complete(args.prompt, system=args.system)
            payload = {
                "content": result.content,
                "tool_calls": [call.to_openai() for call in result.tool_calls],
                "finish_reason": result.finish_reason,
                "model": result.model,
            }
            _emit(payload, as_json=args.json, text=result.content)
            return EXIT_OK

    raise AssertionError(f"未处理的命令：{args.command}")  # pragma: no cover


async def _run_research(settings: Settings, args: argparse.Namespace) -> int:
    """研究工作流入口。

    只有 ``--mode live`` 才会解析模型配置并创建真实客户端；
    默认的离线模式不会读取密钥，也不会发起任何网络请求。
    """
    from researchpilot.application import ResearchRequest, execute_research

    request = ResearchRequest(
        query=args.query,
        mode=args.mode,
        source=args.source,
        retrieval=args.retrieval,
        max_papers=args.max_papers,
        fulltext=args.fulltext,
        fulltext_paragraphs=args.top_k,
        rrf_k=args.rrf_k,
        candidate_k=args.candidate_k,
        embedding_model=args.embedding_model,
        embedding_device=args.embedding_device,
        index_dir=args.index_dir,
        pdf_cache_dir=args.pdf_cache_dir,
        max_retries=args.max_retries,
        max_model_calls=args.max_model_calls,
        max_seconds=args.timeout,
    )
    outcome = await execute_research(settings, request)
    result = outcome.workflow

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(result.report_markdown, encoding="utf-8")

    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(
            json.dumps(result.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    for warning in outcome.warnings:
        print(f"提示：{warning}", file=sys.stderr)

    if args.json:
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    elif not args.out:
        print(result.report_markdown)
    else:
        print(f"报告已写入 {args.out}")

    diagnostics = sys.stderr if args.json else sys.stdout
    if args.show_trace:
        print("\n执行轨迹：", file=diagnostics)
        for item in result.trace:
            print(
                "  {node:<22} {status:<8} {duration_ms:>8}ms  {summary}".format(
                    node=item.get("node", ""),
                    status=item.get("status", ""),
                    duration_ms=item.get("duration_ms", 0),
                    summary=item.get("summary", "")[:80],
                ),
                file=diagnostics,
            )
        stats = result.model_stats
        print(
            f"\n模型调用：{stats.get('calls', 0)} 次"
            f"（失败 {stats.get('failed_calls', 0)} 次），"
            f"耗时 {stats.get('total_latency_ms', 0)}ms",
            file=diagnostics,
        )

    print(f"\n[{'OK' if result.succeeded else 'FAIL'}] status={result.status}", file=diagnostics)
    return EXIT_OK if result.succeeded else EXIT_ERROR


async def _run_real_acquire(settings: Settings, args: argparse.Namespace) -> int:
    """获取单篇真实论文并固化本地数据集。"""
    from researchpilot.documents import PdfFetcher
    from researchpilot.real_validation import acquire_arxiv_paper
    from researchpilot.repositories import build_repository

    repository = build_repository(
        "arxiv",
        arxiv_timeout_s=settings.arxiv_timeout_s,
        arxiv_max_retries=settings.arxiv_max_retries,
        arxiv_min_interval_s=settings.arxiv_min_interval_s,
        arxiv_max_results_cap=settings.arxiv_max_results,
    )
    fetcher = PdfFetcher(
        cache_dir=args.pdf_cache_dir or settings.pdf_cache_dir,
        timeout_s=settings.pdf_timeout_s,
        max_bytes=int(settings.pdf_max_mb * 1024 * 1024),
        max_retries=settings.pdf_max_retries,
    )
    try:
        result = await asyncio.to_thread(
            acquire_arxiv_paper,
            args.dataset_dir,
            repository=repository,
            fetcher=fetcher,
            paper_id=args.arxiv_id,
            query=args.query,
            license_note=args.license,
            max_results=args.max_results,
            force=args.force,
        )
    finally:
        fetcher.close()
        close = getattr(repository, "close", None)
        if callable(close):
            close()

    text = (
        f"status={result['status']} paper_id={result['paper_id']}\n"
        f"dataset={result['dataset_dir']}\n"
        f"sha256={result['pdf_sha256']}\n"
        f"parse={result['parse_status']} paragraphs={result['paragraph_count']}\n"
        f"fingerprint={result['dataset_fingerprint']}"
    )
    if result["errors"]:
        text += "\nerrors=" + json.dumps(result["errors"], ensure_ascii=False)
    _emit(result, as_json=args.json, text=text)
    return EXIT_OK if result["status"] == "ready" else EXIT_ERROR


async def _run_real_validation(settings: Settings, args: argparse.Namespace) -> int:
    """在固定真实论文上执行五个验证问题。"""
    from researchpilot.real_validation import run_real_validation

    out_dir = args.out_dir or str(
        Path("reports") / "real_validation" / Path(args.dataset).resolve().name
    )
    result = await run_real_validation(
        args.dataset,
        out_dir,
        paper_id=args.paper_id,
        retrieval=args.retrieval,
        fulltext_paragraphs=args.fulltext_paragraphs,
        max_retries=args.max_retries,
        max_model_calls=args.max_model_calls,
        max_seconds=args.timeout,
        settings=settings,
        mode=args.mode,
        human_review=args.human_review,
        force=args.force,
    )

    machine = result["machine_summary"]
    review_status = result["human_review_status"]
    review_path = result["human_review_template_path"]
    review_line = (
        f"human_review={review_path} (status={review_status})"
        if review_path
        else f"human_review_status={review_status}"
    )
    text = (
        f"status={result['status']} questions={machine['question_count']}\n"
        f"report={result['report_path']}\n"
        f"machine_verification={result['machine_verification_path']}\n"
        f"{review_line}\n"
        f"metrics={result['metrics_status']}"
    )
    _emit(result, as_json=args.json, text=text)
    return EXIT_OK if result["status"] != "incomplete" else EXIT_ERROR


def main(argv: Sequence[str] | None = None) -> int:
    _use_utf8_when_redirected()
    args = _build_parser().parse_args(argv)
    try:
        settings = _load_settings(args)
        return asyncio.run(_run(settings, args))
    except ConfigError as exc:
        print(f"配置错误：{exc}", file=sys.stderr)
        return EXIT_CONFIG_ERROR
    except ResearchPilotError as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_ERROR
    except KeyboardInterrupt:  # pragma: no cover
        print("已中断。", file=sys.stderr)
        return EXIT_ERROR


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

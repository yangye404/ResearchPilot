"""arXiv 真实论文检索。

使用 arXiv 官方 Atom API（``export.arxiv.org``），解析用标准库
``xml.etree.ElementTree``，不新增依赖。

设计约束：

* 只读取**元数据与摘要**，不下载 PDF；
* 每次检索把最多 ``MAX_QUERIES`` 条查询合并成一个 arXiv 查询，避免多次请求；
  arXiv 建议请求间隔不少于 3 秒，这里默认按该节奏限流；
* 网络/服务错误抛 :class:`PaperSourceUnavailableError`，
  与"确实没有结果"严格区分，绝不会静默返回空列表；
* 部分 entry 解析失败时返回 ``partial`` 状态，保留已成功解析的结果。
"""

from __future__ import annotations

import re
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable, Sequence

import httpx

from researchpilot.errors import PaperSourceParseError, PaperSourceUnavailableError
from researchpilot.repositories.base import BasePaperRepository, SearchOutcome, SearchStatus
from researchpilot.retrieval import MAX_QUERIES, normalize_queries, rank_papers
from researchpilot.runtime import check_active_run, http_timeout_for_run, sleep_in_run
from researchpilot.schemas import Paper

ARXIV_API_URL = "https://export.arxiv.org/api/query"
USER_AGENT = "ResearchPilot/0.1 (academic metadata client; contact: local-user)"

ATOM = "{http://www.w3.org/2005/Atom}"
ARXIV_NS = "{http://arxiv.org/schemas/atom}"

_RETRYABLE_STATUS = frozenset({408, 425, 429, 500, 502, 503, 504})
_WHITESPACE = re.compile(r"\s+")
_VERSION_SUFFIX = re.compile(r"v\d+$")
_ABS_PATH = re.compile(r"/abs/([^/?#]+)")
_DATE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})")
_UNSAFE_QUERY_CHARS = re.compile(r'["\\]')


def _clean(value: str | None) -> str:
    return _WHITESPACE.sub(" ", (value or "")).strip()


def _retry_after_seconds(response: httpx.Response) -> float | None:
    """解析 ``Retry-After``（仅支持秒数形式），解析失败时返回 None。"""
    raw = response.headers.get("retry-after")
    if not raw:
        return None
    try:
        return max(0.0, float(raw))
    except ValueError:
        return None


def build_arxiv_query(queries: Sequence[str]) -> str:
    """把多条查询合并成一个 arXiv ``search_query``（短语匹配，OR 连接）。"""
    parts: list[str] = []
    for query in queries:
        safe = _UNSAFE_QUERY_CHARS.sub(" ", query).strip()
        if safe:
            parts.append(f'all:"{safe}"')
    return " OR ".join(parts)


def _entry_to_paper(entry: ET.Element) -> Paper:
    raw_id = _clean(entry.findtext(f"{ATOM}id"))
    match = _ABS_PATH.search(raw_id)
    if match is None:
        raise ValueError("缺少 arXiv id")
    paper_id = _VERSION_SUFFIX.sub("", match.group(1))

    title = _clean(entry.findtext(f"{ATOM}title"))
    abstract = _clean(entry.findtext(f"{ATOM}summary"))
    if not title:
        raise ValueError("缺少标题")
    if not abstract:
        raise ValueError("缺少摘要")

    published_raw = _clean(entry.findtext(f"{ATOM}published")) or _clean(
        entry.findtext(f"{ATOM}updated")
    )
    date_match = _DATE.match(published_raw)
    if date_match is None:
        raise ValueError("缺少可解析的发布时间")
    year = int(date_match.group(1))
    published_date = f"{date_match.group(1)}-{date_match.group(2)}-{date_match.group(3)}"

    authors = [
        _clean(node.text) for node in entry.findall(f"{ATOM}author/{ATOM}name") if _clean(node.text)
    ]

    categories: list[str] = []
    primary = entry.find(f"{ARXIV_NS}primary_category")
    if primary is not None and primary.get("term"):
        categories.append(primary.get("term", ""))
    for node in entry.findall(f"{ATOM}category"):
        term = node.get("term")
        if term and term not in categories:
            categories.append(term)

    links = entry.findall(f"{ATOM}link")
    abs_url = (
        next(
            (link.get("href") for link in links if link.get("rel") == "alternate"),
            None,
        )
        or f"https://arxiv.org/abs/{paper_id}"
    )
    pdf_url = next(
        (
            link.get("href")
            for link in links
            if link.get("title") == "pdf" or link.get("type") == "application/pdf"
        ),
        None,
    )

    doi = _clean(entry.findtext(f"{ARXIV_NS}doi")) or None

    return Paper(
        paper_id=paper_id,
        title=title,
        authors=[author[:120] for author in authors],
        year=year,
        abstract=abstract[:5000],
        keywords=[],
        source_url=abs_url,
        doi=doi,
        code_url=None,
        is_simulated=False,
        source="arxiv",
        published_date=published_date,
        pdf_url=pdf_url,
        categories=categories,
    )


def parse_atom(text: str) -> tuple[list[Paper], list[str]]:
    """解析 arXiv Atom 响应。

    返回 ``(papers, errors)``；XML 整体不可解析时抛 ``PaperSourceParseError``。
    """
    if not text or not text.strip():
        raise PaperSourceParseError("arXiv 返回了空响应体")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise PaperSourceParseError(f"arXiv 响应不是合法 XML：{exc}") from exc
    if root.tag != f"{ATOM}feed":
        raise PaperSourceParseError(f"arXiv 响应根节点不是 Atom feed：{root.tag}")

    papers: list[Paper] = []
    errors: list[str] = []
    for index, entry in enumerate(root.findall(f"{ATOM}entry"), start=1):
        try:
            papers.append(_entry_to_paper(entry))
        except ValueError as exc:
            errors.append(f"第 {index} 条 entry 解析失败：{exc}")
    return papers, errors


class ArxivRepository(BasePaperRepository):
    """arXiv 论文数据源。

    ``client`` 可注入，测试用 ``httpx.Client(transport=MockTransport(...))`` 即可
    完全离线地验证解析、重试与限流行为。
    """

    source = "arxiv"

    def __init__(
        self,
        *,
        base_url: str = ARXIV_API_URL,
        timeout_s: float = 30.0,
        max_retries: int = 2,
        min_interval_s: float = 3.0,
        max_results_cap: int = 20,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] | None = None,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_retries < 0:
            raise ValueError("max_retries 不能为负数")
        self._base_url = base_url
        self._max_retries = max_retries
        self._min_interval_s = max(0.0, min_interval_s)
        self._max_results_cap = max(1, max_results_cap)
        self._owns_client = client is None
        self._client = client or httpx.Client(
            timeout=timeout_s,
            headers={"User-Agent": USER_AGENT},
            follow_redirects=True,
        )
        self._sleep = sleep or sleep_in_run
        self._monotonic = monotonic
        self._last_request_at: float | None = None
        self.request_count = 0

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------
    def close(self) -> None:
        if self._owns_client and not self._client.is_closed:
            self._client.close()

    def __enter__(self) -> ArxivRepository:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def get(self, paper_id: str) -> Paper | None:
        """按 arXiv ID 精确获取单篇元数据。

        使用官方 API 的 ``id_list`` 参数，不通过关键词搜索猜测目标论文。
        返回 ``None`` 仅表示 API 明确没有返回该 ID 的条目；网络、HTTP 与 XML
        解析错误仍抛出结构化异常。
        """
        requested = (paper_id or "").strip()
        if not requested:
            raise ValueError("arXiv ID 不能为空")
        raw = self._request(
            {
                "id_list": requested,
                "start": 0,
                "max_results": 1,
            }
        )
        papers, errors = parse_atom(raw)
        if not papers:
            if errors:
                raise PaperSourceParseError("；".join(errors))
            return None
        return papers[0]

    # ------------------------------------------------------------------
    # 检索
    # ------------------------------------------------------------------
    def search_detailed(
        self, queries: Sequence[str], *, year_from: int, year_to: int, limit: int = 10
    ) -> SearchOutcome:
        used = normalize_queries(queries, limit=MAX_QUERIES)
        if not used:
            return SearchOutcome(status="empty", source=self.source, queries=[])

        remote_limit = min(self._max_results_cap, max(1, limit) * 2)
        raw = self._fetch(build_arxiv_query(used), remote_limit)
        papers, errors = parse_atom(raw)
        ranked = rank_papers(papers, used, year_from=year_from, year_to=year_to, limit=limit)
        status: SearchStatus = "partial" if errors else ("ok" if ranked else "empty")
        return SearchOutcome(
            papers=ranked,
            status=status,
            source=self.source,
            queries=used,
            errors=errors,
            considered=len(papers),
        )

    def _fetch(self, search_query: str, max_results: int) -> str:
        return self._request(
            {
                "search_query": search_query,
                "start": 0,
                "max_results": max_results,
                "sortBy": "relevance",
                "sortOrder": "descending",
            }
        )

    def _request(self, params: dict[str, object]) -> str:
        """执行 arXiv HTTP 请求，统一处理重试、限流与错误分类。"""
        attempts = self._max_retries + 1
        last_error: Exception | None = None

        for attempt in range(attempts):
            check_active_run()
            self._throttle()
            check_active_run()
            self.request_count += 1
            retry_after: float | None = None
            status: int | None = None
            try:
                response = self._client.get(
                    self._base_url,
                    params=params,
                    timeout=http_timeout_for_run(self._client.timeout),
                )
            except httpx.TimeoutException as exc:
                last_error = PaperSourceUnavailableError(
                    f"arXiv 请求超时（第 {attempt + 1} 次）：{exc}"
                )
            except httpx.HTTPError as exc:
                last_error = PaperSourceUnavailableError(
                    f"arXiv 网络错误（第 {attempt + 1} 次）：{exc!r}"
                )
            else:
                status = response.status_code
                if status == 200:
                    check_active_run()
                    return response.text
                preview = _WHITESPACE.sub(" ", response.text or "")[:200]
                if status in _RETRYABLE_STATUS:
                    last_error = PaperSourceUnavailableError(f"arXiv 返回 HTTP {status}：{preview}")
                    retry_after = _retry_after_seconds(response)
                else:
                    raise PaperSourceUnavailableError(f"arXiv 返回 HTTP {status}：{preview}")
            if attempt < attempts - 1:
                check_active_run()
                delay = retry_after if retry_after is not None else self._backoff(attempt, status)
                self._sleep(min(60.0, delay))

        assert last_error is not None
        raise last_error

    def _throttle(self) -> None:
        now = self._monotonic()
        if self._last_request_at is not None:
            wait = self._min_interval_s - (now - self._last_request_at)
            if wait > 0:
                self._sleep(wait)
                now = self._monotonic()
        self._last_request_at = now

    @staticmethod
    def _backoff(attempt: int, status: int | None) -> float:
        """429 使用更长的基础退避，其余可重试错误用指数退避。"""
        base = 5.0 if status == 429 else 1.0
        return min(60.0, base * float(2**attempt))

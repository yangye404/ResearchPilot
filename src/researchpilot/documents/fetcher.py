"""PDF 下载与本地缓存。

安全与礼貌约束：

* 只处理论文元数据里已经给出的 ``pdf_url``，不猜测、不绕过访问控制；
* 先下载到内存并校验 ``%PDF-`` 魔数，再原子写入缓存，避免留下半个文件；
* 缓存命中直接复用，除非显式 ``force=True``；
* 失败抛 :class:`PdfFetchError`，由上层转成"全文不可用"，不影响论文元数据。
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from researchpilot.errors import ResearchPilotError
from researchpilot.runtime import check_active_run, http_timeout_for_run, sleep_in_run
from researchpilot.schemas import Paper

DEFAULT_MAX_BYTES = 20 * 1024 * 1024
_RETRYABLE_STATUS = frozenset({408, 425, 429, 500, 502, 503, 504})
_UNSAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")
_PDF_MAGIC = b"%PDF-"


class PdfFetchError(ResearchPilotError):
    """PDF 获取失败。``category`` 用于区分失败原因。"""

    def __init__(self, message: str, *, category: str = "fetch_failed") -> None:
        super().__init__(message)
        self.category = category


@dataclass(slots=True)
class FetchResult:
    path: Path
    from_cache: bool
    byte_size: int


def looks_like_pdf(data: bytes) -> bool:
    """只依据内容判断是否为 PDF，不看扩展名。"""
    return data[:5] == _PDF_MAGIC and len(data) > 100


class PdfFetcher:
    """带缓存的 PDF 下载器。"""

    def __init__(
        self,
        cache_dir: str | Path,
        *,
        timeout_s: float = 30.0,
        max_bytes: int = DEFAULT_MAX_BYTES,
        max_retries: int = 2,
        client: httpx.Client | None = None,
        sleep: Any = None,
    ) -> None:
        if max_retries < 0:
            raise ValueError("max_retries 不能为负数")
        if max_bytes < 1024:
            raise ValueError("max_bytes 过小")
        self.cache_dir = Path(cache_dir)
        self._max_bytes = max_bytes
        self._max_retries = max_retries
        self._owns_client = client is None
        self._client = client or httpx.Client(
            timeout=timeout_s,
            follow_redirects=True,
            headers={"User-Agent": "ResearchPilot/0.1 (pdf metadata client)"},
        )
        self._sleep = sleep or sleep_in_run
        self.downloads = 0
        self.cache_hits = 0

    def close(self) -> None:
        if self._owns_client and not self._client.is_closed:
            self._client.close()

    def __enter__(self) -> PdfFetcher:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # ------------------------------------------------------------------
    # 缓存
    # ------------------------------------------------------------------
    def cache_path(self, paper_id: str) -> Path:
        safe = _UNSAFE_NAME.sub("_", paper_id).strip("._") or "paper"
        return self.cache_dir / f"{safe}.pdf"

    def invalidate(self, paper_id: str) -> None:
        """删除损坏的缓存文件（解析失败时调用）。"""
        path = self.cache_path(paper_id)
        if path.exists():
            path.unlink(missing_ok=True)

    # ------------------------------------------------------------------
    # 下载
    # ------------------------------------------------------------------
    def fetch(self, paper: Paper, *, force: bool = False) -> FetchResult:
        if not paper.pdf_url:
            raise PdfFetchError("论文元数据中没有 pdf_url", category="no_pdf_url")
        if not paper.pdf_url.lower().startswith(("http://", "https://")):
            raise PdfFetchError("pdf_url 不是 http(s) 地址", category="invalid_pdf_url")

        target = self.cache_path(paper.paper_id)
        if not force and target.exists():
            data = target.read_bytes()
            if looks_like_pdf(data):
                self.cache_hits += 1
                return FetchResult(path=target, from_cache=True, byte_size=len(data))
            target.unlink(missing_ok=True)

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        payload = self._download(paper.pdf_url)
        check_active_run()
        tmp_path = target.with_name(target.name + ".part")
        tmp_path.write_bytes(payload)
        os.replace(tmp_path, target)
        self.downloads += 1
        return FetchResult(path=target, from_cache=False, byte_size=len(payload))

    def _download(self, url: str) -> bytes:
        attempts = self._max_retries + 1
        last_error: Exception | None = None

        for attempt in range(attempts):
            check_active_run()
            try:
                with self._client.stream(
                    "GET", url, timeout=http_timeout_for_run(self._client.timeout)
                ) as response:
                    if response.status_code != 200:
                        message = f"下载 PDF 返回 HTTP {response.status_code}"
                        if response.status_code not in _RETRYABLE_STATUS:
                            raise PdfFetchError(message, category="http_error")
                        last_error = PdfFetchError(message, category="http_error")
                    else:
                        buffer = bytearray()
                        for chunk in response.iter_bytes():
                            check_active_run()
                            buffer.extend(chunk)
                            if len(buffer) > self._max_bytes:
                                raise PdfFetchError(
                                    f"PDF 超过 {self._max_bytes} 字节上限",
                                    category="too_large",
                                )
                        if not looks_like_pdf(bytes(buffer)):
                            raise PdfFetchError("响应内容不是有效 PDF", category="not_pdf")
                        return bytes(buffer)
            except httpx.TimeoutException as exc:
                last_error = PdfFetchError(
                    f"PDF 下载超时（第 {attempt + 1} 次）：{exc}", category="timeout"
                )
            except httpx.HTTPError as exc:
                last_error = PdfFetchError(
                    f"PDF 下载网络错误（第 {attempt + 1} 次）：{exc!r}",
                    category="network_error",
                )

            if attempt < attempts - 1:
                check_active_run()
                self._sleep(min(30.0, float(2**attempt)))

        assert last_error is not None
        raise last_error

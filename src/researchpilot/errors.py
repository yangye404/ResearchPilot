"""ResearchPilot 异常体系。

设计动机：让上层（未来的 Agent 编排、重试策略、CLI）能够按“错误类别”决策，
而不是去解析错误字符串。所有异常都继承自 ``ResearchPilotError``，
便于在进程边界统一兜底。
"""

from __future__ import annotations


class ResearchPilotError(Exception):
    """项目内所有异常的基类。"""


class ConfigError(ResearchPilotError):
    """配置缺失或非法。

    由配置解析阶段抛出，消息中应当包含“如何修复”的提示。
    """


class UnknownProviderError(ConfigError):
    """请求了未注册的模型供应商。"""


class ProviderError(ResearchPilotError):
    """模型供应商调用失败的基类。

    保留 ``status_code`` 是为了让上层能做**结构化**决策（例如“404 说明该端点不存在，
    可以退化到另一种探活方式”），而不是去解析错误字符串。
    """

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class ProviderAuthError(ProviderError):
    """认证失败（401 / 403），重试无意义。"""


class ProviderRateLimitError(ProviderError):
    """触发限流（429），可重试。"""


class ProviderTimeoutError(ProviderError):
    """网络超时，可重试。"""


class ProviderResponseError(ProviderError):
    """供应商返回了非预期状态码或无法解析的响应体。"""


class CapabilityNotSupportedError(ProviderError):
    """供应商/模型不支持请求的能力（例如 tools 或 tool_choice）。"""


class PaperSourceError(ResearchPilotError):
    """论文数据源相关错误。"""


class PaperSourceUnavailableError(PaperSourceError):
    """数据源不可用：网络中断、超时或服务端错误。

    与"检索成功但没有结果"严格区分，避免把服务故障误报成"该领域没有论文"。
    """


class PaperSourceParseError(PaperSourceError):
    """数据源返回的响应无法解析成论文元数据。"""


class RetrievalError(ResearchPilotError):
    """段落检索不可用或检索过程失败。

    与“检索成功但没有匹配”严格区分：空索引/空查询返回空列表，
    而依赖缺失、索引与语料不一致、单路检索抛异常等必须显式报错。
    """


class HybridRetrievalError(RetrievalError):
    """混合检索中的某一路失败，无法完成可信的 RRF 融合。"""


class EvaluationDataError(ResearchPilotError):
    """真实评估数据集缺失、格式非法或校验失败。"""

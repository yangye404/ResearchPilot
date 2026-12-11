"""ResearchPilot Web UI 与 Streamlit 无关的应用适配层。"""

from researchpilot.web.history import ReportCatalog, ReportEntry, TaskHistory, TaskRecord
from researchpilot.web.services import (
    ResearchExecution,
    ResearchRequest,
    ResearchService,
    RunServiceResult,
    SystemStatus,
    build_system_status,
    execute_research,
)

__all__ = [
    "ReportCatalog",
    "ReportEntry",
    "ResearchExecution",
    "ResearchRequest",
    "ResearchService",
    "RunServiceResult",
    "SystemStatus",
    "TaskHistory",
    "TaskRecord",
    "build_system_status",
    "execute_research",
]

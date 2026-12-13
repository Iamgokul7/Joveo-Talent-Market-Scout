"""Report endpoints: JSON view and file downloads for a completed session."""

from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import Response
from pydantic import ValidationError

from app.agent.schemas import MarketBrief
from app.api.deps import find_session, get_current_user, get_sessions
from app.api.sessions import STATUS_COMPLETED, SessionManager, analysis_view
from app.services.report_service import export_brief_to_json, export_brief_to_markdown

router = APIRouter(prefix="/api/reports", tags=["reports"])


def _load_completed_brief(
    sessions: SessionManager, thread_id: str, user_id: str
) -> tuple[MarketBrief, dict[str, Any]]:
    """Return the validated MarketBrief and graph state for a completed session."""
    record = find_session(sessions, thread_id, user_id=user_id)
    if record.status != STATUS_COMPLETED:
        raise HTTPException(
            status_code=409,
            detail=f"No report yet: session is '{record.status}'. Reports exist only for completed sessions.",
        )
    values = sessions.get_values(thread_id)
    raw_brief = values.get("market_brief")
    if not raw_brief:
        raise HTTPException(status_code=404, detail="This session finished without a market brief.")
    try:
        return MarketBrief.model_validate(raw_brief), values
    except ValidationError as exc:
        raise HTTPException(status_code=500, detail="Stored market brief failed validation.") from exc


def _download_headers(thread_id: str, extension: str) -> dict[str, str]:
    filename = f"talent_market_brief_{thread_id[:8]}.{extension}"
    return {"Content-Disposition": f'attachment; filename="{filename}"'}


@router.get("/{thread_id}")
def get_report(
    thread_id: str,
    user_id: str = Depends(get_current_user),
    sessions: SessionManager = Depends(get_sessions),
) -> dict[str, Any]:
    """The MarketBrief plus the Python-computed analysis it is based on."""
    brief, values = _load_completed_brief(sessions, thread_id, user_id=user_id)
    return {
        "thread_id": thread_id,
        "brief": brief.model_dump(),
        "analysis": analysis_view(values),
    }


@router.get("/{thread_id}/json")
def download_json(
    thread_id: str,
    user_id: str = Depends(get_current_user),
    sessions: SessionManager = Depends(get_sessions),
) -> Response:
    brief, _ = _load_completed_brief(sessions, thread_id, user_id=user_id)
    return Response(
        content=export_brief_to_json(brief),
        media_type="application/json",
        headers=_download_headers(thread_id, "json"),
    )


@router.get("/{thread_id}/markdown")
def download_markdown(
    thread_id: str,
    user_id: str = Depends(get_current_user),
    sessions: SessionManager = Depends(get_sessions),
) -> Response:
    brief, values = _load_completed_brief(sessions, thread_id, user_id=user_id)
    markdown = export_brief_to_markdown(brief, demand_analysis=values.get("demand_analysis"))
    return Response(
        content=markdown,
        media_type="text/markdown; charset=utf-8",
        headers=_download_headers(thread_id, "md"),
    )

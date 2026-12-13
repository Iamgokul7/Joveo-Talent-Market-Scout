"""Personalization & Long-Term Memory API routes (user-scoped via LangGraph Store)."""

from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from app.api.deps import get_current_user, get_memory, require_csrf
from app.services.memory_service import PREFERENCE_CATEGORIES, MemoryService

router = APIRouter(prefix="/api/memory", tags=["memory"])


class ToggleMemoryRequest(BaseModel):
    enabled: bool


class UpdatePreferencesRequest(BaseModel):
    preferred_roles: list[str] | None = None
    preferred_locations: list[str] | None = None
    experience_level: str | None = Field(default=None, max_length=80)
    technical_skills: list[str] | None = None
    preferred_industries: list[str] | None = None
    salary_expectations: str | None = Field(default=None, max_length=120)


@router.get("")
def get_user_memory(
    user_id: str = Depends(get_current_user),
    memory: MemoryService = Depends(get_memory),
) -> dict[str, Any]:
    """Return whether long-term memory is enabled and all preferences for the current user."""
    return {
        "user_id": user_id,
        "enabled": memory.is_memory_enabled(user_id),
        "preferences": memory.get_preferences(user_id, respect_toggle=False),
    }


@router.put("/toggle", dependencies=[Depends(require_csrf)])
def toggle_user_memory(
    payload: ToggleMemoryRequest,
    user_id: str = Depends(get_current_user),
    memory: MemoryService = Depends(get_memory),
) -> dict[str, Any]:
    enabled = memory.set_memory_enabled(user_id, payload.enabled)
    return {"user_id": user_id, "enabled": enabled}


@router.put("", dependencies=[Depends(require_csrf)])
def save_user_preferences(
    payload: UpdatePreferencesRequest,
    user_id: str = Depends(get_current_user),
    memory: MemoryService = Depends(get_memory),
) -> dict[str, Any]:
    updates = payload.model_dump(exclude_unset=True)
    saved = memory.save_preferences(user_id, updates, respect_toggle=False)
    return {"user_id": user_id, "enabled": memory.is_memory_enabled(user_id), "preferences": saved}


@router.delete("/{key}", dependencies=[Depends(require_csrf)])
def delete_single_preference(
    key: str,
    user_id: str = Depends(get_current_user),
    memory: MemoryService = Depends(get_memory),
) -> dict[str, Any]:
    if key not in PREFERENCE_CATEGORIES:
        raise HTTPException(status_code=400, detail=f"Unknown preference key '{key}'.")
    remaining = memory.delete_preference(user_id, key)
    return {"user_id": user_id, "preferences": remaining}


@router.delete("", dependencies=[Depends(require_csrf)])
def clear_all_preferences(
    user_id: str = Depends(get_current_user),
    memory: MemoryService = Depends(get_memory),
) -> dict[str, Any]:
    memory.clear_preferences(user_id)
    return {"user_id": user_id, "preferences": {}}

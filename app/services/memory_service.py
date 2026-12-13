"""
Persistent Long-Term User Memory Service backed by LangGraph Store.

Supports both:
- `PostgresStore` in production (when `DATABASE_URL` is configured).
- `InMemoryStore` in local development and offline unit tests.

All preferences are strictly isolated per user using LangGraph namespaces:
    namespace = ("user_preferences", user_id)

Preferences are NEVER saved automatically from every search query; they are
stored only when explicitly provided or confirmed by the user.
"""

from datetime import datetime, timezone
from typing import Any
from langgraph.store.base import BaseStore

PREFERENCE_CATEGORIES = (
    "preferred_roles",
    "preferred_locations",
    "experience_level",
    "technical_skills",
    "preferred_industries",
    "salary_expectations",
)

_SETTINGS_KEY = "_memory_settings"
_PREFS_KEY = "profile"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class MemoryService:
    """Manages user-scoped long-term preferences in a LangGraph `BaseStore`."""

    def __init__(self, store: BaseStore):
        self._store = store

    @staticmethod
    def _namespace(user_id: str) -> tuple[str, str]:
        cleaned = (user_id or "").strip()
        if not cleaned:
            raise ValueError("user_id is required for scoped memory access.")
        return ("user_preferences", cleaned)

    # ----- enable / disable toggle ---------------------------------------
    def is_memory_enabled(self, user_id: str) -> bool:
        item = self._store.get(self._namespace(user_id), _SETTINGS_KEY)
        if item is None or not isinstance(item.value, dict):
            return True
        return bool(item.value.get("enabled", True))

    def set_memory_enabled(self, user_id: str, enabled: bool) -> bool:
        self._store.put(
            self._namespace(user_id),
            _SETTINGS_KEY,
            {"enabled": bool(enabled), "updated_at": _now_iso()},
        )
        return bool(enabled)

    # ----- read / write / update / delete preferences --------------------
    def get_preferences(self, user_id: str, respect_toggle: bool = False) -> dict[str, Any]:
        """
        Retrieve saved preferences for `user_id`.
        When `respect_toggle=True` and memory is disabled, returns `{}`.
        """
        if respect_toggle and not self.is_memory_enabled(user_id):
            return {}
        item = self._store.get(self._namespace(user_id), _PREFS_KEY)
        if item is None or not isinstance(item.value, dict):
            return {}
        return {
            k: v
            for k, v in item.value.items()
            if k in PREFERENCE_CATEGORIES and v not in (None, "", [])
        }

    def save_preferences(
        self,
        user_id: str,
        updates: dict[str, Any],
        respect_toggle: bool = True,
    ) -> dict[str, Any]:
        """
        Merge explicit user-confirmed preferences into the user's Store profile.
        Does nothing and returns `{}` if `respect_toggle=True` and memory is disabled.
        """
        if respect_toggle and not self.is_memory_enabled(user_id):
            return {}

        current = self.get_preferences(user_id, respect_toggle=False)
        for key, val in updates.items():
            if key not in PREFERENCE_CATEGORIES:
                continue
            if isinstance(val, list):
                cleaned_list = [str(x).strip() for x in val if str(x).strip()]
                if cleaned_list:
                    current[key] = list(dict.fromkeys(cleaned_list))
                else:
                    current.pop(key, None)
            elif val is None or str(val).strip() == "":
                current.pop(key, None)
            else:
                current[key] = str(val).strip()

        current["updated_at"] = _now_iso()
        self._store.put(self._namespace(user_id), _PREFS_KEY, current)
        return self.get_preferences(user_id, respect_toggle=False)

    def update_preference(self, user_id: str, key: str, value: Any) -> dict[str, Any]:
        if key not in PREFERENCE_CATEGORIES:
            raise ValueError(f"Unsupported preference key '{key}'.")
        return self.save_preferences(user_id, {key: value}, respect_toggle=False)

    def delete_preference(self, user_id: str, key: str) -> dict[str, Any]:
        if key not in PREFERENCE_CATEGORIES:
            raise ValueError(f"Unsupported preference key '{key}'.")
        current = self.get_preferences(user_id, respect_toggle=False)
        current.pop(key, None)
        current["updated_at"] = _now_iso()
        self._store.put(self._namespace(user_id), _PREFS_KEY, current)
        return self.get_preferences(user_id, respect_toggle=False)

    def clear_preferences(self, user_id: str) -> None:
        self._store.delete(self._namespace(user_id), _PREFS_KEY)

    @staticmethod
    def format_preferences_for_prompt(prefs: dict[str, Any]) -> str:
        """Format saved preferences into a concise context block for LLM prompts."""
        if not prefs:
            return "None"
        labels = {
            "preferred_roles": "Preferred Roles",
            "preferred_locations": "Preferred Locations",
            "experience_level": "Experience Level",
            "technical_skills": "Preferred Technical Skills",
            "preferred_industries": "Preferred Industries",
            "salary_expectations": "Salary Expectations",
        }
        lines: list[str] = []
        for k, label in labels.items():
            val = prefs.get(k)
            if isinstance(val, list) and val:
                lines.append(f"- {label}: {', '.join(val)}")
            elif val:
                lines.append(f"- {label}: {val}")
        return "\n".join(lines) if lines else "None"

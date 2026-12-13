"""HTML page routes (Jinja2). Redirects unauthenticated users to /login when auth is enabled."""

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, RedirectResponse

from app.api.auth import SESSION_COOKIE_NAME, verify_session_token
from app.config import get_settings

router = APIRouter(include_in_schema=False)

# path -> (template, sidebar key, page title)
PAGES = {
    "/": ("overview.html", "overview", "Overview"),
    "/research": ("research.html", "research", "New Market Research"),
    "/analytics": ("analytics.html", "analytics", "Market Analytics"),
    "/reports": ("reports.html", "reports", "Reports"),
    "/settings": ("settings.html", "settings", "Settings"),
}


def _make_page(template: str, active: str, title: str):
    async def page(request: Request):
        user_id = "local-dev"
        if getattr(request.app.state, "auth_enabled", True):
            token = request.cookies.get(SESSION_COOKIE_NAME)
            user_id = verify_session_token(token, request.app.state.auth_secret_key)
            if not user_id:
                return RedirectResponse(url="/login", status_code=302)
        return request.app.state.templates.TemplateResponse(
            request,
            template,
            {
                "active": active,
                "page_title": title,
                "current_user": user_id,
                "auth_enabled": getattr(request.app.state, "auth_enabled", True),
                "postgres_enabled": bool(get_settings().database_url),
            },
        )

    return page


for _path, (_template, _active, _title) in PAGES.items():
    router.add_api_route(
        _path, _make_page(_template, _active, _title), methods=["GET"], response_class=HTMLResponse
    )

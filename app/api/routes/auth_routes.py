"""Authentication routes: login page, login/logout JSON APIs, and current user."""

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from app.api.auth import (
    CSRF_COOKIE_NAME,
    SESSION_COOKIE_NAME,
    SESSION_TTL_SECONDS,
    create_session_token,
    generate_csrf_token,
    verify_password,
)
from app.api.deps import get_current_user, require_csrf
from app.config import get_settings

router = APIRouter(tags=["auth"])


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=1, max_length=64)
    password: str = Field(..., min_length=1, max_length=128)


@router.get("/login", response_class=HTMLResponse, include_in_schema=False)
async def login_page(request: Request) -> HTMLResponse:
    return request.app.state.templates.TemplateResponse(
        request, "login.html", {"page_title": "Sign In"}
    )


@router.post("/api/auth/login")
def login(payload: LoginRequest, request: Request, response: Response) -> dict[str, str]:
    user_hashes: dict[str, str] = request.app.state.user_hashes
    stored_hash = user_hashes.get(payload.username.strip())
    if not stored_hash or not verify_password(payload.password, stored_hash):
        raise HTTPException(status_code=401, detail="Invalid username or password.")

    cfg = get_settings()
    user_id = payload.username.strip()
    token = create_session_token(user_id, cfg.auth_secret_key)
    csrf = generate_csrf_token()

    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        httponly=True,
        samesite="lax",
        secure=cfg.cookie_secure,
        max_age=SESSION_TTL_SECONDS,
        path="/",
    )
    response.set_cookie(
        key=CSRF_COOKIE_NAME,
        value=csrf,
        httponly=False,
        samesite="lax",
        secure=cfg.cookie_secure,
        max_age=SESSION_TTL_SECONDS,
        path="/",
    )
    return {"status": "authenticated", "username": user_id, "csrf_token": csrf}


@router.post("/api/auth/logout", dependencies=[Depends(require_csrf)])
def logout(response: Response) -> dict[str, str]:
    response.delete_cookie(SESSION_COOKIE_NAME, path="/")
    response.delete_cookie(CSRF_COOKIE_NAME, path="/")
    return {"status": "logged_out"}


@router.get("/api/auth/me")
def me(user_id: str = Depends(get_current_user)) -> dict[str, str]:
    return {"username": user_id}

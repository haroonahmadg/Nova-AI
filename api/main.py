"""
FastAPI backend for the AI Assistant — Phase 1 (backend only).

This module is a thin transport layer. It does not reimplement any agent,
RAG, or voice logic: everything under agent/ and rag/ is imported and used
exactly as it already exists and is exercised by app.py (the Streamlit
frontend), which is left completely untouched and can keep running
independently against the same on-disk data (SQLite checkpoints, FAISS
index, ui.sqlite, uploaded files).

Known limitation (explicit, not accidental): file-ingestion progress
(the per-chunk "embedded 40/180" events from rag/ingest.py) is collected
into a response log rather than streamed live over SSE in this phase.
Live ingestion streaming is a reasonable Phase 2 addition.

Run with:
    uvicorn api.main:app --reload --port 8000
"""

from __future__ import annotations

import math
import base64
import binascii
import logging
import re
import sqlite3
import uuid
from datetime import date
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from utils.numeric_runtime import configure_numeric_thread_limits

configure_numeric_thread_limits()

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from filelock import Timeout as FileLockTimeout
from pydantic import ValidationError as PydanticValidationError
from starlette.concurrency import run_in_threadpool
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import ClientDisconnect

from agent.graph import (
    get_all_saved_threads,
    get_thread_history,
    remove_last_turn,
    stream_agent,
)
from agent.tools import (
    GENERATED_IMAGE_MARKER,
    MAX_IMAGE_PROMPT_LENGTH,
    active_user_id,
    generate_image,
    get_generated_image_dir,
)
from agent.voice import text_to_speech, transcribe_audio
from database.db import initialize_database
from rag.ingest import ingest_file, progress_context

from api.config import (
    ALLOWED_FILE_EXTENSIONS,
    ALLOWED_IMAGE_EXTENSIONS,
    DATA_DIR,
    EMAIL_MAX_LENGTH,
    FRONTEND_ORIGINS,
    MAX_FILE_MB,
    MAX_IMAGE_MB,
    MAX_IMAGES_PER_REQUEST,
    MAX_PROMPT_CHARS,
    MAX_UPLOAD_FILES,
    MAX_USER_STORAGE_MB,
    UPLOAD_DIR,
)
from api.schemas import (
    ArchiveResponse,
    CreateThreadResponse,
    DeleteThreadResponse,
    EditResponse,
    GenerateImageRequest,
    GeneratedImageOut,
    LibraryMediaOut,
    GoogleLoginRequest,
    LoginResponse,
    MeResponse,
    MessageOut,
    PasswordLoginRequest,
    PinResponse,
    RegisterRequest,
    RenameThreadRequest,
    SendMessageRequest,
    SetPasswordRequest,
    SetPasswordResponse,
    SpeakRequest,
    ThreadSummary,
    TranscribeResponse,
    UploadedFileResult,
)
from api.auth import (
    InvalidCredentialsError,
    UserNotFoundError,
    create_session_token,
    login_with_password,
    register_with_password,
    set_user_password,
    verify_google_credential,
    verify_session_token,
)
from api.rate_limit import (
    LOGIN_EMAIL_LIMITER,
    LOGIN_IP_LIMITER,
    REGISTER_IP_LIMITER,
    RateLimiter,
    RateLimitStoreError,
)
from api.store import (
    AccountExistsError,
    archive_thread as store_archive_thread,
    delete_thread as store_delete_thread,
    get_archived_threads,
    get_deleted_threads,
    get_pinned_threads,
    get_renamed_titles,
    get_user_by_id,
    initialize_ui_database,
    pin_thread as store_pin_thread,
    rename_thread as store_rename_thread,
    unarchive_thread as store_unarchive_thread,
    unpin_thread as store_unpin_thread,
)
from api.streaming import (
    extract_activity_message,
    extract_generated_image_filename,
    extract_updates_text,
    format_sse,
)
from utils.storage import (
    UserStorageLimitExceeded,
    reserve_user_storage,
    safe_storage_component,
    user_upload_dir,
)

logger = logging.getLogger(__name__)
MAX_UPLOAD_REQUEST_BYTES = int(
    (MAX_FILE_MB * MAX_UPLOAD_FILES + 1) * 1024 * 1024
)
MAX_AUDIO_BYTES = 10 * 1024 * 1024
MAX_AUDIO_REQUEST_BYTES = MAX_AUDIO_BYTES + 64 * 1024
MAX_AUTH_REQUEST_BYTES = 64 * 1024
MAX_USER_STORAGE_BYTES = MAX_USER_STORAGE_MB * 1024 * 1024


class AuthRequestBodyLimitMiddleware:
    """Bound auth JSON bodies before FastAPI parses untrusted credentials."""

    _AUTH_PATHS = {
        "/auth/google",
        "/auth/register",
        "/auth/login",
        "/auth/set-password",
    }

    def __init__(self, app, max_bytes: int):
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope, receive, send):
        if (
            scope["type"] != "http"
            or scope.get("method") != "POST"
            or scope.get("path") not in self._AUTH_PATHS
        ):
            await self.app(scope, receive, send)
            return

        content_length = dict(scope.get("headers", [])).get(b"content-length")
        if content_length is not None:
            try:
                declared_size = int(content_length)
            except ValueError:
                await AudioRequestBodyLimitMiddleware._reject(
                    send, 400, "The authentication request has an invalid content length."
                )
                return
            if declared_size < 0:
                await AudioRequestBodyLimitMiddleware._reject(
                    send, 400, "The authentication request has an invalid content length."
                )
                return
            if declared_size > self.max_bytes:
                await AudioRequestBodyLimitMiddleware._reject(
                    send, 413, "The authentication request exceeds the allowed limit."
                )
                return

        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            if message["type"] != "http.request":
                continue
            chunk = message.get("body", b"")
            if len(body) + len(chunk) > self.max_bytes:
                await AudioRequestBodyLimitMiddleware._reject(
                    send, 413, "The authentication request exceeds the allowed limit."
                )
                return
            body.extend(chunk)
            if not message.get("more_body", False):
                break

        body_bytes = bytes(body)
        replayed = False

        async def receive_with_body():
            nonlocal replayed
            if not replayed:
                replayed = True
                return {
                    "type": "http.request",
                    "body": body_bytes,
                    "more_body": False,
                }
            return await receive()

        await self.app(scope, receive_with_body, send)


class AudioRequestBodyLimitMiddleware:
    """Buffer and bound voice uploads before multipart parsing."""

    def __init__(self, app, max_bytes: int):
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope, receive, send):
        if (
            scope["type"] != "http"
            or scope.get("method") != "POST"
            or scope.get("path") != "/voice/transcribe"
        ):
            await self.app(scope, receive, send)
            return

        headers = dict(scope.get("headers", []))
        content_length = headers.get(b"content-length")
        if content_length is not None:
            try:
                declared_size = int(content_length)
            except ValueError:
                await self._reject(send, 400, "The audio upload has an invalid content length.")
                return
            if declared_size < 0:
                await self._reject(send, 400, "The audio upload has an invalid content length.")
                return
            if declared_size > self.max_bytes:
                await self._reject(send, 413, "The audio request exceeds the maximum allowed size.")
                return

        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            if message["type"] != "http.request":
                continue
            chunk = message.get("body", b"")
            if len(body) + len(chunk) > self.max_bytes:
                await self._reject(send, 413, "The audio request exceeds the maximum allowed size.")
                return
            body.extend(chunk)
            if not message.get("more_body", False):
                break

        body_bytes = bytes(body)
        replayed = False

        async def receive_with_body():
            nonlocal replayed
            if not replayed:
                replayed = True
                return {
                    "type": "http.request",
                    "body": body_bytes,
                    "more_body": False,
                }
            return await receive()

        await self.app(scope, receive_with_body, send)

    @staticmethod
    async def _reject(send, status_code: int, detail: str) -> None:
        body = ('{"detail":"' + detail + '"}').encode("utf-8")
        await send({
            "type": "http.response.start",
            "status": status_code,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode("ascii")),
            ],
        })
        await send({"type": "http.response.body", "body": body})


class UploadRequestBodyLimitMiddleware:
    """Bound multipart upload bodies even when Content-Length is absent."""

    def __init__(self, app, max_bytes: int):
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope, receive, send):
        if (
            scope["type"] != "http"
            or scope.get("method") != "POST"
            or scope.get("path") != "/files/upload"
        ):
            await self.app(scope, receive, send)
            return

        headers = dict(scope.get("headers", []))
        content_length = headers.get(b"content-length")
        if content_length is not None:
            try:
                declared_size = int(content_length)
            except ValueError:
                await AudioRequestBodyLimitMiddleware._reject(
                    send, 400, "The upload request has an invalid content length."
                )
                return
            if declared_size < 0:
                await AudioRequestBodyLimitMiddleware._reject(
                    send, 400, "The upload request has an invalid content length."
                )
                return
            if declared_size > self.max_bytes:
                await AudioRequestBodyLimitMiddleware._reject(
                    send, 413, "The total upload size exceeds the allowed limit."
                )
                return

        received_bytes = 0
        exceeded = False

        async def limited_receive():
            nonlocal received_bytes, exceeded
            if exceeded:
                return {"type": "http.disconnect"}

            message = await receive()
            if message["type"] == "http.request":
                received_bytes += len(message.get("body", b""))
                if received_bytes > self.max_bytes:
                    exceeded = True
                    return {"type": "http.disconnect"}
            return message

        async def limited_send(message):
            if not exceeded:
                await send(message)

        try:
            await self.app(scope, limited_receive, limited_send)
        except ClientDisconnect:
            if not exceeded:
                raise

        if exceeded:
            await AudioRequestBodyLimitMiddleware._reject(
                send, 413, "The total upload size exceeds the allowed limit."
            )


def _upload_content_length_error(
    content_length: str | None,
    *,
    max_bytes: int = MAX_UPLOAD_REQUEST_BYTES,
    too_large_detail: str = "The total upload size exceeds the allowed limit.",
) -> tuple[int, str] | None:
    if content_length is None:
        return None
    try:
        request_size = int(content_length)
    except ValueError:
        return 400, "The upload request has an invalid content length."
    if request_size < 0:
        return 400, "The upload request has an invalid content length."
    if request_size > max_bytes:
        return 413, too_large_detail
    return None


async def _read_limited_request_body(request: Request, max_bytes: int) -> bytes:
    """Read a request body without buffering beyond its configured limit."""

    if max_bytes < 0:
        raise ValueError("max_bytes must not be negative.")

    content_length = request.headers.get("content-length")
    if content_length is not None:
        try:
            declared_size = int(content_length)
        except ValueError as exc:
            raise HTTPException(
                status_code=400, detail="The request has an invalid content length."
            ) from exc
        if declared_size < 0:
            raise HTTPException(
                status_code=400, detail="The request has an invalid content length."
            )
        if declared_size > max_bytes:
            raise HTTPException(
                status_code=413, detail="The request body exceeds the allowed limit."
            )

    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > max_bytes:
            raise HTTPException(
                status_code=413, detail="The request body exceeds the allowed limit."
            )
        body.extend(chunk)

    return bytes(body)


async def _read_limited_upload(upload: UploadFile, max_bytes: int) -> bytes:
    """Read at most max_bytes plus one byte to detect an oversized upload."""

    if max_bytes < 0:
        raise ValueError("max_bytes must not be negative.")
    return await upload.read(max_bytes + 1)


def _max_send_message_request_bytes() -> int:
    """Bound JSON buffering while allowing configured text and image limits."""

    max_image_bytes = int(MAX_IMAGE_MB * 1024 * 1024)
    max_image_base64 = 4 * math.ceil(max_image_bytes / 3)
    text_json_overhead = MAX_PROMPT_CHARS * 6
    image_metadata_overhead = MAX_IMAGES_PER_REQUEST * 1024
    return (
        text_json_overhead
        + MAX_IMAGES_PER_REQUEST * max_image_base64
        + image_metadata_overhead
        + 1024 * 1024
    )


# ============================================================
# APP SETUP
# ============================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Mirrors app.py's main(): safe to call repeatedly, migrates an
    # older ui.sqlite if needed.
    try:
        initialize_database()
        initialize_ui_database()
    except Exception as exc:
        raise RuntimeError(
            f"The app database could not be initialized: {exc}"
        ) from exc

    yield


app = FastAPI(title="AI Assistant API", lifespan=lifespan)


# ============================================================
# AUTH MIDDLEWARE
#
# Every route requires a valid session token, via an "Authorization:
# Bearer <token>" header, except the small set of paths explicitly
# exempted below. This is a middleware (not a per-route Depends())
# so every existing endpoint stays protected without touching each
# route's own signature or body.
#
# Generated images are authenticated and resolved inside the current
# user's image directory; the frontend loads them with bearer auth.
# ============================================================

_PUBLIC_PATHS = {
    "/health",
    "/config/limits",
    "/auth/google",
    "/auth/register",
    "/auth/login",
    "/docs",
    "/openapi.json",
    "/redoc",
}

_PUBLIC_PREFIXES: tuple[str, ...] = ()


class AuthMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):

        # CORS preflight requests carry no Authorization header and
        # must be allowed through, or the browser's actual request
        # never gets sent at all.
        if request.method == "OPTIONS":
            return await call_next(request)

        path = request.url.path

        if path in _PUBLIC_PATHS or path.startswith(_PUBLIC_PREFIXES):
            return await call_next(request)

        auth_header = request.headers.get("Authorization", "")

        if not auth_header.startswith("Bearer "):
            return JSONResponse(
                {"detail": "Not authenticated."},
                status_code=401,
            )

        token = auth_header[len("Bearer "):].strip()
        user_id = verify_session_token(token)

        if not user_id:
            return JSONResponse(
                {"detail": "Session expired or invalid. Please log in again."},
                status_code=401,
            )

        request.state.user_id = user_id

        if path == "/files/upload":
            size_error = _upload_content_length_error(
                request.headers.get("content-length")
            )
            if size_error:
                status_code, detail = size_error
                return JSONResponse({"detail": detail}, status_code=status_code)
        elif path == "/voice/transcribe":
            size_error = _upload_content_length_error(
                request.headers.get("content-length"),
                max_bytes=MAX_AUDIO_REQUEST_BYTES,
                too_large_detail=(
                    "The audio request exceeds the maximum allowed size."
                ),
            )
            if size_error:
                status_code, detail = size_error
                return JSONResponse({"detail": detail}, status_code=status_code)

        return await call_next(request)


# ORDER MATTERS: Starlette treats the LAST middleware added as the
# OUTERMOST one. CORS must be outermost so that responses produced by
# AuthMiddleware (401s) also get CORS headers. If auth were outermost,
# the browser would block every 401 as a CORS error and the frontend
# would report "backend not working" instead of "please log in".
app.add_middleware(
    AudioRequestBodyLimitMiddleware,
    max_bytes=MAX_AUDIO_REQUEST_BYTES,
)

app.add_middleware(
    AuthRequestBodyLimitMiddleware,
    max_bytes=MAX_AUTH_REQUEST_BYTES,
)

app.add_middleware(AuthMiddleware)

app.add_middleware(
    UploadRequestBodyLimitMiddleware,
    max_bytes=MAX_UPLOAD_REQUEST_BYTES,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=FRONTEND_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# HELPERS
# ============================================================

def _safe_path_part(value: str) -> str:
    """Make a user-supplied id safe to use as ONE folder name."""

    return safe_storage_component(value)


def _user_upload_dir(user_id: str) -> Path:
    return user_upload_dir(UPLOAD_DIR, user_id)


def _is_user_upload_path(path_text: str, user_id: str) -> bool:
    """
    True only when path_text is an existing file inside THIS user's
    upload folder. Stops a client from pointing the agent/RAG at an
    arbitrary file on the server (or at another user's upload).
    """

    try:
        resolved = Path(path_text).resolve()
        base = _user_upload_dir(user_id).resolve()

        return resolved.is_file() and resolved.is_relative_to(base)

    except (OSError, ValueError, TypeError):
        return False



def _client_ip(request: Request) -> str:
    return request.client.host if request.client else "unknown"


def _finish_auth_attempts(
    reservations: list[tuple[RateLimiter, str, str]],
    *,
    retain: bool,
    reset_prior_for: tuple[RateLimiter, str] | None = None,
) -> None:
    errors = []
    for limiter, key, reservation in reservations:
        try:
            limiter.complete(
                key,
                reservation,
                retain=retain,
                reset_prior=(
                    reset_prior_for is not None
                    and limiter is reset_prior_for[0]
                    and key == reset_prior_for[1]
                ),
            )
        except RateLimitStoreError as exc:
            errors.append(exc)

    if errors:
        logger.error(
            "Could not complete %d authentication rate-limit reservation(s) (%s).",
            len(errors),
            type(errors[0]).__name__,
        )
        raise HTTPException(
            status_code=503,
            detail="Authentication rate limiting is temporarily unavailable.",
        ) from errors[0]


def _reserve_auth_attempts(
    *checks: tuple[RateLimiter, str],
) -> list[tuple[RateLimiter, str, str]]:
    """Reserve each key atomically before running credential checks."""

    reservations: list[tuple[RateLimiter, str, str]] = []
    try:
        for limiter, key in checks:
            reservation, retry_after = limiter.reserve(key)
            if retry_after:
                _finish_auth_attempts(reservations, retain=False)
                minutes = max(1, math.ceil(retry_after / 60))
                raise HTTPException(
                    status_code=429,
                    detail=(
                        "Too many attempts. Please try again in about "
                        f"{minutes} minute{'s' if minutes != 1 else ''}."
                    ),
                    headers={"Retry-After": str(retry_after)},
                )
            if not reservation:
                raise RateLimitStoreError(
                    "The shared rate-limit store returned no reservation."
                )
            reservations.append((limiter, key, reservation))
    except RateLimitStoreError as exc:
        try:
            _finish_auth_attempts(reservations, retain=False)
        except HTTPException:
            logger.exception(
                "Could not release partial authentication rate-limit reservations."
            )
        logger.exception("Shared authentication rate-limit store is unavailable.")
        raise HTTPException(
            status_code=503,
            detail="Authentication rate limiting is temporarily unavailable.",
        ) from exc

    return reservations


# ============================================================
# AUTH
# ============================================================

@app.get("/auth/me", response_model=MeResponse)
def current_user(request: Request) -> MeResponse:
    user = get_user_by_id(request.state.user_id)
    if not user:
        raise HTTPException(status_code=401, detail="User not found.")

    return MeResponse(
        email=user["email"],
        name=user["name"],
        has_password=bool(user.get("password_hash")),
    )


@app.post("/auth/google", response_model=LoginResponse)
def google_login(
    request_body: GoogleLoginRequest,
    request: Request,
) -> LoginResponse:

    ip_key = _client_ip(request)
    reservations = _reserve_auth_attempts((LOGIN_IP_LIMITER, ip_key))

    try:
        user = verify_google_credential(request_body.credential)
    except ValueError as exc:
        _finish_auth_attempts(reservations, retain=True)
        raise HTTPException(status_code=401, detail=str(exc)) from exc
    except RuntimeError as exc:
        _finish_auth_attempts(reservations, retain=False)
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    _finish_auth_attempts(
        reservations,
        retain=False,
        reset_prior_for=(LOGIN_IP_LIMITER, ip_key),
    )

    token = create_session_token(user["user_id"])

    return LoginResponse(
        token=token,
        email=user["email"],
        name=user["name"],
        has_password=bool(user.get("password_hash")),
    )


@app.post("/auth/register", response_model=LoginResponse)
def password_register(
    request_body: RegisterRequest,
    request: Request,
) -> LoginResponse:
    """Create an email + password account and sign it in."""

    ip_key = _client_ip(request)
    reservations = _reserve_auth_attempts((REGISTER_IP_LIMITER, ip_key))

    try:
        user = register_with_password(
            request_body.email,
            request_body.password,
            request_body.name,
        )
    except AccountExistsError as exc:
        # Counts toward the limit so this cannot be used to probe
        # which emails are registered.
        _finish_auth_attempts(reservations, retain=True)
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        _finish_auth_attempts(reservations, retain=False)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        _finish_auth_attempts(reservations, retain=False)
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    _finish_auth_attempts(reservations, retain=True)

    token = create_session_token(user["user_id"])

    return LoginResponse(
        token=token,
        email=user["email"],
        name=user["name"],
        has_password=True,
    )


@app.post("/auth/login", response_model=LoginResponse)
def password_login(
    request_body: PasswordLoginRequest,
    request: Request,
) -> LoginResponse:
    """Sign in with email + password."""

    ip_key = _client_ip(request)
    email_key = f"email:{(request_body.email or '').strip().lower()[:EMAIL_MAX_LENGTH]}"

    reservations = _reserve_auth_attempts(
        (LOGIN_EMAIL_LIMITER, email_key),
        (LOGIN_IP_LIMITER, ip_key),
    )

    try:
        user = login_with_password(request_body.email, request_body.password)
    except InvalidCredentialsError as exc:
        _finish_auth_attempts(reservations, retain=True)
        raise HTTPException(status_code=401, detail=str(exc)) from exc
    except RuntimeError as exc:
        _finish_auth_attempts(reservations, retain=False)
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    _finish_auth_attempts(
        reservations,
        retain=False,
        reset_prior_for=(LOGIN_EMAIL_LIMITER, email_key),
    )

    token = create_session_token(user["user_id"])

    return LoginResponse(
        token=token,
        email=user["email"],
        name=user["name"],
        has_password=bool(user.get("password_hash")),
    )


@app.post("/auth/set-password", response_model=SetPasswordResponse)
def set_password(
    request_body: SetPasswordRequest,
    request: Request,
) -> SetPasswordResponse:
    """
    Add (or change) a password for the signed-in account. Requires a
    valid session token like every other route; an account that
    already has a password must also send current_password.
    """

    user_id = request.state.user_id
    limit_key = f"user:{user_id}"

    reservations = _reserve_auth_attempts((LOGIN_EMAIL_LIMITER, limit_key))

    try:
        set_user_password(
            user_id,
            request_body.new_password,
            request_body.current_password,
        )
    except UserNotFoundError as exc:
        _finish_auth_attempts(reservations, retain=False)
        raise HTTPException(status_code=401, detail=str(exc)) from exc
    except InvalidCredentialsError as exc:
        # 403, not 401: the session is fine, only the current password
        # is wrong, so the frontend must not log the person out.
        _finish_auth_attempts(reservations, retain=True)
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        _finish_auth_attempts(reservations, retain=False)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        _finish_auth_attempts(reservations, retain=False)
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    _finish_auth_attempts(
        reservations,
        retain=False,
        reset_prior_for=(LOGIN_EMAIL_LIMITER, limit_key),
    )

    return SetPasswordResponse(password_set=True)


# ============================================================
# HEALTH
# ============================================================

@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/config/limits")
def public_limits() -> dict[str, int | float]:
    return {
        "max_prompt_chars": MAX_PROMPT_CHARS,
        "max_image_mb": MAX_IMAGE_MB,
    }


# ============================================================
# THREADS
# ============================================================

@app.get("/generated-images/{filename}")
def get_generated_image(filename: str, request: Request) -> FileResponse:
    """
    Serves an image generate_image() (agent/tools.py) saved to
    Only serves an image from the authenticated user's directory, and
    validates the filename to prevent path traversal.
    """

    safe_name = Path(filename).name

    if safe_name != filename or not safe_name:
        raise HTTPException(status_code=400, detail="Invalid filename.")

    if not re.fullmatch(r"[a-f0-9]{16}\.png", safe_name):
        raise HTTPException(status_code=400, detail="Invalid image filename.")

    file_path = get_generated_image_dir(request.state.user_id) / safe_name

    if not file_path.is_file():
        raise HTTPException(status_code=404, detail="Image not found.")

    return FileResponse(file_path)


@app.get("/images", response_model=list[GeneratedImageOut])
def list_generated_images(request: Request) -> list[GeneratedImageOut]:
    """List only generated images belonging to the signed-in account."""
    image_dir = get_generated_image_dir(request.state.user_id)
    if not image_dir.exists():
        return []

    try:
        files = sorted(
            (
                path for path in image_dir.iterdir()
                if path.is_file() and re.fullmatch(r"[a-f0-9]{16}\.png", path.name)
            ),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        return [
            GeneratedImageOut(
                filename=path.name,
                url=f"/generated-images/{path.name}",
                created_at=path.stat().st_mtime,
            )
            for path in files
        ]
    except OSError as exc:
        raise HTTPException(
            status_code=500, detail=f"Could not load your image library: {exc}"
        ) from exc


@app.get("/library/media", response_model=list[LibraryMediaOut])
def list_library_media(request: Request) -> list[LibraryMediaOut]:
    """List generated images and uploaded media grouped by chat folder."""
    user_id = request.state.user_id
    media: list[LibraryMediaOut] = []
    generated_dir = get_generated_image_dir(user_id)
    upload_dir = _user_upload_dir(user_id)

    try:
        if generated_dir.exists():
            for path in generated_dir.iterdir():
                if path.is_file() and re.fullmatch(r"[a-f0-9]{16}\.png", path.name):
                    media.append(LibraryMediaOut(
                        filename=path.name,
                        url=f"/generated-images/{path.name}",
                        created_at=path.stat().st_mtime,
                        kind="image",
                        folder="Generated",
                    ))
        if upload_dir.exists():
            for folder in upload_dir.iterdir():
                if not folder.is_dir():
                    continue
                for path in folder.iterdir():
                    if path.is_file():
                        suffix = path.suffix.lower()
                        if suffix not in ALLOWED_FILE_EXTENSIONS | ALLOWED_IMAGE_EXTENSIONS:
                            continue
                        media.append(LibraryMediaOut(
                            filename=path.name,
                            url=f"/library/media/{folder.name}/{path.name}",
                            created_at=path.stat().st_mtime,
                            kind="image" if suffix in ALLOWED_IMAGE_EXTENSIONS else "file",
                            folder=folder.name,
                        ))
    except OSError as exc:
        raise HTTPException(
            status_code=500, detail=f"Could not load your library: {exc}"
        ) from exc

    return sorted(media, key=lambda item: item.created_at, reverse=True)


@app.get("/library/media/{folder}/{filename}")
def get_library_media(folder: str, filename: str, request: Request) -> FileResponse:
    if _safe_path_part(folder) != folder or Path(filename).name != filename:
        raise HTTPException(status_code=400, detail="Invalid media path.")
    path = _user_upload_dir(request.state.user_id) / folder / filename
    if not path.is_file() or path.suffix.lower() not in (
        ALLOWED_FILE_EXTENSIONS | ALLOWED_IMAGE_EXTENSIONS
    ):
        raise HTTPException(status_code=404, detail="Media not found.")
    return FileResponse(path)


@app.post("/images/generate", response_model=GeneratedImageOut)
def generate_account_image(
    request_body: GenerateImageRequest,
    request: Request,
) -> GeneratedImageOut:
    prompt = request_body.prompt.strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="Describe the image you want.")
    if len(prompt) > MAX_IMAGE_PROMPT_LENGTH:
        raise HTTPException(
            status_code=400,
            detail=f"Prompt must be at most {MAX_IMAGE_PROMPT_LENGTH} characters.",
        )

    user_token = active_user_id.set(request.state.user_id)
    try:
        result = generate_image.invoke({"prompt": prompt})
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Image generation failed ({type(exc).__name__}): {exc}",
        ) from exc
    finally:
        active_user_id.reset(user_token)

    if not isinstance(result, str) or not result.startswith(GENERATED_IMAGE_MARKER):
        detail = result.removeprefix("Image generation error: ").strip() if isinstance(result, str) else ""
        raise HTTPException(
            status_code=502,
            detail=detail or "Image generation failed. Please try again.",
        )

    filename = result[len(GENERATED_IMAGE_MARKER):].strip()
    if not re.fullmatch(r"[a-f0-9]{16}\.png", filename):
        raise HTTPException(status_code=502, detail="Image generation returned an invalid result.")
    path = get_generated_image_dir(request.state.user_id) / filename
    try:
        created_at = path.stat().st_mtime
    except OSError as exc:
        raise HTTPException(status_code=500, detail="Generated image could not be saved.") from exc

    return GeneratedImageOut(
        filename=filename,
        url=f"/generated-images/{filename}",
        created_at=created_at,
    )


@app.post("/threads", response_model=CreateThreadResponse)
def create_thread() -> CreateThreadResponse:
    """
    Create a new (client-side) thread id.

    A thread only becomes visible in GET /threads once it has at least
    one checkpointed message, exactly like app.py's behavior today —
    there is no separate "thread creation" record on the backend.
    """

    return CreateThreadResponse(thread_id=str(uuid.uuid4()))


@app.get("/threads", response_model=list[ThreadSummary])
def list_threads(request: Request) -> list[ThreadSummary]:
    user_id = request.state.user_id

    try:
        threads = get_all_saved_threads(user_id, raise_errors=True)
        deleted = get_deleted_threads(user_id)
        pinned = get_pinned_threads(user_id)
        renamed = get_renamed_titles(user_id)
        archived = get_archived_threads(user_id)
    except Exception as exc:
        logger.exception("Could not load the authenticated user's thread list.")
        raise HTTPException(
            status_code=500,
            detail="Could not load conversations right now.",
        ) from exc

    return [
        ThreadSummary(
            thread_id=thread_id,
            title=renamed.get(thread_id, title),
            pinned=thread_id in pinned,
            archived=thread_id in archived,
        )
        for thread_id, title in threads.items()
        if thread_id not in deleted
    ]


@app.get("/threads/{thread_id}/messages", response_model=list[MessageOut])
def get_messages(thread_id: str, request: Request) -> list[MessageOut]:
    user_id = request.state.user_id

    if not thread_id.strip():
        raise HTTPException(status_code=400, detail="A valid thread_id is required.")

    try:
        if thread_id in get_deleted_threads(user_id):
            raise HTTPException(status_code=404, detail="Conversation not found.")
        history = get_thread_history(thread_id=thread_id, user_id=user_id)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Could not load conversation history.")
        raise HTTPException(
            status_code=500,
            detail="Could not load conversation history right now.",
        ) from exc

    return [MessageOut(**message) for message in history]


@app.delete("/threads/{thread_id}", response_model=DeleteThreadResponse)
def delete_thread_endpoint(thread_id: str, request: Request) -> DeleteThreadResponse:
    user_id = request.state.user_id

    if not thread_id.strip():
        raise HTTPException(status_code=400, detail="A valid thread_id is required.")

    # Ownership guard: deleting also removes the stored checkpoint, so
    # only act on threads that belong to this user. Anything else is
    # treated as already gone (idempotent, and reveals nothing about
    # other users' threads).
    try:
        owned_threads = get_all_saved_threads(user_id)
    except Exception as exc:
        logger.exception("Could not verify thread ownership before deletion.")
        raise HTTPException(
            status_code=500,
            detail="Could not verify the conversation before deleting it.",
        ) from exc

    if thread_id not in owned_threads:
        return DeleteThreadResponse(deleted=True, cleanup_warning=None)

    deleted_ok, cleanup_error = store_delete_thread(thread_id, user_id)

    if not deleted_ok:
        raise HTTPException(status_code=500, detail=cleanup_error or "The chat could not be deleted.")

    return DeleteThreadResponse(deleted=True, cleanup_warning=cleanup_error)


@app.post("/threads/{thread_id}/pin", response_model=PinResponse)
def pin_thread_endpoint(thread_id: str, request: Request) -> PinResponse:

    try:
        store_pin_thread(thread_id, request.state.user_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return PinResponse(pinned=True)


@app.post("/threads/{thread_id}/unpin", response_model=PinResponse)
def unpin_thread_endpoint(thread_id: str, request: Request) -> PinResponse:

    try:
        store_unpin_thread(thread_id, request.state.user_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return PinResponse(pinned=False)


@app.post("/threads/{thread_id}/archive", response_model=ArchiveResponse)
def archive_thread_endpoint(thread_id: str, request: Request) -> ArchiveResponse:
    """Archive a thread — hides it from the main list without deleting
    it, same lifecycle as pin/unpin."""

    try:
        store_archive_thread(thread_id, request.state.user_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return ArchiveResponse(archived=True)


@app.post("/threads/{thread_id}/unarchive", response_model=ArchiveResponse)
def unarchive_thread_endpoint(thread_id: str, request: Request) -> ArchiveResponse:

    try:
        store_unarchive_thread(thread_id, request.state.user_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return ArchiveResponse(archived=False)


@app.put("/threads/{thread_id}/rename", response_model=ThreadSummary)
def rename_thread_endpoint(
    thread_id: str,
    request_body: RenameThreadRequest,
    request: Request,
) -> ThreadSummary:
    """
    Set a custom display title for a thread, overriding the
    auto-generated one. Stored in ui.sqlite (renamed_threads), the same
    way pins and deletions are — the LangGraph checkpoint itself is
    never touched.
    """

    user_id = request.state.user_id

    if not thread_id.strip():
        raise HTTPException(status_code=400, detail="A valid thread_id is required.")

    try:
        pinned = get_pinned_threads(user_id)
        archived = get_archived_threads(user_id)
    except (OSError, sqlite3.Error) as exc:
        logger.exception("Could not read conversation metadata before rename.")
        raise HTTPException(
            status_code=500,
            detail="Could not load conversation metadata right now.",
        ) from exc

    try:
        store_rename_thread(thread_id, user_id, request_body.title)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (OSError, sqlite3.Error) as exc:
        logger.exception("Could not save renamed conversation title.")
        raise HTTPException(
            status_code=500,
            detail="Could not update the conversation title right now.",
        ) from exc

    return ThreadSummary(
        thread_id=thread_id,
        title=request_body.title.strip(),
        pinned=thread_id in pinned,
        archived=thread_id in archived,
    )


@app.post("/threads/{thread_id}/edit", response_model=EditResponse)
def edit_last_message(thread_id: str, request: Request) -> EditResponse:
    """
    Remove the most recent user message (and everything after it) from
    the checkpoint, so the frontend can resend edited text as a fresh
    message via POST /threads/{thread_id}/messages/stream.

    This wraps agent.graph.remove_last_turn() directly — same tail-only
    edit semantics as app.py's edit feature (see graph.py's docstring on
    remove_last_turn for why only the last turn is ever touched).
    """

    if not thread_id.strip():
        raise HTTPException(status_code=400, detail="A valid thread_id is required.")

    try:
        if thread_id in get_deleted_threads(request.state.user_id):
            raise HTTPException(status_code=404, detail="Conversation not found.")
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Could not verify the conversation before editing.")
        raise HTTPException(
            status_code=500,
            detail="Could not verify the conversation right now.",
        ) from exc

    removed = remove_last_turn(
        thread_id=thread_id,
        user_id=request.state.user_id,
    )

    return EditResponse(removed=removed)


@app.get("/threads/{thread_id}/export")
@app.get("/threads/{thread_id}/export.md")
def export_thread(thread_id: str, request: Request) -> Response:

    if not thread_id.strip():
        raise HTTPException(status_code=400, detail="A valid thread_id is required.")

    user_id = request.state.user_id
    try:
        if thread_id in get_deleted_threads(user_id):
            raise HTTPException(status_code=404, detail="Conversation not found.")
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Could not verify conversation deletion status.")
        raise HTTPException(
            status_code=500,
            detail="Could not verify the conversation right now.",
        ) from exc

    try:
        owned_threads = get_all_saved_threads(user_id)
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Could not verify thread ownership: {exc}"
        ) from exc
    if thread_id not in owned_threads:
        raise HTTPException(status_code=404, detail="Conversation not found.")

    try:
        history = get_thread_history(
            thread_id=thread_id,
            user_id=user_id,
        )
    except Exception as exc:
        logger.exception("Could not load conversation history for export.")
        raise HTTPException(
            status_code=500,
            detail="Could not load conversation history right now.",
        ) from exc

    title = get_renamed_titles(user_id).get(thread_id, owned_threads[thread_id])
    lines = [
        f"# {title}",
        "",
        f"_Exported {date.today().isoformat()}_",
        "",
    ]

    if not history:
        lines.append("_This conversation has no messages yet._")

    for message in history:
        content = (message.get("content") or "").strip()

        if not content:
            continue

        speaker = "You" if message.get("role") == "user" else "Assistant"
        lines.extend([f"## {speaker}", "", content, ""])

    transcript = "\n".join(lines).strip() + "\n"

    return Response(
        content=transcript,
        media_type="text/markdown",
        headers={
            "Content-Disposition": (
                f'attachment; filename="chat_{_safe_path_part(thread_id)[:8]}.md"'
            )
        },
    )


# ============================================================
# CHAT STREAMING (SSE)
# ============================================================

@app.post("/threads/{thread_id}/messages/stream")
async def send_message_stream(
    thread_id: str,
    request: Request,
) -> StreamingResponse:
    """
    Send a message and stream the reply as Server-Sent Events.

    Event types:
      "text"     — {"text": "..."} incremental assistant tokens from
                   "messages", with an "updates" fallback for nodes that
                   did not emit message tokens.
      "image"    — {"url": "/generated-images/<file>"} an image made
                   by the generate_image tool.
      "activity" — {"message": "Thinking..."} generic activity from the
                   "custom" stream_mode; tool-specific labels stay private.
      "done"     — {} the turn finished normally.
      "error"    — {"message": "..."} something failed; no more events
                   follow.
    """

    user_id = request.state.user_id

    if not thread_id.strip():
        raise HTTPException(status_code=400, detail="A valid thread_id is required.")

    try:
        if thread_id in get_deleted_threads(user_id):
            raise HTTPException(status_code=404, detail="Conversation not found.")
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Could not verify conversation state before sending a message.")
        raise HTTPException(
            status_code=500,
            detail="Could not verify the conversation right now.",
        ) from exc

    body = await _read_limited_request_body(
        request, _max_send_message_request_bytes()
    )
    try:
        request_body = SendMessageRequest.model_validate_json(body)
    except PydanticValidationError as exc:
        raise RequestValidationError(exc.errors(), body=body) from exc

    content = (request_body.content or "").strip()

    if len(content) > MAX_PROMPT_CHARS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Message is too long ({len(content)} characters). "
                f"Please keep it under {MAX_PROMPT_CHARS} characters."
            ),
        )

    if len(request_body.images) > MAX_IMAGES_PER_REQUEST:
        raise HTTPException(
            status_code=400,
            detail=(
                f"You can send at most {MAX_IMAGES_PER_REQUEST} images per "
                "request."
            ),
        )

    if not content and not request_body.images and not request_body.files:
        raise HTTPException(
            status_code=400,
            detail="Provide a message, an image, or a file.",
        )

    # Re-validate that any referenced uploaded files exist AND belong to
    # this user's upload folder. This blocks a client from passing an
    # arbitrary server path (for example a system file) as an
    # "uploaded" file, and lets us return a clean 400 instead of an SSE
    # "error" event mid-stream.
    for file_payload in request_body.files:
        if not _is_user_upload_path(file_payload.file_path, user_id):
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Uploaded file '{file_payload.filename}' could not be "
                    "found. Please re-upload it."
                ),
            )

    agent_message: dict[str, Any] = {
        "role": "user",
        "content": content,
    }

    if request_body.images:
        validated_images: list[tuple[str, bytes]] = []
        try:
            for image in request_body.images:
                max_encoded_length = 4 * math.ceil(
                    MAX_IMAGE_MB * 1024 * 1024 / 3
                )
                if len(image.image_bytes) > max_encoded_length:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Image '{image.filename}' exceeds the {MAX_IMAGE_MB:g} MB limit.",
                    )
                try:
                    raw_image = base64.b64decode(image.image_bytes, validate=True)
                except (binascii.Error, ValueError) as exc:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Image '{image.filename}' has invalid base64 data.",
                    ) from exc
                if not raw_image:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Image '{image.filename}' is empty.",
                    )
                if len(raw_image) > MAX_IMAGE_MB * 1024 * 1024:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Image '{image.filename}' exceeds the {MAX_IMAGE_MB:g} MB limit.",
                    )
                suffix = Path(image.filename).suffix.lower()
                if suffix not in ALLOWED_IMAGE_EXTENSIONS:
                    suffix = {
                        "image/jpeg": ".jpg",
                        "image/png": ".png",
                        "image/webp": ".webp",
                        "image/gif": ".gif",
                    }.get(image.image_type.lower(), ".png")
                validated_images.append((suffix, raw_image))
        except HTTPException:
            raise

        try:
            await run_in_threadpool(
                _save_message_images,
                user_id,
                thread_id,
                validated_images,
            )
        except UserStorageLimitExceeded as exc:
            raise HTTPException(status_code=413, detail=str(exc)) from exc
        except FileLockTimeout as exc:
            raise HTTPException(
                status_code=503,
                detail="Account storage is busy. Please try again in a moment.",
            ) from exc
        except OSError as exc:
            raise HTTPException(
                status_code=500, detail=f"Could not save uploaded images: {exc}"
            ) from exc

        agent_message["images"] = [
            {
                "image_bytes": image.image_bytes,
                "image_type": image.image_type,
                "filename": image.filename,
            }
            for image in request_body.images
        ]

    if request_body.files:
        agent_message["files"] = [
            {
                "filename": file_payload.filename,
                "file_path": file_payload.file_path,
            }
            for file_payload in request_body.files
        ]

    def event_stream():
        """
        A plain (non-async) generator: agent.graph.stream_agent() makes
        blocking calls (SQLite, Groq, requests), so this intentionally
        avoids `async def` here — Starlette runs a sync generator passed
        to StreamingResponse in a thread pool automatically, keeping the
        event loop free instead of blocking it.
        """

        try:
            citations: dict[tuple[str, int | None], dict[str, object]] = {}
            web_citations: dict[str, dict[str, object]] = {}
            streamed_text_nodes: set[str] = set()
            for stream_mode, chunk in stream_agent(
                user_id=user_id,
                messages=[agent_message],
                thread_id=thread_id,
                research_mode=request_body.research_mode,
                stream_tokens=True,
            ):

                if stream_mode == "custom":
                    if isinstance(chunk, dict) and chunk.get("type") == "plan":
                        steps = chunk.get("steps")
                        if isinstance(steps, list):
                            yield format_sse("plan", {"steps": steps})
                        continue
                    if isinstance(chunk, dict) and chunk.get("event") == "citation":
                        citation = chunk.get("citation")
                        if isinstance(citation, dict):
                            if citation.get("type") == "web":
                                source_title = citation.get("title")
                                source_url = citation.get("url")
                                if (
                                    isinstance(source_title, str)
                                    and source_title.strip()
                                    and isinstance(source_url, str)
                                    and len(source_url) <= 2048
                                ):
                                    try:
                                        parsed_url = urlsplit(source_url)
                                        parsed_url.port
                                        valid_url = (
                                            parsed_url.scheme.lower()
                                            in {"http", "https"}
                                            and bool(parsed_url.hostname)
                                            and parsed_url.username is None
                                            and parsed_url.password is None
                                        )
                                    except ValueError:
                                        valid_url = False
                                    if valid_url:
                                        web_citations[source_url] = {
                                            "type": "web",
                                            "title": source_title.strip()[:300],
                                            "url": source_url,
                                        }
                                continue
                            source_file = citation.get("file")
                            page = citation.get("page")
                            preview = citation.get("preview")
                            if isinstance(source_file, str) and source_file.strip():
                                citation_page = page if isinstance(page, int) else None
                                key = (source_file, citation_page)
                                citations[key] = {
                                    "file": source_file,
                                    "page": citation_page,
                                    "preview": preview if isinstance(preview, str) else "",
                                }
                        continue
                    label = extract_activity_message(chunk)
                    if label:
                        yield format_sse("activity", {"message": "Thinking..."})
                    continue

                if stream_mode == "messages":
                    if not isinstance(chunk, tuple) or len(chunk) != 2:
                        continue
                    message_chunk, metadata = chunk
                    node_name = (
                        metadata.get("langgraph_node")
                        if isinstance(metadata, dict)
                        else None
                    )
                    if node_name not in {"assistant", "research_synthesize"}:
                        continue
                    content = getattr(message_chunk, "content", "")
                    if isinstance(content, str):
                        text = content
                    elif isinstance(content, list):
                        text = "".join(
                            str(block.get("text", ""))
                            for block in content
                            if isinstance(block, dict)
                            and block.get("type") == "text"
                        )
                    else:
                        text = ""
                    if text:
                        streamed_text_nodes.add(node_name)
                        yield format_sse("text", {"text": text})
                    continue

                # stream_mode == "updates"
                image_filename = extract_generated_image_filename(chunk)
                if image_filename:
                    yield format_sse(
                        "image", {"url": f"/generated-images/{image_filename}"}
                    )
                    continue

                text_node = next(
                    (
                        node_name
                        for node_name in ("assistant", "research_synthesize")
                        if isinstance(chunk, dict) and node_name in chunk
                    ),
                    None,
                )
                if text_node in streamed_text_nodes:
                    continue
                text = extract_updates_text(chunk)
                if text:
                    yield format_sse("text", {"text": text})

            all_citations = [*citations.values(), *web_citations.values()]
            if all_citations:
                yield format_sse("citations", {"items": all_citations})
            yield format_sse("done", {})

        except Exception:
            # Validation errors from parse_input_messages, Groq/network
            # failures not already caught inside assistant_node, etc.
            # Never let an exception crash the HTTP response silently —
            # always tell the client the turn failed.
            logger.exception("Agent response streaming failed.")
            yield format_sse(
                "error",
                {"message": "An unexpected upstream error occurred."},
            )

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# ============================================================
# FILE UPLOAD + INGESTION
# ============================================================

def _validate_upload(
    filename: str,
    file_bytes: bytes,
    *,
    allowed_extensions: set[str],
    max_mb: float,
) -> None:

    if not filename:
        raise ValueError("The uploaded file has no filename.")

    suffix = Path(filename).suffix.lower()

    if suffix not in allowed_extensions:
        raise ValueError(f"Unsupported file type: {filename}")

    if not file_bytes:
        raise ValueError(f"File '{filename}' appears to be empty.")

    size_mb = len(file_bytes) / (1024 * 1024)

    if size_mb > max_mb:
        raise ValueError(
            f"File '{filename}' is {size_mb:.1f} MB. "
            f"Maximum allowed is {max_mb:g} MB."
        )


def _save_upload(
    filename: str,
    file_bytes: bytes,
    thread_id: str,
    user_id: str,
) -> Path:
    """
    Saves under UPLOAD_DIR/<user>/<thread>/. Both folder names are
    sanitised, so a crafted thread_id such as "../../x" can never
    write outside the upload directory.
    """

    thread_dir = _user_upload_dir(user_id) / _safe_path_part(thread_id)
    thread_dir.mkdir(parents=True, exist_ok=True)

    safe_name = Path(filename).name or "uploaded-file"
    saved_path = thread_dir / f"{uuid.uuid4().hex[:12]}_{safe_name}"

    with reserve_user_storage(
        user_id,
        upload_dir=UPLOAD_DIR,
        generated_image_dir=get_generated_image_dir(user_id).parent,
        lock_dir=DATA_DIR / ".storage-locks",
        max_bytes=MAX_USER_STORAGE_BYTES,
        requested_bytes=len(file_bytes),
    ):
        saved_path.write_bytes(file_bytes)

    return saved_path


def _save_message_images(
    user_id: str,
    thread_id: str,
    images: list[tuple[str, bytes]],
) -> None:
    """Persist chat images under the same account quota as uploads."""

    image_upload_dir = _user_upload_dir(user_id) / _safe_path_part(thread_id)
    saved_paths: list[Path] = []

    with reserve_user_storage(
        user_id,
        upload_dir=UPLOAD_DIR,
        generated_image_dir=get_generated_image_dir(user_id).parent,
        lock_dir=DATA_DIR / ".storage-locks",
        max_bytes=MAX_USER_STORAGE_BYTES,
        requested_bytes=sum(len(image_bytes) for _, image_bytes in images),
    ):
        image_upload_dir.mkdir(parents=True, exist_ok=True)
        try:
            for suffix, image_bytes in images:
                saved_path = image_upload_dir / f"{uuid.uuid4().hex[:16]}{suffix}"
                saved_path.write_bytes(image_bytes)
                saved_paths.append(saved_path)
        except OSError:
            for saved_path in saved_paths:
                try:
                    saved_path.unlink(missing_ok=True)
                except OSError:
                    logger.exception("Could not remove a partially saved chat image.")
            raise


@app.post("/files/upload", response_model=list[UploadedFileResult])
async def upload_files(
    request: Request,
    thread_id: str = Form(...),
    files: list[UploadFile] = File(...),
) -> list[UploadedFileResult]:
    """
    Save each file, then ingest it into FAISS via rag.ingest.ingest_file()
    exactly as app.py does. Files are processed independently — one
    file's validation/ingestion failure does not block the others, and
    the response reports a per-file result.
    """

    user_id = request.state.user_id

    if not thread_id.strip():
        raise HTTPException(status_code=400, detail="A valid thread_id is required.")

    if not files:
        raise HTTPException(status_code=400, detail="No files were provided.")

    if len(files) > MAX_UPLOAD_FILES:
        raise HTTPException(
            status_code=400,
            detail=f"You can upload at most {MAX_UPLOAD_FILES} files at once.",
        )

    size_error = _upload_content_length_error(
        request.headers.get("content-length")
    )
    if size_error:
        status_code, detail = size_error
        raise HTTPException(status_code=status_code, detail=detail)

    results: list[UploadedFileResult] = []
    max_file_bytes = int(MAX_FILE_MB * 1024 * 1024)

    for uploaded_file in files:

        filename = uploaded_file.filename or "uploaded-file"

        try:
            file_bytes = await _read_limited_upload(
                uploaded_file, max_file_bytes
            )
        except Exception as exc:
            results.append(
                UploadedFileResult(
                    filename=filename,
                    error=f"Could not read the upload: {exc}",
                )
            )
            continue

        if len(file_bytes) > max_file_bytes:
            results.append(
                UploadedFileResult(
                    filename=filename,
                    error=f"File '{filename}' exceeds maximum limit of {MAX_FILE_MB:g} MB.",
                )
            )
            continue

        try:
            _validate_upload(
                filename,
                file_bytes,
                allowed_extensions=ALLOWED_FILE_EXTENSIONS,
                max_mb=MAX_FILE_MB,
            )
        except ValueError as exc:
            results.append(UploadedFileResult(filename=filename, error=str(exc)))
            continue

        try:
            saved_path = await run_in_threadpool(
                _save_upload,
                filename,
                file_bytes,
                thread_id,
                user_id,
            )
        except UserStorageLimitExceeded as exc:
            results.append(UploadedFileResult(filename=filename, error=str(exc)))
            continue
        except FileLockTimeout:
            results.append(
                UploadedFileResult(
                    filename=filename,
                    error="Account storage is busy. Please try again in a moment.",
                )
            )
            continue
        except OSError as exc:
            results.append(
                UploadedFileResult(
                    filename=filename,
                    error=f"Could not save the file: {exc}",
                )
            )
            continue

        # Collect ingestion progress messages for this file. progress_context
        # is a contextvars.ContextVar read by rag.ingest.emit_ingest_event();
        # setting it here lets us capture the same progress log app.py's
        # st.status widget shows, without changing ingest.py at all.
        progress_log: list[str] = []

        def _on_progress(event: dict, _log=progress_log) -> None:
            message = event.get("message")
            if isinstance(message, str):
                _log.append(message)

        progress_token = progress_context.set(_on_progress)

        try:
            chunk_count = await run_in_threadpool(
                ingest_file, str(saved_path), user_id
            )

            results.append(
                UploadedFileResult(
                    filename=filename,
                    file_path=str(saved_path),
                    chunks=chunk_count,
                    progress=progress_log,
                )
            )

        except FileLockTimeout:
            results.append(
                UploadedFileResult(
                    filename=filename,
                    file_path=str(saved_path),
                    error=(
                        "The knowledge base is busy processing another "
                        "file. Please try again in a moment."
                    ),
                    progress=progress_log,
                )
            )

        except (ValueError, FileNotFoundError, PermissionError) as exc:
            results.append(
                UploadedFileResult(
                    filename=filename,
                    file_path=str(saved_path),
                    error=str(exc),
                    progress=progress_log,
                )
            )

        except Exception:
            logger.exception("Unexpected error while ingesting an uploaded file.")
            results.append(
                UploadedFileResult(
                    filename=filename,
                    file_path=str(saved_path),
                    error="An unexpected upstream error occurred.",
                    progress=progress_log,
                )
            )

        finally:
            progress_context.reset(progress_token)

    return results


# ============================================================
# VOICE
# ============================================================

ALLOWED_AUDIO_MIME_TYPES = {
    "audio/webm",
    "audio/ogg",
    "audio/oga",
    "audio/mp4",
    "audio/m4a",
    "audio/mpeg",
    "audio/wav",
    "audio/x-wav",
    "audio/mp3",
}
ALLOWED_AUDIO_EXTENSIONS = {
    ".webm",
    ".ogg",
    ".oga",
    ".mp4",
    ".m4a",
    ".mp3",
    ".mpeg",
    ".wav",
}
@app.post("/voice/transcribe", response_model=TranscribeResponse)
async def voice_transcribe(audio: UploadFile = File(...)) -> TranscribeResponse:
    content_type = (audio.content_type or "").lower()
    suffix = Path(audio.filename or "").suffix.lower()

    normalized_content_type = content_type.split(";", 1)[0].strip()
    if (
        normalized_content_type not in ALLOWED_AUDIO_MIME_TYPES
        and suffix not in ALLOWED_AUDIO_EXTENSIONS
    ):
        raise HTTPException(
            status_code=400,
            detail="Unsupported audio format. Please use webm, ogg, mp4, mpeg, or wav audio.",
        )

    try:
        audio_bytes = await _read_limited_upload(audio, MAX_AUDIO_BYTES)
    except Exception as exc:
        raise HTTPException(
            status_code=400, detail=f"Could not read the recording: {exc}"
        ) from exc

    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Audio recording is empty.")

    if len(audio_bytes) > MAX_AUDIO_BYTES:
        raise HTTPException(
            status_code=413,
            detail=(
                "Audio recording exceeds the "
                f"{MAX_AUDIO_BYTES / (1024 * 1024):g} MB limit. "
                "Please record a shorter message."
            ),
        )

    filename = audio.filename or ("audio.webm" if "webm" in content_type else "audio.wav")

    try:
        text = await run_in_threadpool(transcribe_audio, audio_bytes, filename)

    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    except RuntimeError as exc:
        logger.exception("Speech transcription failed.")
        raise HTTPException(
            status_code=502,
            detail="An unexpected upstream error occurred.",
        ) from exc

    except Exception as exc:
        logger.exception("Speech transcription failed.")
        raise HTTPException(
            status_code=502,
            detail="An unexpected upstream error occurred.",
        ) from exc

    if not text.strip():
        logger.warning("Speech transcription provider returned an empty transcript.")
        raise HTTPException(
            status_code=502,
            detail="No speech was recognized. Please try recording again.",
        )

    return TranscribeResponse(text=text)


@app.post("/voice/speak")
async def voice_speak(request: SpeakRequest) -> Response:

    text = (request.text or "").strip()

    if not text:
        raise HTTPException(status_code=400, detail="Text cannot be empty.")

    try:
        audio_bytes = await run_in_threadpool(text_to_speech, text)

    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    except Exception as exc:
        logger.exception("Speech generation failed.")
        raise HTTPException(
            status_code=502,
            detail="An unexpected upstream error occurred.",
        ) from exc

    if not audio_bytes:
        raise HTTPException(
            status_code=502, detail="Audio generation returned no data."
        )

    return Response(content=audio_bytes, media_type="audio/mpeg")
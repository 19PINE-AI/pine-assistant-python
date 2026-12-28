"""
Sessions REST API — spec section 4.3.
"""

from __future__ import annotations

import math
import re
from datetime import datetime
from enum import Enum
from typing import Any, Literal, get_args

from pydantic import ValidationError

from pine_assistant.errors import PineAIError, SessionError
from pine_assistant.models.session import (
    AIDisclosure,
    CallArtifacts,
    CallArtifactsEncryption,
    CallerID,
    CallLimits,
    RecordingDisclosure,
    SessionConfig,
    SessionHistoryPage,
    SessionInfo,
    SessionListResponse,
    SessionMessageStatus,
    SessionOutcomesPage,
)
from pine_assistant.transport.http import HttpClient, SyncHttpClient

_CALL_ARTIFACTS_KEYS = frozenset({"files", "variants", "encryption"})
_CALL_ARTIFACT_FILES = ("audio", "transcript")
_CALL_ARTIFACT_VARIANTS = ("redacted", "unredacted")
_DECIMAL_ID = re.compile(r"[1-9][0-9]{0,18}")
_MAX_DECIMAL_ID = 9223372036854775807
_CLIENT_NOW_DATE = re.compile(r"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})(?:\.\d+)?(?:Z|[+-](?:[01]\d|2[0-3]):[0-5]\d)")


def _is_calendar_time(text: str) -> bool:
    try:
        datetime.fromisoformat(text)
    except ValueError:
        return False
    else:
        return True


def validate_client_now_date(value: str | None) -> str | None:
    """Check the backend's rule: an RFC 3339 time with a UTC offset, such as ``2026-10-21T09:00:00-04:00``.

    Pine reads only the offset, as the user's time zone. A value without one
    would be dropped by the backend, so it is refused here.
    """
    if value is None:
        return None
    match = _CLIENT_NOW_DATE.fullmatch(value) if isinstance(value, str) else None
    if match is None or not _is_calendar_time(match.group(1)):
        raise ValueError("client_now_date must be an RFC 3339 time with a UTC offset, such as 2026-10-21T09:00:00-04:00")
    return value


def _caller_id(caller_id: CallerID) -> CallerID:
    if caller_id not in get_args(CallerID):
        raise ValueError('caller_id must be "user" or "platform"')
    return caller_id


def _ai_disclosure(ai_disclosure: AIDisclosure) -> AIDisclosure:
    if ai_disclosure not in get_args(AIDisclosure):
        raise ValueError('ai_disclosure must be "disabled", "on_request" or "proactive"')
    return ai_disclosure


def _recording_disclosure(recording_disclosure: RecordingDisclosure) -> RecordingDisclosure:
    if recording_disclosure not in get_args(RecordingDisclosure):
        raise ValueError('recording_disclosure must be "disabled" or "proactive"')
    return recording_disclosure


def _choices(values: Any, allowed: tuple[str, ...], field: str) -> list[str]:
    if not isinstance(values, (list, tuple)) or not values or not all(value in allowed for value in values):
        raise ValueError(f"{field} must be a non-empty list of " + " and ".join(f'"{value}"' for value in allowed))
    return list(values)


class _Unset(Enum):
    UNSET = "UNSET"


_UNSET = _Unset.UNSET


def _is_canonical_id(value: object) -> bool:
    return isinstance(value, str) and _DECIMAL_ID.fullmatch(value) is not None and int(value) <= _MAX_DECIMAL_ID


def _decimal_id(value: str | int, field: str) -> str:
    if isinstance(value, int) and not isinstance(value, bool):
        value = str(value)
    if not isinstance(value, str) or not _is_canonical_id(value):
        raise ValueError(
            f"{field} must be a decimal ID from 1 to 9223372036854775807, with no sign, spaces or leading zeros"
        )
    return value


def _encryption(encryption: Any) -> dict[str, str] | None:
    if encryption is None:
        return None
    if isinstance(encryption, CallArtifactsEncryption):
        if encryption.model_extra:
            raise ValueError("encryption has unknown members; it takes only key_id")
        encryption = {"key_id": encryption.key_id}
    if not isinstance(encryption, dict) or encryption.keys() != {"key_id"}:
        raise ValueError("encryption must be a dict with only key_id, or None")
    return {"key_id": _decimal_id(encryption["key_id"], "key_id")}


def _call_artifacts(call_artifacts: CallArtifacts | dict[str, Any]) -> dict[str, Any]:
    if isinstance(call_artifacts, CallArtifacts):
        if call_artifacts.model_extra:
            raise ValueError("call_artifacts has unknown members; it takes files, variants and encryption")
        call_artifacts = {
            "files": call_artifacts.files,
            "variants": call_artifacts.variants,
            "encryption": call_artifacts.encryption,
        }
    if (
        not isinstance(call_artifacts, dict)
        or not call_artifacts.keys() <= _CALL_ARTIFACTS_KEYS
        or not {"files", "variants"} <= call_artifacts.keys()
    ):
        raise ValueError("call_artifacts must be a dict with files and variants, and optionally encryption")
    body: dict[str, Any] = {
        "files": _choices(call_artifacts["files"], _CALL_ARTIFACT_FILES, "files"),
        "variants": _choices(call_artifacts["variants"], _CALL_ARTIFACT_VARIANTS, "variants"),
    }
    encryption = _encryption(call_artifacts.get("encryption"))
    if encryption is not None:
        body["encryption"] = encryption
    return body


def _call_limits(call_limits: CallLimits | dict[str, Any]) -> dict[str, Any]:
    if isinstance(call_limits, CallLimits):
        call_limits = call_limits.model_dump()
    if not isinstance(call_limits, dict) or call_limits.keys() != {"max_telephony_cost_usd"}:
        raise ValueError("call_limits must be a dict with only max_telephony_cost_usd")
    cost = call_limits["max_telephony_cost_usd"]
    if isinstance(cost, bool) or not isinstance(cost, (int, float)) or not math.isfinite(cost) or cost <= 0:
        raise ValueError("max_telephony_cost_usd must be a number above 0")
    return {"max_telephony_cost_usd": cost}


def _config_update(
    caller_id: CallerID | None,
    ai_disclosure: AIDisclosure | None,
    recording_disclosure: RecordingDisclosure | None,
    call_artifacts: CallArtifacts | dict[str, Any] | None | Literal[_Unset.UNSET],
    call_limits: CallLimits | dict[str, Any] | None | Literal[_Unset.UNSET],
) -> dict[str, Any]:
    body: dict[str, Any] = {}
    if caller_id is not None:
        body["caller_id"] = _caller_id(caller_id)
    if ai_disclosure is not None:
        body["ai_disclosure"] = _ai_disclosure(ai_disclosure)
    if recording_disclosure is not None:
        body["recording_disclosure"] = _recording_disclosure(recording_disclosure)
    if call_artifacts is None:
        body["call_artifacts"] = None
    elif call_artifacts is not _UNSET:
        body["call_artifacts"] = _call_artifacts(call_artifacts)
    if call_limits is None:
        body["call_limits"] = None
    elif call_limits is not _UNSET:
        body["call_limits"] = _call_limits(call_limits)
    if not body:
        raise ValueError("provide at least one session config setting")
    return body


def _config_path(session_id: str | int) -> str:
    return f"/v2/sessions/{_session_id(session_id)}/config"


def _session_id(session_id: str | int) -> str:
    if isinstance(session_id, bool) or not isinstance(session_id, (str, int)):
        raise ValueError("session_id must be a string or integer")
    value = str(session_id).strip()
    if not value.isdecimal() or int(value) <= 0:
        raise ValueError("session_id must be a positive decimal identifier")
    return value


def _parse_session(payload: Any) -> SessionInfo:
    try:
        return SessionInfo.model_validate(payload)
    except ValidationError:
        raise SessionError("Pine API returned an invalid session response", "invalid_response") from None


def _parse_session_config(payload: Any) -> SessionConfig:
    try:
        return SessionConfig.model_validate(payload)
    except ValidationError:
        raise SessionError("Pine API returned an invalid session config response", "invalid_response") from None


def _parse_session_list(payload: Any) -> SessionListResponse:
    try:
        return SessionListResponse.model_validate(payload)
    except ValidationError:
        raise SessionError("Pine API returned an invalid session list response", "invalid_response") from None


def _parse_message_status(payload: Any) -> SessionMessageStatus:
    try:
        return SessionMessageStatus.model_validate(payload)
    except ValidationError:
        raise SessionError("Pine API returned an invalid session message response", "invalid_response") from None


def _parse_outcomes_page(payload: Any) -> SessionOutcomesPage:
    try:
        return SessionOutcomesPage.model_validate(payload)
    except ValidationError:
        raise SessionError("Pine API returned an invalid session outcomes response", "invalid_response") from None


def _parse_history_page(payload: Any) -> SessionHistoryPage:
    try:
        return SessionHistoryPage.model_validate(payload)
    except ValidationError:
        raise SessionError("Pine API returned an invalid session history response", "invalid_response") from None


def _request_id(request_id: str | None) -> str | None:
    if request_id is None:
        return None
    if not isinstance(request_id, str):
        raise ValueError("request_id must be a string")
    if len(request_id) > 128 or any(not 0x21 <= ord(char) <= 0x7E for char in request_id):
        raise ValueError("request_id must contain at most 128 visible ASCII characters")
    return request_id or None


def _message_cursor(cursor: str | int, field: str) -> str:
    if isinstance(cursor, bool) or not isinstance(cursor, (str, int)):
        raise ValueError(f"{field} must be a decimal message identifier")
    value = str(cursor).strip()
    if not value.isdecimal():
        raise ValueError(f"{field} must be a decimal message identifier")
    return value


def _page_limit(limit: int) -> int:
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100:
        raise ValueError("limit must be between 1 and 100")
    return limit


def _session_error(exc: PineAIError) -> SessionError:
    """Translate transport failures without exposing an upstream response body."""
    code = exc.code
    input_state = (exc.details or {}).get("input_state")
    if isinstance(input_state, dict) and isinstance(input_state.get("code"), str):
        code = input_state["code"]
    return SessionError(str(exc), code, exc.details, status_code=exc.status_code)


class SessionsAPI:
    def __init__(self, http: HttpClient):
        self._http = http

    async def list(
        self, state: str | None = None, limit: int = 30, offset: int = 0, *, ensure_copilot: bool = False,
    ) -> SessionListResponse:
        """List sessions without creating a Copilot session by default."""
        if not 1 <= limit <= 100:
            raise ValueError("limit must be between 1 and 100")
        if offset < 0:
            raise ValueError("offset must be non-negative")
        params: dict[str, str | int] = {
            "limit": limit,
            "offset": offset,
            "ensure_copilot": str(ensure_copilot).lower(),
        }
        if state:
            params["state"] = state
        try:
            return _parse_session_list(await self._http.get("/v2/sessions", params=params))
        except PineAIError as exc:
            raise SessionError(str(exc), exc.code, status_code=exc.status_code) from exc

    async def get(self, session_id: str | int) -> SessionInfo:
        """Get session — spec 4.3.2"""
        try:
            return _parse_session(await self._http.get(f"/v2/sessions/{_session_id(session_id)}"))
        except PineAIError as exc:
            raise SessionError(str(exc), exc.code, status_code=exc.status_code) from exc

    async def get_config(self, session_id: str | int) -> SessionConfig:
        """Read the session config. Only managed users and test accounts may; others get 403."""
        try:
            return _parse_session_config(await self._http.get(_config_path(session_id)))
        except PineAIError as exc:
            raise _session_error(exc) from exc

    async def update_config(
        self,
        session_id: str | int,
        *,
        caller_id: CallerID | None = None,
        ai_disclosure: AIDisclosure | None = None,
        recording_disclosure: RecordingDisclosure | None = None,
        call_artifacts: CallArtifacts | dict[str, Any] | None | Literal[_Unset.UNSET] = _UNSET,
        call_limits: CallLimits | dict[str, Any] | None | Literal[_Unset.UNSET] = _UNSET,
    ) -> SessionConfig:
        """Update settings for the next calls the agent places in this session.

        Change only the settings given. For caller_id, ai_disclosure and
        recording_disclosure, ``None`` leaves the setting unchanged.
        Calls already placed keep their settings. A 503
        ``session_config_push_failed`` means the value is saved but delivery to
        the running agent was not confirmed; send the same value again. A 500
        normally means the change was not saved. After a timeout, a dropped
        connection or a 502/504 it may or may not be saved. If unsure, call
        :meth:`get_config` or send the same value again; resending is safe.

        caller_id selects the number the call shows. ``"user"``, or not set,
        presents the user's assistant number if it has one, else the user's
        phone, else a number of the platform's pool; ``"platform"`` presents a
        number of the platform's pool.

        ai_disclosure controls whether the assistant says it is an AI on the
        call. Managed users default to ``"proactive"`` and the server rejects
        ai_disclosure="disabled" for them with 400 ``invalid_request``; the
        server decides which modes a user may set. ai_disclosure="on_request"
        discloses AI identity only when asked.

        recording_disclosure="proactive" makes the assistant say on each call
        that it is recorded; it does not record. call_artifacts records the
        calls the agent places from now on: ``{"files": ["audio",
        "transcript"], "variants": ["redacted"]}``, with
        ``"encryption": {"key_id": ...}`` to encrypt every file. It replaces
        the stored value whole and needs recording_disclosure="proactive";
        the server refuses ``"unredacted"`` without encryption. Read the calls
        with ``phone_calls``.

        call_limits applies separately to each call the agent places to a third
        party. With ``{"max_telephony_cost_usd": 2}``, Pine limits the call to
        the number of whole seconds that 2 US dollars buys at the dialed
        number's rate, including ringing. It replaces the stored value whole.

        Unlike the other settings, ``None`` is sent for call_artifacts and
        call_limits, as ``None`` in :class:`SessionConfig` means: it stops
        recording or removes the limits. Leave the argument out to keep the
        stored value.
        """
        body = _config_update(caller_id, ai_disclosure, recording_disclosure, call_artifacts, call_limits)
        try:
            return _parse_session_config(await self._http.put(_config_path(session_id), body))
        except PineAIError as exc:
            raise _session_error(exc) from exc

    async def end_task(self, session_id: str | int) -> SessionInfo:
        """Request that an eligible continuous session be closed by its user.

        The backend may commit ``user_closed`` before a delivery failure is
        reported, so callers must query the session before retrying an
        uncertain request. This method does not retry the write.
        """
        try:
            response = await self._http.post(f"/v2/sessions/{_session_id(session_id)}/close")
        except PineAIError as exc:
            raise _session_error(exc) from exc
        return _parse_session(response.get("session") if isinstance(response, dict) else None)

    async def send_message(
        self,
        session_id: str | int,
        content: str,
        *,
        type: str | None = None,
        action: dict[str, Any] | None = None,
        attachments: list[dict[str, Any]] | None = None,
        library_artifact_ids: list[str] | None = None,
        referenced_sessions: list[dict[str, str]] | None = None,
        quote: dict[str, str] | None = None,
        client_now_date: str | None = None,
        request_id: str | None = None,
    ) -> SessionMessageStatus:
        """Persist and hand off a new user message without waiting for task completion.

        The acknowledgement's ``status`` is ``received``, ``delivered``,
        ``delivery_failed``, or ``failed``. Network failures leave whether the
        message was persisted unknown, so this method never retries a write.
        """
        if not isinstance(content, str):
            raise ValueError("content must be a string")
        final_request_id = _request_id(request_id)
        body: dict[str, Any] = {"content": content}
        for key, value in {
            "type": type,
            "action": action,
            "attachments": attachments,
            "library_artifact_ids": library_artifact_ids,
            "referenced_sessions": referenced_sessions,
            "quote": quote,
            "client_now_date": validate_client_now_date(client_now_date),
        }.items():
            if value is not None:
                body[key] = value
        headers = {"X-Request-ID": final_request_id} if final_request_id else None
        try:
            return _parse_message_status(
                await self._http.post(f"/v2/sessions/{_session_id(session_id)}/messages", body, headers=headers),
            )
        except PineAIError as exc:
            raise _session_error(exc) from exc

    async def outcomes(
        self, session_id: str | int, *, limit: int = 20, before: str | int | None = None,
    ) -> SessionOutcomesPage:
        """List persisted Outcomes newest first; follow ``next_cursor`` for older pages."""
        params: dict[str, str | int] = {"limit": _page_limit(limit)}
        if before is not None:
            params["before"] = _message_cursor(before, "before")
        try:
            return _parse_outcomes_page(
                await self._http.get(f"/v2/sessions/{_session_id(session_id)}/outcomes", params=params),
            )
        except PineAIError as exc:
            raise _session_error(exc) from exc

    async def history(
        self, session_id: str | int, *, limit: int = 30, before_message_id: str | int | None = None,
    ) -> SessionHistoryPage:
        """Read stored visible messages newest first; follow ``next_message_id`` for older pages."""
        params: dict[str, str | int] = {"limit": _page_limit(limit)}
        if before_message_id is not None:
            params["before_message_id"] = _message_cursor(before_message_id, "before_message_id")
        try:
            return _parse_history_page(
                await self._http.get(f"/v2/sessions/{_session_id(session_id)}/messages", params=params),
            )
        except PineAIError as exc:
            raise _session_error(exc) from exc

    async def create(self) -> dict[str, Any]:
        """Create session — spec 4.3.3"""
        return await self._http.post("/v2/sessions")

    async def delete(self, session_id: str, force_delete: bool = False) -> Any:
        """Delete session — spec 4.3.4"""
        params = {"force_delete": "true"} if force_delete else None
        return await self._http.delete(f"/v2/sessions/{session_id}", params=params)

    async def start_task(self, session_id: str) -> dict[str, Any]:
        """Start task — spec 4.3.9"""
        return await self._http.post(f"/v2/sessions/{session_id}/start")

    async def stop_task(self, session_id: str) -> dict[str, Any]:
        """Stop task — spec 4.3.10"""
        return await self._http.post(f"/v2/sessions/{session_id}/stop")

    async def update_scheduled_call_reminder(
        self, session_id: str, message_id: str, scheduled_time: str, enabled: bool,
    ) -> dict[str, Any]:
        """Update scheduled call reminder — spec 4.3.5"""
        return await self._http.put(f"/v2/sessions/{session_id}/scheduled-call-reminder", {
            "message_id": message_id,
            "scheduled_time": scheduled_time,
            "scheduled_call_reminder": enabled,
        })

    async def social_share(
        self, session_id: str, platform: str, shared_url: str,
    ) -> dict[str, Any]:
        """Social share — spec 4.3.11. Earn credits for sharing results."""
        return await self._http.post(f"/v2/sessions/{session_id}/social-share", {
            "metadata": {"platform": platform, "shared_url": shared_url},
        })

    async def upload_attachment(self, file_path: str) -> list[dict[str, Any]]:
        """Upload attachment — spec 4.4.1. Multipart form upload."""
        return await self._http.upload("/v2/attachments", file_path)

    async def delete_attachment(self, attachment_id: str) -> None:
        """Delete attachment — spec 4.4.2"""
        await self._http.delete(f"/v2/attachments/{attachment_id}")


class SyncSessionsAPI:
    """Synchronous REST session resource used by :class:`pine_assistant.PineAI`."""

    def __init__(self, http: SyncHttpClient):
        self._http = http

    def list(
        self, state: str | None = None, limit: int = 30, offset: int = 0, *, ensure_copilot: bool = False,
    ) -> SessionListResponse:
        if not 1 <= limit <= 100:
            raise ValueError("limit must be between 1 and 100")
        if offset < 0:
            raise ValueError("offset must be non-negative")
        params: dict[str, str | int] = {
            "limit": limit,
            "offset": offset,
            "ensure_copilot": str(ensure_copilot).lower(),
        }
        if state:
            params["state"] = state
        try:
            return _parse_session_list(self._http.get("/v2/sessions", params=params))
        except PineAIError as exc:
            raise SessionError(str(exc), exc.code, status_code=exc.status_code) from exc

    def get(self, session_id: str | int) -> SessionInfo:
        try:
            return _parse_session(self._http.get(f"/v2/sessions/{_session_id(session_id)}"))
        except PineAIError as exc:
            raise SessionError(str(exc), exc.code, status_code=exc.status_code) from exc

    def get_config(self, session_id: str | int) -> SessionConfig:
        try:
            return _parse_session_config(self._http.get(_config_path(session_id)))
        except PineAIError as exc:
            raise _session_error(exc) from exc

    def update_config(
        self,
        session_id: str | int,
        *,
        caller_id: CallerID | None = None,
        ai_disclosure: AIDisclosure | None = None,
        recording_disclosure: RecordingDisclosure | None = None,
        call_artifacts: CallArtifacts | dict[str, Any] | None | Literal[_Unset.UNSET] = _UNSET,
        call_limits: CallLimits | dict[str, Any] | None | Literal[_Unset.UNSET] = _UNSET,
    ) -> SessionConfig:
        """Update next-call settings; see :meth:`SessionsAPI.update_config` for semantics."""
        body = _config_update(caller_id, ai_disclosure, recording_disclosure, call_artifacts, call_limits)
        try:
            return _parse_session_config(self._http.put(_config_path(session_id), body))
        except PineAIError as exc:
            raise _session_error(exc) from exc

    def end_task(self, session_id: str | int) -> SessionInfo:
        """Request that an eligible continuous session be closed by its user.

        The backend may commit ``user_closed`` before a delivery failure is
        reported, so callers must query the session before retrying an
        uncertain request. This method does not retry the write.
        """
        try:
            response = self._http.post(f"/v2/sessions/{_session_id(session_id)}/close")
        except PineAIError as exc:
            raise _session_error(exc) from exc
        return _parse_session(response.get("session") if isinstance(response, dict) else None)

    def send_message(
        self,
        session_id: str | int,
        content: str,
        *,
        type: str | None = None,
        action: dict[str, Any] | None = None,
        attachments: list[dict[str, Any]] | None = None,
        library_artifact_ids: list[str] | None = None,
        referenced_sessions: list[dict[str, str]] | None = None,
        quote: dict[str, str] | None = None,
        client_now_date: str | None = None,
        request_id: str | None = None,
    ) -> SessionMessageStatus:
        """Persist and hand off a new user message without waiting for task completion."""
        if not isinstance(content, str):
            raise ValueError("content must be a string")
        final_request_id = _request_id(request_id)
        body: dict[str, Any] = {"content": content}
        for key, value in {
            "type": type,
            "action": action,
            "attachments": attachments,
            "library_artifact_ids": library_artifact_ids,
            "referenced_sessions": referenced_sessions,
            "quote": quote,
            "client_now_date": validate_client_now_date(client_now_date),
        }.items():
            if value is not None:
                body[key] = value
        headers = {"X-Request-ID": final_request_id} if final_request_id else None
        try:
            return _parse_message_status(
                self._http.post(f"/v2/sessions/{_session_id(session_id)}/messages", body, headers=headers),
            )
        except PineAIError as exc:
            raise _session_error(exc) from exc

    def outcomes(
        self, session_id: str | int, *, limit: int = 20, before: str | int | None = None,
    ) -> SessionOutcomesPage:
        """List persisted Outcomes newest first; follow ``next_cursor`` for older pages."""
        params: dict[str, str | int] = {"limit": _page_limit(limit)}
        if before is not None:
            params["before"] = _message_cursor(before, "before")
        try:
            return _parse_outcomes_page(
                self._http.get(f"/v2/sessions/{_session_id(session_id)}/outcomes", params=params),
            )
        except PineAIError as exc:
            raise _session_error(exc) from exc

    def history(
        self, session_id: str | int, *, limit: int = 30, before_message_id: str | int | None = None,
    ) -> SessionHistoryPage:
        """Read stored visible messages newest first; follow ``next_message_id`` for older pages."""
        params: dict[str, str | int] = {"limit": _page_limit(limit)}
        if before_message_id is not None:
            params["before_message_id"] = _message_cursor(before_message_id, "before_message_id")
        try:
            return _parse_history_page(
                self._http.get(f"/v2/sessions/{_session_id(session_id)}/messages", params=params),
            )
        except PineAIError as exc:
            raise _session_error(exc) from exc

    def create(self) -> dict[str, Any]:
        return self._http.post("/v2/sessions")

    def delete(self, session_id: str, force_delete: bool = False) -> Any:
        params = {"force_delete": "true"} if force_delete else None
        return self._http.delete(f"/v2/sessions/{session_id}", params=params)

    def start_task(self, session_id: str) -> dict[str, Any]:
        return self._http.post(f"/v2/sessions/{session_id}/start")

    def stop_task(self, session_id: str) -> dict[str, Any]:
        return self._http.post(f"/v2/sessions/{session_id}/stop")

    def update_scheduled_call_reminder(
        self, session_id: str, message_id: str, scheduled_time: str, enabled: bool,
    ) -> dict[str, Any]:
        return self._http.put(f"/v2/sessions/{session_id}/scheduled-call-reminder", {
            "message_id": message_id,
            "scheduled_time": scheduled_time,
            "scheduled_call_reminder": enabled,
        })

    def social_share(self, session_id: str, platform: str, shared_url: str) -> dict[str, Any]:
        return self._http.post(f"/v2/sessions/{session_id}/social-share", {
            "metadata": {"platform": platform, "shared_url": shared_url},
        })

    def upload_attachment(self, file_path: str) -> list[dict[str, Any]]:
        return self._http.upload("/v2/attachments", file_path)

    def delete_attachment(self, attachment_id: str) -> None:
        self._http.delete(f"/v2/attachments/{attachment_id}")

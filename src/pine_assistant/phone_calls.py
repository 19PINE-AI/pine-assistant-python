"""
Call history REST API — ``/v2/phone-calls``.

A managed user's calls are read with the client built with ``api_key`` and
``user_id``; files are kept 30 days.
"""

from __future__ import annotations

from datetime import datetime
from typing import TypeVar
from urllib.parse import quote

from pydantic import BaseModel, ValidationError

from pine_assistant.errors import PineAIError, SessionError
from pine_assistant.models.phone_call import PhoneCall, PhoneCallPage
from pine_assistant.platform_api import _page, _time
from pine_assistant.sessions import _session_error, _session_id
from pine_assistant.transport.http import HttpClient, SyncHttpClient

_Model = TypeVar("_Model", bound=BaseModel)

_PHONE_CALLS = "/v2/phone-calls"


def _call_path(call_id: str) -> str:
    if not isinstance(call_id, str) or call_id in {"", ".", ".."} or call_id.strip() != call_id:
        raise ValueError("call_id must be the call_id of a call, the operation_id of its card")
    return f"{_PHONE_CALLS}/{quote(call_id, safe='')}"


def _list_query(
    session_id: str | int | None,
    started_after: datetime | None,
    started_before: datetime | None,
    cursor: str | None,
    limit: int | None,
) -> dict[str, str | int]:
    params: dict[str, str | int] = {}
    if session_id is not None:
        params["session_id"] = _session_id(session_id)
    if started_after is not None:
        params["started_after"] = _time(started_after, "started_after")
    if started_before is not None:
        params["started_before"] = _time(started_before, "started_before")
    return params | _page(cursor, limit)


def _parse(model: type[_Model], payload: object) -> _Model:
    try:
        return model.model_validate(payload)
    except ValidationError:
        raise SessionError("Pine API returned an invalid phone call response", "invalid_response") from None


class PhoneCallsAPI:
    def __init__(self, http: HttpClient):
        self._http = http

    async def list(
        self,
        *,
        session_id: str | int | None = None,
        started_after: datetime | None = None,
        started_before: datetime | None = None,
        cursor: str | None = None,
        limit: int | None = None,
    ) -> PhoneCallPage:
        """List one page of the user's calls, recorded or not, newest started first, without URLs.

        ``session_id`` lists one session's calls. ``started_after`` (inclusive)
        and ``started_before`` (exclusive) are timezone-aware datetimes. For the
        next page pass ``next_cursor`` as ``cursor`` with the same filters.
        A malformed argument raises ``ValueError`` before any request; the
        order of the range stays with the server.
        """
        params = _list_query(session_id, started_after, started_before, cursor, limit)
        try:
            payload = await self._http.get(_PHONE_CALLS, params=params or None)
        except PineAIError as exc:
            raise _session_error(exc) from exc
        return _parse(PhoneCallPage, payload)

    async def get(self, call_id: str) -> PhoneCall:
        """Get one call with signed URLs to its ready files and the content of a ready transcript.

        Encrypted files have a URL alone; see docs/http-api.md. Request the call
        again when ``artifacts.urls_expire_at`` has passed. An unknown call
        raises ``SessionError`` with code ``phone_call_not_found``.
        """
        path = _call_path(call_id)
        try:
            payload = await self._http.get(path)
        except PineAIError as exc:
            raise _session_error(exc) from exc
        return _parse(PhoneCall, payload)

    async def delete(self, call_id: str) -> None:
        """Delete the call and its files. ``phone_call_not_found`` means it is deleted already."""
        path = _call_path(call_id)
        try:
            await self._http.delete(path)
        except PineAIError as exc:
            raise _session_error(exc) from exc


class SyncPhoneCallsAPI:
    def __init__(self, http: SyncHttpClient):
        self._http = http

    def list(
        self,
        *,
        session_id: str | int | None = None,
        started_after: datetime | None = None,
        started_before: datetime | None = None,
        cursor: str | None = None,
        limit: int | None = None,
    ) -> PhoneCallPage:
        params = _list_query(session_id, started_after, started_before, cursor, limit)
        try:
            payload = self._http.get(_PHONE_CALLS, params=params or None)
        except PineAIError as exc:
            raise _session_error(exc) from exc
        return _parse(PhoneCallPage, payload)

    def get(self, call_id: str) -> PhoneCall:
        path = _call_path(call_id)
        try:
            payload = self._http.get(path)
        except PineAIError as exc:
            raise _session_error(exc) from exc
        return _parse(PhoneCall, payload)

    def delete(self, call_id: str) -> None:
        path = _call_path(call_id)
        try:
            self._http.delete(path)
        except PineAIError as exc:
            raise _session_error(exc) from exc

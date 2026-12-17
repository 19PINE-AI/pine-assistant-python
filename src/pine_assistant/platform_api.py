"""
Pine Platform API — resources of a partner, authenticated by its secret key.

A partner's secret key (``pine_sk_live_...`` / ``pine_sk_test_...``) belongs on
its servers only. These requests act as the partner itself and never carry a
``Pine-Managed-User-Id`` header.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any, TypeVar
from urllib.parse import quote

from pydantic import BaseModel, ValidationError

from pine_assistant.errors import PineAIError, PlatformError
from pine_assistant.models.platform import (
    BalanceTransactionsPage,
    CreditBalance,
    CreditUsage,
    EncryptionKey,
    EncryptionKeyList,
    ManagedUser,
    Quotas,
    SessionChargesPage,
    SessionUsagePage,
)
from pine_assistant.sessions import _decimal_id, _is_canonical_id, _page_limit
from pine_assistant.transport.http import HttpClient, SyncHttpClient

_Model = TypeVar("_Model", bound=BaseModel)

_ASSISTANT_KEYS = frozenset({"identity_id", "name"})
_EXTERNAL_ID = re.compile(r"[A-Za-z0-9_:|-][A-Za-z0-9._:|-]{0,127}")
_MANAGED_USERS = "/platform/v1/managed-users"
_QUOTAS = "/platform/v1/quotas"
_BALANCE = "/platform/v1/billing/balance"
_BALANCE_TRANSACTIONS = "/platform/v1/billing/balance-transactions"
_ENCRYPTION_KEYS = "/platform/v1/encryption-keys"
_USAGE = "/platform/v1/usage"
_SESSION_USAGE = "/platform/v1/usage/sessions"


def validate_external_id(value: str, field: str = "external_id") -> str:
    """Check the backend's external_id rule; the value is never echoed on failure."""
    if not isinstance(value, str) or not _EXTERNAL_ID.fullmatch(value):
        raise ValueError(
            f"{field} must be 1-128 letters, digits, '.', '_', ':', '|' or '-' and must not start with '.'"
        )
    return value


def validate_user_id(value: str, field: str = "user_id") -> str:
    """Check the backend's Pine user ID rule; the value is never echoed on failure."""
    if not _is_canonical_id(value):
        raise ValueError(
            f'{field} must be a string such as "123456789": the decimal Pine user ID, '
            "with no sign, spaces or leading zeros"
        )
    return value


def _session_id(value: str | int) -> str:
    return _decimal_id(value, "session_id")


def _public_key(public_key: str) -> str:
    if isinstance(public_key, str) and "PRIVATE KEY" in public_key:
        raise ValueError("public_key holds a private key; send only the public key, and make a new key pair")
    return public_key


def _key_path(key_id: str | int) -> str:
    return f"{_ENCRYPTION_KEYS}/{_decimal_id(key_id, 'key_id')}"


def _assistant(assistant: dict[str, str]) -> dict[str, str]:
    if (
        not isinstance(assistant, dict)
        or not assistant.keys() <= _ASSISTANT_KEYS
        or not all(isinstance(value, str) for value in assistant.values())
    ):
        raise ValueError("assistant must be a dict with only the string members identity_id and name")
    return dict(assistant)


def _optional_members(**members: Any) -> dict[str, Any]:
    body = {key: value for key, value in members.items() if value is not None}
    if "assistant" in body:
        body["assistant"] = _assistant(body["assistant"])
    return body


def _create_body(
    external_id: str, email: str | None, name: str, phone: str | None, assistant: dict[str, str] | None,
) -> dict[str, Any]:
    return {
        "external_id": validate_external_id(external_id),
        "name": name,
        **_optional_members(email=email, phone=phone, assistant=assistant),
    }


def _path(external_id: str) -> str:
    return f"{_MANAGED_USERS}/{quote(validate_external_id(external_id), safe='')}"


def _platform_failure(error: PineAIError) -> PlatformError:
    return PlatformError("Pine Platform API request failed", error.code, status_code=error.status_code)


def _parse(model: type[_Model], payload: object, what: str) -> _Model:
    try:
        return model.model_validate(payload)
    except ValidationError:
        raise PlatformError(f"Pine Platform API returned an invalid {what}", "invalid_response") from None


def _parse_managed_user(payload: object) -> ManagedUser:
    return _parse(ManagedUser, payload, "managed user")


def _time(value: datetime, field: str) -> str:
    if not isinstance(value, datetime) or value.utcoffset() is None:
        raise ValueError(f"{field} must be a timezone-aware datetime")
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _range(
    starting_at: datetime | None, ending_before: datetime | None, *, required: bool = False,
) -> dict[str, str | int]:
    if starting_at is None and ending_before is None:
        if required:
            raise ValueError("starting_at and ending_before are required")
        return {}
    if starting_at is None or ending_before is None:
        raise ValueError("pass starting_at and ending_before together")
    return {"starting_at": _time(starting_at, "starting_at"), "ending_before": _time(ending_before, "ending_before")}


def _page(cursor: str | None, limit: int | None) -> dict[str, str | int]:
    params: dict[str, str | int] = {}
    if cursor is not None:
        if not isinstance(cursor, str) or not cursor:
            raise ValueError("cursor must be the next_cursor of a previous page")
        params["cursor"] = cursor
    if limit is not None:
        params["limit"] = _page_limit(limit)
    return params


def _session_usage_query(
    starting_at: datetime, ending_before: datetime, external_id: str | None, cursor: str | None, limit: int | None,
) -> dict[str, str | int]:
    params = _range(starting_at, ending_before, required=True)
    if external_id is not None:
        params["external_id"] = validate_external_id(external_id)
    return params | _page(cursor, limit)


def _charges_path(session_id: str | int) -> str:
    return f"{_SESSION_USAGE}/{_session_id(session_id)}/charges"


async def _read(
    http: HttpClient, path: str, model: type[_Model], what: str, params: dict[str, str | int] | None = None,
) -> _Model:
    try:
        payload = await http.get(path, params=params or None, as_partner=True)
    except PineAIError as exc:
        raise _platform_failure(exc) from None
    return _parse(model, payload, what)


def _sync_read(
    http: SyncHttpClient, path: str, model: type[_Model], what: str, params: dict[str, str | int] | None = None,
) -> _Model:
    try:
        payload = http.get(path, params=params or None, as_partner=True)
    except PineAIError as exc:
        raise _platform_failure(exc) from None
    return _parse(model, payload, what)


class ManagedUsersAPI:
    def __init__(self, http: HttpClient):
        self._http = http

    async def create(
        self,
        external_id: str,
        *,
        email: str | None = None,
        name: str,
        phone: str | None = None,
        assistant: dict[str, str] | None = None,
    ) -> ManagedUser:
        """Create the managed user for ``external_id``, or return the existing one unchanged.

        Idempotent per partner and ``external_id``: a repeated call returns
        the stored user even when ``email``, ``name``, ``phone`` or
        ``assistant`` differ. ``email=None`` creates a user without an email,
        who cannot do email tasks. ``phone`` is an E.164 number you have
        verified.
        ``assistant`` is ``{"identity_id": ..., "name": ...}``; ``name`` needs
        ``identity_id``.
        """
        body = _create_body(external_id, email, name, phone, assistant)
        try:
            payload = await self._http.post(_MANAGED_USERS, body, as_partner=True)
        except PineAIError as exc:
            raise _platform_failure(exc) from None
        return _parse_managed_user(payload)

    async def get(self, external_id: str) -> ManagedUser:
        """Return the managed user for ``external_id``; another partner's user is a 404."""
        path = _path(external_id)
        try:
            payload = await self._http.get(path, as_partner=True)
        except PineAIError as exc:
            raise _platform_failure(exc) from None
        return _parse_managed_user(payload)

    async def update(
        self,
        external_id: str,
        *,
        email: str | None = None,
        name: str | None = None,
        phone: str | None = None,
        assistant: dict[str, str] | None = None,
    ) -> ManagedUser:
        """Change only the members given and return the stored user.

        ``None`` leaves a member unchanged; ``email=""`` removes the email and
        ``phone=""`` removes the phone.
        ``assistant`` takes ``identity_id``, ``name`` or both; a name alone
        renames the current identity. The agent uses the new profile from the
        user's next message.
        """
        body = _optional_members(email=email, name=name, phone=phone, assistant=assistant)
        path = _path(external_id)
        try:
            payload = await self._http.patch(path, body, as_partner=True)
        except PineAIError as exc:
            raise _platform_failure(exc) from None
        return _parse_managed_user(payload)


class SyncManagedUsersAPI:
    def __init__(self, http: SyncHttpClient):
        self._http = http

    def create(
        self,
        external_id: str,
        *,
        email: str | None = None,
        name: str,
        phone: str | None = None,
        assistant: dict[str, str] | None = None,
    ) -> ManagedUser:
        body = _create_body(external_id, email, name, phone, assistant)
        try:
            payload = self._http.post(_MANAGED_USERS, body, as_partner=True)
        except PineAIError as exc:
            raise _platform_failure(exc) from None
        return _parse_managed_user(payload)

    def get(self, external_id: str) -> ManagedUser:
        path = _path(external_id)
        try:
            payload = self._http.get(path, as_partner=True)
        except PineAIError as exc:
            raise _platform_failure(exc) from None
        return _parse_managed_user(payload)

    def update(
        self,
        external_id: str,
        *,
        email: str | None = None,
        name: str | None = None,
        phone: str | None = None,
        assistant: dict[str, str] | None = None,
    ) -> ManagedUser:
        body = _optional_members(email=email, name=name, phone=phone, assistant=assistant)
        path = _path(external_id)
        try:
            payload = self._http.patch(path, body, as_partner=True)
        except PineAIError as exc:
            raise _platform_failure(exc) from None
        return _parse_managed_user(payload)


class QuotasAPI:
    def __init__(self, http: HttpClient):
        self._http = http

    async def get(self) -> Quotas:
        """Return each of the partner's limits with its current use; see docs/http-api.md."""
        return await _read(self._http, _QUOTAS, Quotas, "quotas response")


class SyncQuotasAPI:
    def __init__(self, http: SyncHttpClient):
        self._http = http

    def get(self) -> Quotas:
        return _sync_read(self._http, _QUOTAS, Quotas, "quotas response")


class BillingAPI:
    def __init__(self, http: HttpClient):
        self._http = http

    async def get_balance(self) -> CreditBalance:
        """Return what the partner owes; see docs/http-api.md."""
        return await _read(self._http, _BALANCE, CreditBalance, "balance response")

    async def list_balance_transactions(
        self,
        *,
        starting_at: datetime | None = None,
        ending_before: datetime | None = None,
        cursor: str | None = None,
        limit: int | None = None,
    ) -> BalanceTransactionsPage:
        """List one page of credit grants, payments and reversals, newest first.

        Pass ``starting_at`` and ``ending_before`` together, as timezone-aware
        datetimes, or neither. For the next page pass ``next_cursor`` as
        ``cursor`` with the same range. Invalid arguments raise ``ValueError``
        before any request.
        """
        params = _range(starting_at, ending_before) | _page(cursor, limit)
        return await _read(
            self._http, _BALANCE_TRANSACTIONS, BalanceTransactionsPage, "balance transactions response", params,
        )


class SyncBillingAPI:
    def __init__(self, http: SyncHttpClient):
        self._http = http

    def get_balance(self) -> CreditBalance:
        return _sync_read(self._http, _BALANCE, CreditBalance, "balance response")

    def list_balance_transactions(
        self,
        *,
        starting_at: datetime | None = None,
        ending_before: datetime | None = None,
        cursor: str | None = None,
        limit: int | None = None,
    ) -> BalanceTransactionsPage:
        params = _range(starting_at, ending_before) | _page(cursor, limit)
        return _sync_read(
            self._http, _BALANCE_TRANSACTIONS, BalanceTransactionsPage, "balance transactions response", params,
        )


class UsageAPI:
    def __init__(self, http: HttpClient):
        self._http = http

    async def get(self, *, starting_at: datetime, ending_before: datetime) -> CreditUsage:
        """Return the credits used in ``[starting_at, ending_before)``, both timezone-aware datetimes."""
        params = _range(starting_at, ending_before, required=True)
        return await _read(self._http, _USAGE, CreditUsage, "usage response", params)

    async def list_sessions(
        self,
        *,
        starting_at: datetime,
        ending_before: datetime,
        external_id: str | None = None,
        cursor: str | None = None,
        limit: int | None = None,
    ) -> SessionUsagePage:
        """List one page of the credits used per session in ``[starting_at, ending_before)``.

        ``external_id`` lists only that managed user's sessions. For the next
        page pass ``next_cursor`` as ``cursor`` with the same range and
        ``external_id``.
        """
        params = _session_usage_query(starting_at, ending_before, external_id, cursor, limit)
        return await _read(self._http, _SESSION_USAGE, SessionUsagePage, "session usage response", params)

    async def list_session_charges(
        self,
        session_id: str | int,
        *,
        starting_at: datetime | None = None,
        ending_before: datetime | None = None,
        cursor: str | None = None,
        limit: int | None = None,
    ) -> SessionChargesPage:
        """List one page of a session's charges, oldest first.

        ``session_id`` is the decimal session ID, as a string or ``int``. Pass
        ``starting_at`` and ``ending_before`` together, or neither. A session
        without your charges raises :class:`PlatformError` 404
        ``platform_session_not_found``.
        """
        path = _charges_path(session_id)
        params = _range(starting_at, ending_before) | _page(cursor, limit)
        return await _read(self._http, path, SessionChargesPage, "session charges response", params)


class SyncUsageAPI:
    def __init__(self, http: SyncHttpClient):
        self._http = http

    def get(self, *, starting_at: datetime, ending_before: datetime) -> CreditUsage:
        params = _range(starting_at, ending_before, required=True)
        return _sync_read(self._http, _USAGE, CreditUsage, "usage response", params)

    def list_sessions(
        self,
        *,
        starting_at: datetime,
        ending_before: datetime,
        external_id: str | None = None,
        cursor: str | None = None,
        limit: int | None = None,
    ) -> SessionUsagePage:
        params = _session_usage_query(starting_at, ending_before, external_id, cursor, limit)
        return _sync_read(self._http, _SESSION_USAGE, SessionUsagePage, "session usage response", params)

    def list_session_charges(
        self,
        session_id: str | int,
        *,
        starting_at: datetime | None = None,
        ending_before: datetime | None = None,
        cursor: str | None = None,
        limit: int | None = None,
    ) -> SessionChargesPage:
        path = _charges_path(session_id)
        params = _range(starting_at, ending_before) | _page(cursor, limit)
        return _sync_read(self._http, path, SessionChargesPage, "session charges response", params)


class EncryptionKeysAPI:
    def __init__(self, http: HttpClient):
        self._http = http

    async def create(self, *, name: str, public_key: str) -> EncryptionKey:
        """Register a public key to encrypt call files with, or return it when it is registered already.

        ``public_key`` is a PEM public key (``BEGIN PUBLIC KEY``) holding an
        RSA key of 3072 or 4096 bits; never send the private key. A partner
        has at most 3 keys. Registering a key changes no session: a session
        uses it once its ``call_artifacts`` names its ``id``.
        """
        try:
            payload = await self._http.post(
                _ENCRYPTION_KEYS, {"name": name, "public_key": _public_key(public_key)}, as_partner=True,
            )
        except PineAIError as exc:
            raise _platform_failure(exc) from None
        return _parse(EncryptionKey, payload, "encryption key")

    async def list(self) -> EncryptionKeyList:
        """Return the partner's keys, newest first, without the deleted ones."""
        return await _read(self._http, _ENCRYPTION_KEYS, EncryptionKeyList, "encryption key list")

    async def get(self, key_id: str | int) -> EncryptionKey:
        """Return one key, a deleted one too, so the key a call names can be looked up."""
        return await _read(self._http, _key_path(key_id), EncryptionKey, "encryption key")

    async def delete(self, key_id: str | int) -> None:
        """Delete a key for good; it cannot be registered again. See docs/http-api.md before you delete one."""
        path = _key_path(key_id)
        try:
            await self._http.delete(path, as_partner=True)
        except PineAIError as exc:
            raise _platform_failure(exc) from None


class SyncEncryptionKeysAPI:
    def __init__(self, http: SyncHttpClient):
        self._http = http

    def create(self, *, name: str, public_key: str) -> EncryptionKey:
        try:
            payload = self._http.post(
                _ENCRYPTION_KEYS, {"name": name, "public_key": _public_key(public_key)}, as_partner=True,
            )
        except PineAIError as exc:
            raise _platform_failure(exc) from None
        return _parse(EncryptionKey, payload, "encryption key")

    def list(self) -> EncryptionKeyList:
        return _sync_read(self._http, _ENCRYPTION_KEYS, EncryptionKeyList, "encryption key list")

    def get(self, key_id: str | int) -> EncryptionKey:
        return _sync_read(self._http, _key_path(key_id), EncryptionKey, "encryption key")

    def delete(self, key_id: str | int) -> None:
        path = _key_path(key_id)
        try:
            self._http.delete(path, as_partner=True)
        except PineAIError as exc:
            raise _platform_failure(exc) from None


class PlatformAPI:
    """Platform API resources for a client built with ``api_key``."""

    def __init__(self, http: HttpClient):
        self.managed_users = ManagedUsersAPI(http)
        self.quotas = QuotasAPI(http)
        self.billing = BillingAPI(http)
        self.usage = UsageAPI(http)
        self.encryption_keys = EncryptionKeysAPI(http)


class SyncPlatformAPI:
    def __init__(self, http: SyncHttpClient):
        self.managed_users = SyncManagedUsersAPI(http)
        self.quotas = SyncQuotasAPI(http)
        self.billing = SyncBillingAPI(http)
        self.usage = SyncUsageAPI(http)
        self.encryption_keys = SyncEncryptionKeysAPI(http)

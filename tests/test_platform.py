"""Platform API and managed-user mode against a fake backend on 127.0.0.1."""

import asyncio
import json
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx
import pytest
import socketio
from aiohttp import web

from pine_assistant import (
    API_KEY_PREFIXES,
    MANAGED_USER_HEADER,
    AsyncPineAI,
    AuthError,
    BalanceTransactionsPage,
    ConnectionError,
    CreditBalance,
    CreditUsage,
    ManagedUser,
    PineAI,
    PlatformError,
    Quotas,
    SessionChargesPage,
    SessionError,
    SessionUsagePage,
    validate_external_id,
    validate_user_id,
)
from pine_assistant.transport.http import SyncHttpClient

API_KEY = "pine_sk_test_c2VjcmV0LWtleS1mb3ItdGVzdHM"
EXTERNAL_ID = "acme:user|42-x"
ENCODED_EXTERNAL_ID = "acme%3Auser%7C42-x"
PINE_USER_ID = "730194412688371"


def success(data):
    return {"status": "success", "data": data}


def managed_user(**overrides):
    return {
        "id": PINE_USER_ID,
        "external_id": EXTERNAL_ID,
        "email": "ada@example.com",
        "name": "Ada Lovelace",
        "phone": None,
        "created_at": "2026-10-07T00:00:00Z",
        **overrides,
    }


STORED_USER = managed_user(email="stored@example.com", name="Stored Name", phone="+14155550199")


@dataclass
class FakeBackend:
    base_url: str = ""
    requests: list[dict[str, Any]] = field(default_factory=list)
    handshakes: list[Any] = field(default_factory=list)
    envelopes: list[dict[str, Any]] = field(default_factory=list)
    error_status: int | None = None
    error_code: str = "platform_failure"
    existing: bool = False
    refuse_handshake: bool = False

    def app(self) -> web.Application:
        sio = socketio.AsyncServer(async_mode="aiohttp")
        app = web.Application()
        sio.attach(app, socketio_path="/api/v2/socket.io/")

        @sio.event
        async def connect(sid, environ, auth):
            self.handshakes.append(auth)
            if self.refuse_handshake:
                # Like the Pine backend: accept the connection, then close it
                # with no connect_error and no code.
                async def close():
                    await asyncio.sleep(0.05)
                    await sio.disconnect(sid)

                sio.start_background_task(close)
            else:
                await sio.emit("ready", {}, to=sid)

        @sio.on("session:history")
        async def history(sid, envelope):
            self.envelopes.append(envelope)
            await sio.emit(
                "session:history",
                {
                    "metadata": {"request_id": envelope["metadata"]["request_id"]},
                    "payload": {"session_id": envelope["payload"]["session_id"], "data": {"messages": []}},
                },
                to=sid,
            )

        async def record(request: web.Request) -> web.Response | None:
            body = await request.text()
            self.requests.append({
                "method": request.method,
                "path": request.raw_path,
                "headers": dict(request.headers),
                "body": json.loads(body) if body else None,
            })
            if self.error_status is not None:
                # A hostile body: none of it may surface through the SDK.
                return web.json_response(
                    {"status": "error", "error": {"code": self.error_code, "message": f"{API_KEY} {EXTERNAL_ID} {PINE_USER_ID}"}},
                    status=self.error_status,
                )
            return None

        async def create_user(request):
            failure = await record(request)
            if failure:
                return failure
            if self.existing:
                # The stored user is returned unchanged, whatever the request carried.
                return web.json_response(success(STORED_USER), status=200)
            return web.json_response(success(managed_user(**self.requests[-1]["body"])), status=201)

        async def get_user(request):
            return await record(request) or web.json_response(success(managed_user()))

        async def auth_me(request):
            return await record(request) or web.json_response(success({"user_id": PINE_USER_ID}))

        async def sessions(request):
            return await record(request) or web.json_response(
                success({"sessions": [{"id": "7"}], "total": 1, "limit": 30, "offset": 0})
            )

        async def read_history(request):
            return await record(request) or web.json_response(
                success({"messages": [{"message_id": "9", "type": "session:text", "version": 2, "data": "{}"}]})
            )

        app.router.add_post("/api/platform/v1/managed-users", create_user)
        app.router.add_get("/api/platform/v1/managed-users/{external_id}", get_user)
        app.router.add_get("/api/v2/auth/me", auth_me)
        app.router.add_get("/api/v2/sessions", sessions)
        app.router.add_get("/api/v2/sessions/{id}/messages", read_history)
        app.router.add_post("/api/v2/sessions", sessions)
        app.router.add_post("/api/v2/auth/tickets", sessions)
        return app


@pytest.fixture
async def backend():
    fake = FakeBackend()
    runner = web.AppRunner(fake.app())
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    host, port = runner.addresses[0][:2]
    fake.base_url = f"http://{host}:{port}"
    try:
        yield fake
    finally:
        await runner.cleanup()


def _assert_no_secrets(text: str) -> None:
    assert API_KEY not in text
    assert EXTERNAL_ID not in text
    assert PINE_USER_ID not in text


@pytest.mark.asyncio
async def test_managed_user_rest_requests_carry_the_key_and_the_header(backend):
    async with AsyncPineAI(api_key=API_KEY, user_id=PINE_USER_ID, base_url=backend.base_url) as client:
        listed = await client.sessions.list()

    assert listed.sessions[0].id == "7"
    [request] = backend.requests
    assert request["headers"]["Authorization"] == f"Bearer {API_KEY}"
    assert request["headers"]["Pine-Managed-User-Id"] == PINE_USER_ID
    assert "Pine-Managed-User" not in request["headers"]


@pytest.mark.asyncio
async def test_managed_user_reads_session_history_over_rest(backend):
    async with AsyncPineAI(api_key=API_KEY, user_id=PINE_USER_ID, base_url=backend.base_url) as client:
        page = await client.sessions.history("7")

    assert [message.message_id for message in page.messages] == ["9"]
    [request] = backend.requests
    assert request["path"] == "/api/v2/sessions/7/messages?limit=30"
    assert request["headers"]["Authorization"] == f"Bearer {API_KEY}"
    assert request["headers"][MANAGED_USER_HEADER] == PINE_USER_ID


@pytest.mark.asyncio
async def test_managed_user_connect_sends_the_id_in_handshake_and_envelope_without_auth_me(backend):
    async with AsyncPineAI(api_key=API_KEY, user_id=PINE_USER_ID, base_url=backend.base_url) as client:
        await client.connect()
        await client.get_history("7")
        await client.disconnect()
        await client.connect()

    assert backend.requests == []
    assert backend.handshakes == [{"token": API_KEY, "managed_user_id": PINE_USER_ID}] * 2
    assert all(isinstance(auth["managed_user_id"], str) for auth in backend.handshakes)
    assert backend.envelopes[0]["metadata"]["source"]["user_id"] == PINE_USER_ID


@pytest.mark.asyncio
async def test_user_token_handshake_is_unchanged(backend):
    async with AsyncPineAI(access_token="user-token", user_id="17", base_url=backend.base_url) as client:
        await client.connect()
    assert backend.handshakes == [{"token": "user-token"}]
    assert backend.requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize(("existing", "phone"), [(False, "+14155550100"), (True, None)])
async def test_create_managed_user_is_typed_and_acts_as_the_partner(backend, existing, phone):
    backend.existing = existing
    async with AsyncPineAI(api_key=API_KEY, user_id="999", base_url=backend.base_url) as client:
        user = await client.platform.managed_users.create(
            EXTERNAL_ID, email="ada@example.com", name="Ada Lovelace", phone=phone,
        )

    assert isinstance(user, ManagedUser)
    assert user.id == PINE_USER_ID
    assert user.external_id == EXTERNAL_ID
    if existing:
        assert user == ManagedUser.model_validate(STORED_USER)
    else:
        assert (user.email, user.name, user.phone) == ("ada@example.com", "Ada Lovelace", phone)
    [request] = backend.requests
    assert request["method"] == "POST"
    assert request["path"] == "/api/platform/v1/managed-users"
    expected = {"external_id": EXTERNAL_ID, "email": "ada@example.com", "name": "Ada Lovelace"}
    assert request["body"] == (expected | {"phone": phone} if phone else expected)
    assert request["headers"]["Authorization"] == f"Bearer {API_KEY}"
    assert MANAGED_USER_HEADER not in request["headers"]


@pytest.mark.asyncio
async def test_get_managed_user_percent_encodes_the_external_id(backend):
    async with AsyncPineAI(api_key=API_KEY, base_url=backend.base_url) as client:
        user = await client.platform.managed_users.get(EXTERNAL_ID)

    assert user.id == PINE_USER_ID
    assert backend.requests[0]["path"] == f"/api/platform/v1/managed-users/{ENCODED_EXTERNAL_ID}"
    assert MANAGED_USER_HEADER not in backend.requests[0]["headers"]


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [400, 401, 403, 404, 409, 429, 500])
async def test_platform_errors_keep_code_and_status_without_upstream_body(backend, status):
    backend.error_status = status
    async with AsyncPineAI(api_key=API_KEY, base_url=backend.base_url) as client:
        with pytest.raises(PlatformError) as excinfo:
            await client.platform.managed_users.get(EXTERNAL_ID)

    assert excinfo.value.status_code == status
    assert excinfo.value.code == "platform_failure"
    assert excinfo.value.__cause__ is None
    _assert_no_secrets(str(excinfo.value))
    _assert_no_secrets(repr(excinfo.value))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kwargs", "hint"),
    [
        ({"api_key": API_KEY, "user_id": PINE_USER_ID}, "Check api_key and user_id."),
        ({"access_token": "user-token", "user_id": "17"}, "re-run the auth flow"),
    ],
)
async def test_refused_handshake_raises_connection_error_with_a_credentials_hint(backend, kwargs, hint):
    backend.refuse_handshake = True
    async with AsyncPineAI(base_url=backend.base_url, ready_timeout=0.5, **kwargs) as client:
        with pytest.raises(ConnectionError) as excinfo:
            await client.connect()
        assert not client.connected

    assert len(backend.handshakes) == 1
    message = str(excinfo.value)
    assert "no 'ready' event after 0.5s" in message
    assert hint in message
    _assert_no_secrets(message)


@pytest.mark.asyncio
async def test_key_only_client_refuses_user_scoped_calls_before_any_request(backend):
    async with AsyncPineAI(api_key=API_KEY, base_url=backend.base_url) as client:
        for call in (client.sessions.list, client.auth.me, client.connect):
            with pytest.raises(ValueError) as excinfo:
                await call()
            assert "pass user_id" in str(excinfo.value)
            _assert_no_secrets(str(excinfo.value))
        await client.platform.managed_users.get(EXTERNAL_ID)

    with PineAI(api_key=API_KEY, base_url=backend.base_url) as client, pytest.raises(ValueError) as excinfo:
        client.sessions.list()
    assert "pass user_id" in str(excinfo.value)

    assert [request["path"] for request in backend.requests] == [
        f"/api/platform/v1/managed-users/{ENCODED_EXTERNAL_ID}",
    ]
    assert backend.handshakes == []


@pytest.mark.asyncio
@pytest.mark.parametrize("override", [{"access_token": "user-token"}, {"user_id": "17"}, {"user_id": PINE_USER_ID}])
async def test_key_mode_connect_refuses_identity_overrides(backend, override):
    async with AsyncPineAI(api_key=API_KEY, user_id=PINE_USER_ID, base_url=backend.base_url) as client:
        with pytest.raises(ValueError) as excinfo:
            await client.connect(**override)
    _assert_no_secrets(str(excinfo.value))
    assert backend.handshakes == []


INVALID_USER_IDS = ["0", "01", "+1", " 1", "1 ", "1\n", "", "9223372036854775808", "\u0661", "usr_1", 42, True, None]


@pytest.mark.parametrize("value", INVALID_USER_IDS)
def test_validate_user_id_rejects_non_canonical_ids_without_echoing(value):
    with pytest.raises(ValueError) as excinfo:
        validate_user_id(value)
    message = str(excinfo.value)
    assert 'user_id must be a string such as "123456789"' in message
    if value not in ("", None, True):
        assert str(value) not in message


@pytest.mark.parametrize("value", ["1", "123456789", PINE_USER_ID, "9223372036854775807"])
def test_validate_user_id_accepts_canonical_ids(value):
    assert validate_user_id(value) == value


@pytest.mark.parametrize(
    "kwargs",
    [
        {"api_key": API_KEY, "user_id": PINE_USER_ID, "access_token": "user-token"},
        {"api_key": API_KEY, "access_token": "user-token"},
        {"api_key": "not-a-pine-key", "user_id": PINE_USER_ID},
        {"api_key": "pine_sk_prod_c2VjcmV0", "user_id": PINE_USER_ID},
        {"api_key": "pine_sk_c2VjcmV0"},
        {"api_key": API_KEY, "user_id": EXTERNAL_ID},
        {"api_key": API_KEY, "user_id": "0730194412688371"},
        {"api_key": API_KEY, "user_id": "9223372036854775808"},
        {"api_key": API_KEY, "user_id": 730194412688371},
        {"api_key": API_KEY, "user_id": True},
        {"access_token": API_KEY},
        {"access_token": API_KEY, "user_id": PINE_USER_ID},
    ],
)
def test_invalid_platform_configuration_is_rejected_without_echoing_values(kwargs):
    for client_type in (AsyncPineAI, PineAI):
        with pytest.raises(ValueError) as excinfo:
            client_type(base_url="https://pine.test", **kwargs)
        _assert_no_secrets(str(excinfo.value))
        for value in kwargs.values():
            if value is not True:
                assert str(value) not in str(excinfo.value)


@pytest.mark.parametrize("removed", [{"managed_user": EXTERNAL_ID}, {"client_name": "mcp"}])
def test_removed_constructor_arguments_are_gone(removed):
    for client_type in (AsyncPineAI, PineAI):
        with pytest.raises(TypeError):
            client_type(api_key=API_KEY, user_id=PINE_USER_ID, **removed)


@pytest.mark.asyncio
@pytest.mark.parametrize("external_id", ["", "a/b", "../x", ".hidden", "x" * 129])
async def test_invalid_external_id_is_rejected_before_any_request(backend, external_id):
    async with AsyncPineAI(api_key=API_KEY, base_url=backend.base_url) as client:
        with pytest.raises(ValueError):
            await client.platform.managed_users.get(external_id)
        with pytest.raises(ValueError):
            await client.platform.managed_users.create(external_id, email="a@example.com", name="A")
    assert backend.requests == []


@pytest.mark.asyncio
async def test_injected_client_cannot_add_or_override_the_managed_user():
    seen = []

    async def handler(request):
        seen.append(request)
        if request.url.path.startswith("/api/platform/"):
            return httpx.Response(200, json=success(managed_user()))
        return httpx.Response(200, json=success({"user_id": "1"}))

    injected = httpx.AsyncClient(
        headers={MANAGED_USER_HEADER: "1"}, transport=httpx.MockTransport(handler),
    )
    async with AsyncPineAI(access_token="user-token", base_url="https://pine.test", http_client=injected) as client:
        await client.auth.me()
    async with AsyncPineAI(
        api_key=API_KEY, user_id=PINE_USER_ID, base_url="https://pine.test", http_client=injected,
    ) as client:
        await client.auth.me()
        await client.platform.managed_users.get(EXTERNAL_ID)
    await injected.aclose()

    assert MANAGED_USER_HEADER not in seen[0].headers
    assert seen[1].headers[MANAGED_USER_HEADER] == PINE_USER_ID
    assert MANAGED_USER_HEADER not in seen[2].headers


def test_transport_takes_key_mode_from_api_key_not_from_the_token_text():
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json=success({"sessions": [], "total": 0, "limit": 30, "offset": 0}))

    transport = httpx.MockTransport(handler)
    token_client = SyncHttpClient(base_url="https://pine.test", token=API_KEY, transport=transport)
    with pytest.raises(ValueError, match="needs a client built with api_key"):
        token_client.get("/platform/v1/managed-users/x", as_partner=True)
    token_client.get("/v2/sessions")
    token_client.set_token("user-jwt")

    key_client = SyncHttpClient(base_url="https://pine.test", api_key=API_KEY, transport=transport)
    with pytest.raises(ValueError, match="pass user_id"):
        key_client.get("/v2/sessions")
    with pytest.raises(ValueError, match="cannot change its token"):
        key_client.set_token("user-jwt")
    with pytest.raises(ValueError, match="either token or api_key"):
        SyncHttpClient(base_url="https://pine.test", token="user-jwt", api_key=API_KEY, transport=transport)

    [request] = seen
    assert request.headers["Authorization"] == f"Bearer {API_KEY}"
    assert MANAGED_USER_HEADER not in request.headers


def test_sync_client_supports_platform_and_managed_user_requests():
    seen = []

    def handler(request):
        seen.append(request)
        if request.url.path.startswith("/api/platform/"):
            return httpx.Response(201, json=success(managed_user()))
        return httpx.Response(200, json=success({"sessions": [], "total": 0, "limit": 30, "offset": 0}))

    with PineAI(
        api_key=API_KEY, user_id=PINE_USER_ID, base_url="https://pine.test",
        http_transport=httpx.MockTransport(handler),
    ) as client:
        created = client.platform.managed_users.create(EXTERNAL_ID, email="ada@example.com", name="Ada Lovelace")
        client.sessions.list()

    assert created.id == PINE_USER_ID
    assert seen[0].url.raw_path == b"/api/platform/v1/managed-users"
    assert MANAGED_USER_HEADER not in seen[0].headers
    assert seen[1].headers[MANAGED_USER_HEADER] == PINE_USER_ID
    assert all(request.headers["Authorization"] == f"Bearer {API_KEY}" for request in seen)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "code"),
    [
        (400, "invalid_request"),
        (401, "unauthorized"),
        (402, "platform_spend_limit_reached"),
        (403, "platform_access_suspended"),
        (403, "platform_managed_user_unavailable"),
        (403, "platform_route_not_allowed"),
        (404, "platform_managed_user_not_found"),
        (409, "platform_session_limit_reached"),
        (409, "platform_session_state_conflict"),
        (429, "too_many_requests"),
    ],
)
async def test_user_scoped_failures_keep_code_and_status_without_upstream_body(backend, status, code):
    backend.error_status, backend.error_code = status, code
    async with AsyncPineAI(api_key=API_KEY, user_id=PINE_USER_ID, base_url=backend.base_url) as client:
        with pytest.raises(SessionError) as excinfo:
            await client.sessions.list()
    assert (excinfo.value.code, excinfo.value.status_code) == (code, status)
    _assert_no_secrets(str(excinfo.value))


@pytest.mark.asyncio
async def test_managed_user_is_never_sent_with_a_token_other_than_the_key(backend):
    async with AsyncPineAI(api_key=API_KEY, user_id=PINE_USER_ID, base_url=backend.base_url) as client:
        await client.http.get("/v2/sessions", token=API_KEY)
        await client.http.get("/v2/sessions", token="other-jwt")
        await client.http.get("/v2/sessions", token="pine_sk_test_another-key")

    first, second, third = (request["headers"] for request in backend.requests)
    assert first["Authorization"] == f"Bearer {API_KEY}" and first[MANAGED_USER_HEADER] == PINE_USER_ID
    assert second["Authorization"] == "Bearer other-jwt" and MANAGED_USER_HEADER not in second
    assert third["Authorization"] == "Bearer pine_sk_test_another-key" and MANAGED_USER_HEADER not in third


@pytest.mark.asyncio
@pytest.mark.parametrize("user_id", [PINE_USER_ID, None])
async def test_key_client_refuses_a_user_token_before_any_request(backend, user_id):
    async with AsyncPineAI(api_key=API_KEY, user_id=user_id, base_url=backend.base_url) as client:
        with pytest.raises(ValueError) as set_token:
            client.http.set_token("user-jwt")
        with pytest.raises(ValueError) as verified:
            await client.auth.verify_code("ada@example.com", "1234", "request-token")
    with PineAI(api_key=API_KEY, user_id=user_id, base_url=backend.base_url) as client, pytest.raises(ValueError):
        client.auth.verify_code("ada@example.com", "1234", "request-token")

    for excinfo in (set_token, verified):
        assert "cannot change its token" in str(excinfo.value)
        _assert_no_secrets(str(excinfo.value))
    assert backend.requests == []


@pytest.mark.asyncio
async def test_platform_calls_need_a_key_client(backend):
    async with AsyncPineAI(access_token="user-token", user_id="17", base_url=backend.base_url) as client:
        with pytest.raises(ValueError) as fetched:
            await client.platform.managed_users.get(EXTERNAL_ID)
        with pytest.raises(ValueError) as created:
            await client.platform.managed_users.create(EXTERNAL_ID, email="a@example.com", name="A")
    for excinfo in (fetched, created):
        assert "needs a client built with api_key" in str(excinfo.value)
    with PineAI(access_token="user-token", base_url=backend.base_url) as client, pytest.raises(ValueError):
        client.platform.managed_users.get(EXTERNAL_ID)
    assert backend.requests == []


@pytest.mark.asyncio
async def test_caller_headers_cannot_override_identity(backend):
    forged = {"Authorization": "Bearer forged", MANAGED_USER_HEADER: "1"}
    async with AsyncPineAI(api_key=API_KEY, user_id=PINE_USER_ID, base_url=backend.base_url) as client:
        await client.http.post("/v2/sessions", {}, headers=forged)
    async with AsyncPineAI(access_token="user-token", base_url=backend.base_url) as client:
        await client.http.post("/v2/sessions", {}, headers=forged)

    managed, user = (request["headers"] for request in backend.requests)
    assert managed["Authorization"] == f"Bearer {API_KEY}"
    assert managed[MANAGED_USER_HEADER] == PINE_USER_ID
    assert user["Authorization"] == "Bearer user-token"
    assert MANAGED_USER_HEADER not in user


def test_public_platform_names():
    assert API_KEY_PREFIXES == ("pine_sk_live_", "pine_sk_test_")
    assert MANAGED_USER_HEADER == "Pine-Managed-User-Id"
    assert validate_external_id(EXTERNAL_ID) == EXTERNAL_ID
    assert validate_user_id(PINE_USER_ID) == PINE_USER_ID


AUTH_ATTEMPT_ID = "a" * 22
CODE_CHALLENGE = "c" * 43


@pytest.mark.asyncio
async def test_documented_managed_user_restrictions_raise_the_resource_error_type(backend):
    async with AsyncPineAI(api_key=API_KEY, user_id=PINE_USER_ID, base_url=backend.base_url) as client:
        backend.error_status, backend.error_code = 403, "platform_route_not_allowed"
        with pytest.raises(AuthError) as minted:
            await client.auth.mint_ticket(
                purpose="mcp", client_id="client", auth_attempt_id=AUTH_ATTEMPT_ID, code_challenge=CODE_CHALLENGE,
            )
        backend.error_status, backend.error_code = 404, "platform_managed_user_not_found"
        with pytest.raises(SessionError) as listed:
            await client.sessions.list()
        with pytest.raises(AuthError) as identity:
            await client.auth.me()

    assert (minted.value.code, minted.value.status_code) == ("platform_route_not_allowed", 403)
    for excinfo in (listed, identity):
        assert (excinfo.value.code, excinfo.value.status_code) == ("platform_managed_user_not_found", 404)
        _assert_no_secrets(str(excinfo.value))


STARTING_AT = datetime(2026, 11, 1, tzinfo=timezone.utc)
ENDING_BEFORE = datetime(2026, 12, 1, tzinfo=timezone.utc)
RANGE = {"starting_at": "2026-11-01T00:00:00Z", "ending_before": "2026-12-01T00:00:00Z"}
SESSION_ID = "7389"

QUOTAS = {
    "managed_users": {"used": 37, "limit": 50},
    "running_sessions": {"used": 3, "limit": 10},
    "monthly_credits": {
        "used": "182340.50",
        "limit": "500000.00",
        "period_start": "2026-11-01T00:00:00Z",
        "period_end": "2026-12-01T00:00:00Z",
    },
}
BALANCE = {
    "credits_used": "1250.50",
    "credits_granted": "1500.00",
    "credits_paid": "0.00",
    "credits_outstanding": "-249.50",
}
BALANCE_TRANSACTIONS = {
    "balance_transactions": [
        {
            "id": "12",
            "type": "payment",
            "credits": "-17000.00",
            "description": None,
            "payment": {"amount": "17000.00", "currency": "USD", "reference": None, "paid_at": "2026-11-03T00:00:00Z"},
            "reversed_transaction_id": None,
            "created_at": "2026-11-04T09:00:00Z",
        },
        {
            "id": "11",
            "type": "reversal",
            "credits": "500.00",
            "description": "Granted in error",
            "payment": None,
            "reversed_transaction_id": "10",
            "created_at": "2026-11-02T09:00:00Z",
        },
    ],
    "next_cursor": "btx-page-2",
}
USAGE = {**RANGE, "credits_used": "182340.50"}
SESSION_USAGE = {
    "sessions": [
        {
            "session_id": SESSION_ID,
            "managed_user": {"id": PINE_USER_ID, "external_id": EXTERNAL_ID},
            "credits_used": "24.00",
            "first_charged_at": "2026-11-20T08:15:30.123456Z",
            "last_charged_at": "2026-11-20T08:40:00Z",
        },
        {
            "session_id": None,
            "managed_user": {"id": PINE_USER_ID, "external_id": EXTERNAL_ID},
            "credits_used": "1.50",
            "first_charged_at": "2026-11-02T00:00:00Z",
            "last_charged_at": "2026-11-02T00:00:00Z",
        },
    ],
    "next_cursor": None,
}
CHARGES = {
    "charges": [
        {"id": "7389012345678901234", "credits": "12.00", "group_id": "4f1c2a9e", "charged_at": "2026-11-20T08:15:30Z"},
        {"id": "7389012345678901235", "credits": "12.00", "group_id": None, "charged_at": "2026-11-20T08:40:00Z"},
    ],
    "next_cursor": "charge-page-2",
}


async def _read_reports(sync: bool, handler, read, **identity):
    """Run ``read(client.platform)`` on a sync or async client over a mock transport."""
    identity = identity or {"api_key": API_KEY, "user_id": PINE_USER_ID}
    transport = httpx.MockTransport(handler)
    if sync:
        with PineAI(base_url="https://pine.test", http_transport=transport, **identity) as client:
            return read(client.platform)
    async with AsyncPineAI(base_url="https://pine.test", http_transport=transport, **identity) as client:
        return await read(client.platform)


def _respond(seen, data=None, status=200, code="platform_failure"):
    def handler(request):
        seen.append(request)
        if status != 200:
            return httpx.Response(status, json={"status": "error", "error": {"code": code, "message": API_KEY}})
        return httpx.Response(200, json=success(data))

    return handler


PARTNER_IDENTITIES = [{"api_key": API_KEY}, {"api_key": API_KEY, "user_id": PINE_USER_ID}]


@pytest.mark.asyncio
@pytest.mark.parametrize("sync", [False, True])
@pytest.mark.parametrize("identity", PARTNER_IDENTITIES, ids=["key-only", "managed-user"])
@pytest.mark.parametrize(
    ("read", "path", "query", "data", "model", "fields", "expected"),
    [
        (
            lambda p: p.quotas.get(), "/api/platform/v1/quotas", {}, QUOTAS, Quotas,
            lambda r: (r.managed_users.used, r.monthly_credits.limit), (37, "500000.00"),
        ),
        (
            lambda p: p.billing.get_balance(), "/api/platform/v1/billing/balance", {}, BALANCE, CreditBalance,
            lambda r: r.credits_outstanding, "-249.50",
        ),
        (
            lambda p: p.billing.list_balance_transactions(),
            "/api/platform/v1/billing/balance-transactions", {}, BALANCE_TRANSACTIONS, BalanceTransactionsPage,
            lambda r: (r.balance_transactions[0].id, r.next_cursor), ("12", "btx-page-2"),
        ),
        (
            lambda p: p.billing.list_balance_transactions(
                starting_at=STARTING_AT, ending_before=ENDING_BEFORE, cursor="btx-page-2", limit=100,
            ),
            "/api/platform/v1/billing/balance-transactions",
            {**RANGE, "cursor": "btx-page-2", "limit": "100"},
            BALANCE_TRANSACTIONS,
            BalanceTransactionsPage,
            lambda r: r.balance_transactions[1].reversed_transaction_id, "10",
        ),
        (
            lambda p: p.usage.get(
                starting_at=datetime(2026, 10, 31, 20, 0, 0, 500, tzinfo=timezone(timedelta(hours=-4))),
                ending_before=ENDING_BEFORE,
            ),
            "/api/platform/v1/usage",
            {"starting_at": "2026-11-01T00:00:00.000500Z", "ending_before": "2026-12-01T00:00:00Z"},
            USAGE,
            CreditUsage,
            lambda r: (r.credits_used, r.starting_at), ("182340.50", "2026-11-01T00:00:00Z"),
        ),
        (
            lambda p: p.usage.list_sessions(starting_at=STARTING_AT, ending_before=ENDING_BEFORE),
            "/api/platform/v1/usage/sessions", RANGE, SESSION_USAGE, SessionUsagePage,
            lambda r: (r.sessions[0].session_id, r.next_cursor), (SESSION_ID, None),
        ),
        (
            lambda p: p.usage.list_sessions(
                starting_at=STARTING_AT, ending_before=ENDING_BEFORE, external_id=EXTERNAL_ID, cursor="s2", limit=1,
            ),
            "/api/platform/v1/usage/sessions",
            {**RANGE, "external_id": EXTERNAL_ID, "cursor": "s2", "limit": "1"},
            SESSION_USAGE,
            SessionUsagePage,
            lambda r: r.sessions[1].credits_used, "1.50",
        ),
        (
            lambda p: p.usage.list_session_charges(SESSION_ID),
            f"/api/platform/v1/usage/sessions/{SESSION_ID}/charges", {}, CHARGES, SessionChargesPage,
            lambda r: (r.charges[0].credits, r.next_cursor), ("12.00", "charge-page-2"),
        ),
        (
            lambda p: p.usage.list_session_charges(
                12, starting_at=STARTING_AT, ending_before=ENDING_BEFORE, cursor="charge-page-2", limit=20,
            ),
            "/api/platform/v1/usage/sessions/12/charges",
            {**RANGE, "cursor": "charge-page-2", "limit": "20"},
            CHARGES,
            SessionChargesPage,
            lambda r: r.charges[1].id, "7389012345678901235",
        ),
    ],
)
async def test_reporting_reads_act_as_the_partner_and_return_typed_pages(
    sync, identity, read, path, query, data, model, fields, expected,
):
    seen = []
    result = await _read_reports(sync, _respond(seen, data), read, **identity)

    assert isinstance(result, model)
    assert fields(result) == expected
    [request] = seen
    assert request.method == "GET"
    assert request.url.path == path
    assert dict(request.url.params) == query
    assert request.headers["Authorization"] == f"Bearer {API_KEY}"
    assert MANAGED_USER_HEADER not in request.headers


def test_reporting_models_keep_wire_values_and_nulls():
    quotas = Quotas.model_validate(QUOTAS)
    assert (quotas.managed_users.used, quotas.managed_users.limit) == (37, 50)
    assert quotas.monthly_credits.period_end == "2026-12-01T00:00:00Z"

    assert CreditBalance.model_validate(BALANCE).credits_outstanding == "-249.50"

    payment, reversal = BalanceTransactionsPage.model_validate(BALANCE_TRANSACTIONS).balance_transactions
    assert payment.payment is not None
    assert (payment.payment.amount, payment.payment.reference, payment.description) == ("17000.00", None, None)
    assert (reversal.payment, reversal.reversed_transaction_id) == (None, "10")
    unknown = {**BALANCE_TRANSACTIONS["balance_transactions"][1], "type": "adjustment"}
    assert BalanceTransactionsPage.model_validate(
        {"balance_transactions": [unknown], "next_cursor": None},
    ).balance_transactions[0].type == "adjustment"

    sessions = SessionUsagePage.model_validate(SESSION_USAGE)
    assert sessions.next_cursor is None
    assert [row.session_id for row in sessions.sessions] == [SESSION_ID, None]
    assert sessions.sessions[0].managed_user.id == PINE_USER_ID
    assert sessions.sessions[0].managed_user.external_id == EXTERNAL_ID

    charges = SessionChargesPage.model_validate(CHARGES)
    assert charges.next_cursor == "charge-page-2"
    assert [charge.group_id for charge in charges.charges] == ["4f1c2a9e", None]
    assert charges.charges[0].charged_at == "2026-11-20T08:15:30Z"


NAIVE = datetime(2026, 11, 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("sync", [False, True])
@pytest.mark.parametrize(
    "read",
    [
        lambda p: p.billing.list_balance_transactions(starting_at=STARTING_AT),
        lambda p: p.billing.list_balance_transactions(ending_before=ENDING_BEFORE),
        lambda p: p.billing.list_balance_transactions(starting_at=NAIVE, ending_before=ENDING_BEFORE),
        lambda p: p.billing.list_balance_transactions(starting_at="2026-11-01T00:00:00Z", ending_before=ENDING_BEFORE),
        lambda p: p.billing.list_balance_transactions(limit=0),
        lambda p: p.billing.list_balance_transactions(limit=101),
        lambda p: p.billing.list_balance_transactions(limit=True),
        lambda p: p.billing.list_balance_transactions(limit="20"),
        lambda p: p.billing.list_balance_transactions(cursor=""),
        lambda p: p.billing.list_balance_transactions(cursor=7),
        lambda p: p.usage.get(starting_at=None, ending_before=None),
        lambda p: p.usage.get(starting_at=STARTING_AT, ending_before=None),
        lambda p: p.usage.get(starting_at=STARTING_AT, ending_before=NAIVE),
        lambda p: p.usage.list_sessions(starting_at=None, ending_before=None),
        lambda p: p.usage.list_sessions(starting_at=STARTING_AT, ending_before=ENDING_BEFORE, external_id="a/b"),
        lambda p: p.usage.list_sessions(starting_at=STARTING_AT, ending_before=ENDING_BEFORE, limit=-1),
        lambda p: p.usage.list_session_charges("abc"),
        lambda p: p.usage.list_session_charges("0"),
        lambda p: p.usage.list_session_charges("007"),
        lambda p: p.usage.list_session_charges(" 12 "),
        lambda p: p.usage.list_session_charges("\u0667"),
        lambda p: p.usage.list_session_charges("9223372036854775808"),
        lambda p: p.usage.list_session_charges(True),
        lambda p: p.usage.list_session_charges(0),
        lambda p: p.usage.list_session_charges(SESSION_ID, starting_at=STARTING_AT),
        lambda p: p.usage.list_session_charges(SESSION_ID, starting_at=NAIVE, ending_before=ENDING_BEFORE),
    ],
)
async def test_invalid_reporting_arguments_are_rejected_before_any_request(sync, read):
    seen = []
    with pytest.raises(ValueError) as excinfo:
        await _read_reports(sync, _respond(seen), read)
    message = str(excinfo.value)
    for echoed in ("2026-", "a/b", "abc", "007", "\u0667", "9223372036854775808"):
        assert echoed not in message
    assert seen == []


@pytest.mark.asyncio
@pytest.mark.parametrize("sync", [False, True])
@pytest.mark.parametrize(
    ("read", "status", "code"),
    [
        (lambda p: p.usage.list_session_charges(SESSION_ID), 404, "platform_session_not_found"),
        (lambda p: p.usage.get(starting_at=STARTING_AT, ending_before=ENDING_BEFORE), 429, "too_many_requests"),
        (lambda p: p.quotas.get(), 403, "platform_access_suspended"),
        (lambda p: p.billing.list_balance_transactions(cursor="foreign"), 400, "invalid_request"),
        (lambda p: p.billing.get_balance(), 401, "unauthorized"),
        (lambda p: p.usage.list_sessions(starting_at=STARTING_AT, ending_before=ENDING_BEFORE), 500, "server_internal_error"),
    ],
)
async def test_reporting_failures_keep_code_and_status_without_upstream_body(sync, read, status, code):
    seen = []
    with pytest.raises(PlatformError) as excinfo:
        await _read_reports(sync, _respond(seen, status=status, code=code), read)

    assert (excinfo.value.code, excinfo.value.status_code) == (code, status)
    assert excinfo.value.__cause__ is None
    _assert_no_secrets(str(excinfo.value))
    assert len(seen) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("sync", [False, True])
@pytest.mark.parametrize(
    ("read", "data"),
    [
        (lambda p: p.quotas.get(), {**QUOTAS, "monthly_credits": None}),
        (lambda p: p.billing.get_balance(), {**BALANCE, "credits_used": 1250.5}),
        (lambda p: p.billing.list_balance_transactions(), {"balance_transactions": []}),
        (lambda p: p.usage.get(starting_at=STARTING_AT, ending_before=ENDING_BEFORE), ["not", "an", "object"]),
        (
            lambda p: p.usage.list_sessions(starting_at=STARTING_AT, ending_before=ENDING_BEFORE),
            {"sessions": [{"session_id": SESSION_ID}], "next_cursor": None},
        ),
        (lambda p: p.usage.list_session_charges(SESSION_ID), {"charges": None, "next_cursor": None}),
    ],
)
async def test_invalid_reporting_responses_raise_platform_error(sync, read, data):
    with pytest.raises(PlatformError) as excinfo:
        await _read_reports(sync, _respond([], data), read)
    assert excinfo.value.code == "invalid_response"
    assert excinfo.value.__cause__ is None


@pytest.mark.asyncio
@pytest.mark.parametrize("sync", [False, True])
async def test_reporting_reads_need_a_key_client(sync):
    seen = []
    with pytest.raises(ValueError, match="needs a client built with api_key"):
        await _read_reports(sync, _respond(seen, QUOTAS), lambda p: p.quotas.get(), access_token="user-token")
    assert seen == []


@pytest.mark.asyncio
@pytest.mark.parametrize("sync", [False, True])
@pytest.mark.parametrize(
    ("failure", "code"),
    [(httpx.ReadTimeout("slow"), "timeout"), (httpx.ConnectError("refused"), "connection_error")],
)
async def test_reporting_transport_failures_raise_platform_error(sync, failure, code):
    def handler(request):
        raise failure

    with pytest.raises(PlatformError) as excinfo:
        await _read_reports(sync, handler, lambda p: p.quotas.get())
    assert excinfo.value.code == code
    assert excinfo.value.status_code is None
    assert excinfo.value.__cause__ is None

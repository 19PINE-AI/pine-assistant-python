"""Call recording: session config, encryption keys, the call history and the card."""

import json
from datetime import datetime, timedelta, timezone

import httpx
import pytest

from pine_assistant import (
    MANAGED_USER_HEADER,
    AsyncPineAI,
    CallArtifacts,
    CallArtifactsEncryption,
    EncryptionKey,
    EncryptionKeyList,
    PhoneCall,
    PhoneCallEndReasonDetails,
    PhoneCallPage,
    PineAI,
    PlatformError,
    SessionConfig,
    SessionError,
)
from pine_assistant.models.task import ToolStatusData

API_KEY = "pine_sk_test_c2VjcmV0LWtleS1mb3ItdGVzdHM"
PINE_USER_ID = "730194412688371"
BASE_URL = "https://pine.test"
KEY_ID = "700000000000000001"
CALL_ID = "00000000-0000-4000-8000-000000000001"
PUBLIC_KEY = "-----BEGIN PUBLIC KEY-----\nMIIBojAN\n-----END PUBLIC KEY-----\n"


def success(data):
    return {"status": "success", "data": data}


def failure(status, code):
    return httpx.Response(status, json={"status": "error", "error": {"code": code, "message": code}})


ENCRYPTION_KEY = {
    "id": KEY_ID,
    "name": "production",
    "public_key": PUBLIC_KEY,
    "public_key_sha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
    "created_at": "2026-12-17T08:00:00Z",
    "deleted_at": None,
}

ENCRYPTED_CALL = {
    "call_id": CALL_ID,
    "session_id": "700000000000000002",
    "direction": "outbound",
    "status": "completed",
    "duration_seconds": 257,
    "counterpart_name": "Acme Internet",
    "to_number": "+14155550123",
    "started_at": "2026-12-11T08:00:00Z",
    "dialed_at": "2026-12-11T08:00:01Z",
    "answered_at": "2026-12-11T08:00:12Z",
    "ended_at": "2026-12-11T08:04:17Z",
    "end_reason": "agent_hangup",
    "updated_at": "2026-12-11T08:06:40Z",
    "artifacts": {
        "files_expire_at": "2027-01-10T08:00:00Z",
        "urls_expire_at": "2026-12-11T09:06:40Z",
        "encryption": {"key_id": KEY_ID, "public_key_sha256": ENCRYPTION_KEY["public_key_sha256"]},
        "redacted": {
            "redaction_status": "ok",
            "audio": {
                "status": "ready",
                "duration_ms": 245300,
                "url": "https://storage.googleapis.com/a.mp3.enc",
                "content_type": "application/octet-stream",
                "sha256": "ab" * 32,
                "size_bytes": 982144,
            },
            "transcript": {"status": "expired"},
        },
        "unredacted": {"audio": {"status": "failed", "error": "encryption_failed"}},
    },
}

FAILED_CALL = {
    "call_id": CALL_ID,
    "session_id": "700000000000000002",
    "direction": "outbound",
    "status": "failed",
    "started_at": "2026-12-11T08:00:00Z",
    "ended_at": "2026-12-11T08:00:03Z",
    "end_reason": "dial_failed",
    "updated_at": "2026-12-11T08:00:03Z",
}

UNRECORDED_CALL = {
    "call_id": "00000000-0000-4000-8000-000000000002",
    "session_id": 700000000000000003,
    "direction": "inbound",
    "status": "missed",
    "from_number": "+14155550101",
    "started_at": "2026-12-11T07:30:00Z",
    "updated_at": "2026-12-11T07:30:40Z",
}


class Recorder:
    def __init__(self, response: httpx.Response):
        self.requests: list[httpx.Request] = []
        self.response = response

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self.response

    def body(self):
        return json.loads(self.requests[-1].content)


async def call(sync: bool, recorder: Recorder, method):
    """Runs method(client) on a sync or an async client that acts for the managed user."""
    transport = httpx.MockTransport(recorder)
    if sync:
        with PineAI(api_key=API_KEY, user_id=PINE_USER_ID, base_url=BASE_URL, http_transport=transport) as client:
            return method(client)
    async with AsyncPineAI(
        api_key=API_KEY, user_id=PINE_USER_ID, base_url=BASE_URL, http_transport=transport,
    ) as client:
        return await method(client)


RECORDING = {"files": ["audio", "transcript"], "variants": ["redacted", "unredacted"]}
STORED_CONFIG = {
    "caller_id": "platform",
    "ai_disclosure": "proactive",
    "recording_disclosure": "proactive",
    "call_artifacts": {**RECORDING, "encryption": {"key_id": KEY_ID}},
}


@pytest.mark.parametrize("sync", [False, True])
@pytest.mark.parametrize(("call_artifacts", "sent"), [
    ({**RECORDING, "encryption": {"key_id": KEY_ID}}, {**RECORDING, "encryption": {"key_id": KEY_ID}}),
    ({**RECORDING, "encryption": {"key_id": int(KEY_ID)}}, {**RECORDING, "encryption": {"key_id": KEY_ID}}),
    ({"files": ["audio"], "variants": ["redacted"], "encryption": None}, {"files": ["audio"], "variants": ["redacted"]}),
    (
        CallArtifacts(**RECORDING, encryption=CallArtifactsEncryption(key_id=KEY_ID)),
        {**RECORDING, "encryption": {"key_id": KEY_ID}},
    ),
    (CallArtifacts(files=["transcript"], variants=["redacted"]), {"files": ["transcript"], "variants": ["redacted"]}),
    ({"files": ("audio",), "variants": ("redacted",)}, {"files": ["audio"], "variants": ["redacted"]}),
])
async def test_recording_update_sends_the_settings_as_the_managed_user(sync, call_artifacts, sent):
    recorder = Recorder(httpx.Response(200, json=success(STORED_CONFIG)))
    config = await call(sync, recorder, lambda client: client.sessions.update_config(
        7, recording_disclosure="proactive", call_artifacts=call_artifacts,
    ))

    assert recorder.body() == {"recording_disclosure": "proactive", "call_artifacts": sent}
    [request] = recorder.requests
    assert (request.method, request.url.path) == ("PUT", "/api/v2/sessions/7/config")
    assert request.headers[MANAGED_USER_HEADER] == PINE_USER_ID
    assert config.recording_disclosure == "proactive"
    assert config.call_artifacts == CallArtifacts(**RECORDING, encryption=CallArtifactsEncryption(key_id=KEY_ID))


@pytest.mark.parametrize("sync", [False, True])
@pytest.mark.parametrize("settings", [
    {"recording_disclosure": "on_request"},
    {"recording_disclosure": True},
    {"call_artifacts": {"files": ["audio"]}},
    {"call_artifacts": {"files": [], "variants": ["redacted"]}},
    {"call_artifacts": {"files": ["video"], "variants": ["redacted"]}},
    {"call_artifacts": {"files": "audio", "variants": ["redacted"]}},
    {"call_artifacts": {"files": ["audio"], "variants": ["clear"]}},
    {"call_artifacts": {**RECORDING, "notify": True}},
    {"call_artifacts": {**RECORDING, "encryption": {}}},
    {"call_artifacts": {**RECORDING, "encryption": {"key_id": KEY_ID, "public_key": PUBLIC_KEY}}},
    {"call_artifacts": {**RECORDING, "encryption": {"key_id": "0"}}},
    {"call_artifacts": {**RECORDING, "encryption": {"key_id": "007"}}},
    {"call_artifacts": {**RECORDING, "encryption": {"key_id": True}}},
    {"call_artifacts": {**RECORDING, "encryption": {"key_id": "9223372036854775808"}}},
    {"call_artifacts": ["audio"]},
    {"call_artifacts": CallArtifacts(**RECORDING, encryption_key_id=KEY_ID)},
    {"call_artifacts": CallArtifacts(**RECORDING, encryption={"key_id": KEY_ID, "public_key": PUBLIC_KEY})},
])
async def test_invalid_recording_update_never_sends_request(sync, settings):
    recorder = Recorder(httpx.Response(200, json=success({})))
    with pytest.raises(ValueError):
        await call(sync, recorder, lambda client: client.sessions.update_config(7, **settings))
    assert recorder.requests == []


@pytest.mark.parametrize("sync", [False, True])
@pytest.mark.parametrize(("settings", "sent"), [
    ({"call_artifacts": None}, {"call_artifacts": None}),
    (
        {"caller_id": "user", "recording_disclosure": "disabled", "call_artifacts": None},
        {"caller_id": "user", "recording_disclosure": "disabled", "call_artifacts": None},
    ),
    ({"caller_id": "user"}, {"caller_id": "user"}),
])
async def test_call_artifacts_none_stops_recording_and_omitted_keeps_it(sync, settings, sent):
    recorder = Recorder(httpx.Response(200, json=success({"caller_id": "user", "call_artifacts": None})))
    config = await call(sync, recorder, lambda client: client.sessions.update_config(7, **settings))
    assert recorder.body() == sent
    assert config.call_artifacts is None


@pytest.mark.parametrize("sync", [False, True])
@pytest.mark.parametrize("code", [
    "call_recording_requires_disclosure", "encryption_required", "encryption_key_not_found",
])
async def test_server_refusal_of_recording_surfaces_as_session_error(sync, code):
    recorder = Recorder(failure(400, code))
    with pytest.raises(SessionError) as excinfo:
        await call(sync, recorder, lambda client: client.sessions.update_config(7, call_artifacts=RECORDING))
    assert (excinfo.value.code, excinfo.value.status_code) == (code, 400)


@pytest.mark.parametrize("sync", [False, True])
@pytest.mark.parametrize(("payload", "expected"), [
    (STORED_CONFIG, CallArtifacts(**RECORDING, encryption=CallArtifactsEncryption(key_id=KEY_ID))),
    ({**STORED_CONFIG, "call_artifacts": {**RECORDING, "encryption": None}}, CallArtifacts(**RECORDING)),
    ({"ai_disclosure": "proactive", "recording_disclosure": "disabled"}, None),
])
async def test_get_config_reads_recording(sync, payload, expected):
    recorder = Recorder(httpx.Response(200, json=success(payload)))
    config = await call(sync, recorder, lambda client: client.sessions.get_config(7))
    assert isinstance(config, SessionConfig)
    assert config.call_artifacts == expected
    assert config.recording_disclosure == payload["recording_disclosure"]


def assert_partner_request(request: httpx.Request, method: str, path: str):
    assert (request.method, request.url.path) == (method, path)
    assert request.headers["Authorization"] == f"Bearer {API_KEY}"
    assert MANAGED_USER_HEADER not in request.headers


@pytest.mark.parametrize("sync", [False, True])
@pytest.mark.parametrize("status", [200, 201])
async def test_create_encryption_key_as_the_partner(sync, status):
    recorder = Recorder(httpx.Response(status, json=success(ENCRYPTION_KEY)))
    key = await call(sync, recorder, lambda client: client.platform.encryption_keys.create(
        name="production", public_key=PUBLIC_KEY,
    ))

    assert key == EncryptionKey(**ENCRYPTION_KEY)
    assert recorder.body() == {"name": "production", "public_key": PUBLIC_KEY}
    assert_partner_request(recorder.requests[0], "POST", "/api/platform/v1/encryption-keys")


@pytest.mark.parametrize("sync", [False, True])
async def test_list_and_get_encryption_keys(sync):
    deleted = {**ENCRYPTION_KEY, "id": 700000000000000003, "deleted_at": "2026-12-18T00:00:00Z"}
    recorder = Recorder(httpx.Response(200, json=success({"encryption_keys": [ENCRYPTION_KEY]})))
    keys = await call(sync, recorder, lambda client: client.platform.encryption_keys.list())
    assert keys == EncryptionKeyList(encryption_keys=[EncryptionKey(**ENCRYPTION_KEY)])
    assert_partner_request(recorder.requests[0], "GET", "/api/platform/v1/encryption-keys")

    recorder = Recorder(httpx.Response(200, json=success(deleted)))
    key = await call(sync, recorder, lambda client: client.platform.encryption_keys.get(700000000000000003))
    assert (key.id, key.deleted_at) == ("700000000000000003", "2026-12-18T00:00:00Z")
    assert_partner_request(recorder.requests[0], "GET", "/api/platform/v1/encryption-keys/700000000000000003")


@pytest.mark.parametrize("sync", [False, True])
async def test_delete_encryption_key(sync):
    recorder = Recorder(httpx.Response(204))
    result = await call(sync, recorder, lambda client: client.platform.encryption_keys.delete(KEY_ID))
    assert result is None
    assert_partner_request(recorder.requests[0], "DELETE", f"/api/platform/v1/encryption-keys/{KEY_ID}")


@pytest.mark.parametrize("sync", [False, True])
@pytest.mark.parametrize(("status", "code"), [
    (400, "invalid_encryption_public_key"),
    (409, "encryption_key_deleted"),
    (409, "encryption_key_limit_reached"),
])
async def test_encryption_key_refusal_surfaces_as_platform_error(sync, status, code):
    recorder = Recorder(failure(status, code))
    with pytest.raises(PlatformError) as excinfo:
        await call(sync, recorder, lambda client: client.platform.encryption_keys.create(
            name="production", public_key=PUBLIC_KEY,
        ))
    assert (excinfo.value.code, excinfo.value.status_code) == (code, status)


@pytest.mark.parametrize("sync", [False, True])
@pytest.mark.parametrize("public_key", [
    "-----BEGIN PRIVATE KEY-----\nMIIE\n-----END PRIVATE KEY-----\n",  # gitleaks:allow
    "-----BEGIN RSA PRIVATE KEY-----\nMIIE\n-----END RSA PRIVATE KEY-----\n",  # gitleaks:allow
    PUBLIC_KEY + "-----BEGIN PRIVATE KEY-----\nMIIE\n-----END PRIVATE KEY-----\n",  # gitleaks:allow
])
async def test_private_key_is_never_sent(sync, public_key):
    recorder = Recorder(httpx.Response(201, json=success(ENCRYPTION_KEY)))
    with pytest.raises(ValueError, match="private key"):
        await call(sync, recorder, lambda client: client.platform.encryption_keys.create(
            name="production", public_key=public_key,
        ))
    assert recorder.requests == []


@pytest.mark.parametrize("sync", [False, True])
@pytest.mark.parametrize("key_id", ["0", "007", " 1", "", "9223372036854775808", True, None])
async def test_invalid_key_id_never_sends_request(sync, key_id):
    recorder = Recorder(httpx.Response(204))
    with pytest.raises(ValueError):
        await call(sync, recorder, lambda client: client.platform.encryption_keys.delete(key_id))
    assert recorder.requests == []


@pytest.mark.parametrize("sync", [False, True])
async def test_list_phone_calls_with_filters(sync):
    recorder = Recorder(httpx.Response(200, json=success({
        "items": [ENCRYPTED_CALL, UNRECORDED_CALL], "next_cursor": "1765438200000000.700000000000000011",
    })))
    tokyo = timezone(timedelta(hours=9))
    page = await call(sync, recorder, lambda client: client.phone_calls.list(
        session_id=700000000000000002,
        started_after=datetime(2026, 12, 1, 9, 0, tzinfo=tokyo),
        started_before=datetime(2027, 1, 1, tzinfo=timezone.utc),
        cursor="1765438200000000.700000000000000010",
        limit=50,
    ))

    [request] = recorder.requests
    assert (request.method, request.url.path) == ("GET", "/api/v2/phone-calls")
    assert dict(request.url.params) == {
        "session_id": "700000000000000002",
        "started_after": "2026-12-01T00:00:00Z",
        "started_before": "2027-01-01T00:00:00Z",
        "cursor": "1765438200000000.700000000000000010",
        "limit": "50",
    }
    assert request.headers[MANAGED_USER_HEADER] == PINE_USER_ID
    assert isinstance(page, PhoneCallPage)
    assert page.next_cursor == "1765438200000000.700000000000000011"
    unrecorded = page.items[1]
    assert (unrecorded.session_id, unrecorded.from_number, unrecorded.artifacts) == (
        "700000000000000003", "+14155550101", None,
    )


@pytest.mark.parametrize("sync", [False, True])
@pytest.mark.parametrize("cause", ["user_busy", "future_cause"])
async def test_list_and_get_preserve_dial_failure_cause(sync, cause):
    data = {**FAILED_CALL, "end_reason_details": {"cause": cause}}
    recorder = Recorder(httpx.Response(200, json=success({"items": [data]})))
    page = await call(sync, recorder, lambda client: client.phone_calls.list())
    recorder = Recorder(httpx.Response(200, json=success(data)))
    detail = await call(sync, recorder, lambda client: client.phone_calls.get(CALL_ID))

    for item in (page.items[0], detail):
        assert item.end_reason == "dial_failed"
        assert isinstance(item.end_reason_details, PhoneCallEndReasonDetails)
        assert item.end_reason_details.cause == cause


@pytest.mark.parametrize("reason", ["dial_failed", "dial_busy", "dial_no_answer"])
def test_phone_call_preserves_end_reason_without_details(reason):
    item = PhoneCall.model_validate({**FAILED_CALL, "end_reason": reason})
    assert item.end_reason == reason
    assert item.end_reason_details is None


@pytest.mark.parametrize("sync", [False, True])
async def test_get_an_encrypted_phone_call(sync):
    recorder = Recorder(httpx.Response(200, json=success(ENCRYPTED_CALL)))
    phone_call = await call(sync, recorder, lambda client: client.phone_calls.get(CALL_ID))

    assert recorder.requests[0].url.path == f"/api/v2/phone-calls/{CALL_ID}"
    assert isinstance(phone_call, PhoneCall)
    artifacts = phone_call.artifacts
    assert artifacts.encryption.key_id == KEY_ID
    assert (artifacts.redacted.audio.content_type, artifacts.redacted.audio.size_bytes) == (
        "application/octet-stream", 982144,
    )
    assert artifacts.redacted.transcript.status == "expired"
    assert artifacts.unredacted.audio.error == "encryption_failed"
    assert artifacts.unredacted.transcript is None


@pytest.mark.parametrize("sync", [False, True])
async def test_delete_a_phone_call_and_a_missing_one(sync):
    recorder = Recorder(httpx.Response(204))
    assert await call(sync, recorder, lambda client: client.phone_calls.delete(CALL_ID)) is None
    assert (recorder.requests[0].method, recorder.requests[0].url.path) == ("DELETE", f"/api/v2/phone-calls/{CALL_ID}")

    recorder = Recorder(failure(404, "phone_call_not_found"))
    with pytest.raises(SessionError) as excinfo:
        await call(sync, recorder, lambda client: client.phone_calls.delete(CALL_ID))
    assert (excinfo.value.code, excinfo.value.status_code) == ("phone_call_not_found", 404)


@pytest.mark.parametrize("sync", [False, True])
@pytest.mark.parametrize("method", [
    lambda client: client.phone_calls.get(""),
    lambda client: client.phone_calls.get(" x"),
    lambda client: client.phone_calls.get("."),
    lambda client: client.phone_calls.delete(".."),
    lambda client: client.phone_calls.list(limit=0),
    lambda client: client.phone_calls.list(limit=101),
    lambda client: client.phone_calls.list(cursor=""),
    lambda client: client.phone_calls.list(session_id=0),
    lambda client: client.phone_calls.list(started_after=datetime(2026, 12, 1)),
])
async def test_invalid_phone_call_arguments_never_send_request(sync, method):
    recorder = Recorder(httpx.Response(200, json=success({"items": []})))
    with pytest.raises(ValueError):
        await call(sync, recorder, method)
    assert recorder.requests == []


def test_phone_call_repr_leaves_out_urls_and_transcripts():
    content = {"utterances": [{"role": "remote", "start_ms": 0, "end_ms": 900, "text": "SECRET-TRANSCRIPT"}]}
    phone_call = PhoneCall.model_validate({
        **ENCRYPTED_CALL,
        "artifacts": {
            "files_expire_at": "2027-03-11T08:00:00Z",
            "redacted": {
                "audio": {"status": "ready", "url": "https://storage.example/SECRET-URL"},
                "transcript": {"status": "ready", "content": content},
            },
        },
    })

    for text in (str(phone_call), repr(phone_call)):
        assert "SECRET-URL" not in text
        assert "SECRET-TRANSCRIPT" not in text
    assert phone_call.artifacts.redacted.audio.url == "https://storage.example/SECRET-URL"
    assert phone_call.artifacts.redacted.transcript.content == content


@pytest.mark.parametrize("data", [
    {**ENCRYPTED_CALL, "artifacts": {"redacted": {}}},
    {**FAILED_CALL, "end_reason_details": {}},
])
async def test_malformed_phone_call_response_is_an_invalid_response(data):
    recorder = Recorder(httpx.Response(200, json=success(data)))
    with pytest.raises(SessionError, match="invalid phone call response") as excinfo:
        await call(False, recorder, lambda client: client.phone_calls.get(CALL_ID))
    assert excinfo.value.code == "invalid_response"


def test_tool_status_card_reads_each_variant():
    card = ToolStatusData.model_validate({
        "operation_id": CALL_ID,
        "tool_name": "phone_call",
        "status": "completed",
        "direction": "outbound",
        "artifacts": {
            "redacted": {
                "redaction_status": "ok",
                "audio": {"status": "failed", "error": "redaction_needs_word_times"},
                "transcript": {"status": "ready"},
            },
            "unredacted": {"audio": {"status": "ready", "duration_ms": 30000}},
        },
    })

    assert card.direction == "outbound"
    assert card.artifacts.redacted.audio.error == "redaction_needs_word_times"
    assert card.artifacts.unredacted.audio.duration_ms == 30000
    assert ToolStatusData.model_validate({"operation_id": CALL_ID}).artifacts is None

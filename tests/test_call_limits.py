"""The session config's call_limits: the telephony cost of each call."""

import json

import httpx
import pytest

from pine_assistant import AsyncPineAI, CallLimits, PineAI, SessionConfig

LIMITS = {"max_telephony_cost_usd": 2.5}


async def update(sync, stored, **settings):
    """Runs update_config(7, **settings) and returns the requests sent and the config."""
    requests: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"status": "success", "data": stored})

    options = {
        "api_key": "pine_sk_test_c2VjcmV0LWtleS1mb3ItdGVzdHM",
        "user_id": "730194412688371",
        "base_url": "https://pine.test",
        "http_transport": httpx.MockTransport(handle),
    }
    try:
        if sync:
            with PineAI(**options) as client:
                return requests, client.sessions.update_config(7, **settings)
        async with AsyncPineAI(**options) as client:
            return requests, await client.sessions.update_config(7, **settings)
    except ValueError:
        assert requests == []
        raise


@pytest.mark.parametrize("sync", [False, True])
@pytest.mark.parametrize("call_limits", [LIMITS, CallLimits(**LIMITS)])
async def test_call_limits_are_sent_and_read_back(sync, call_limits):
    [request], config = await update(sync, {"ai_disclosure": "proactive", "call_limits": LIMITS}, call_limits=call_limits)
    assert (request.method, request.url.path) == ("PUT", "/api/v2/sessions/7/config")
    assert json.loads(request.content) == {"call_limits": LIMITS}
    assert config.call_limits == CallLimits(**LIMITS)


@pytest.mark.parametrize("sync", [False, True])
@pytest.mark.parametrize(("settings", "sent"), [
    ({"call_limits": None}, {"call_limits": None}),
    ({"caller_id": "user", "call_limits": None}, {"caller_id": "user", "call_limits": None}),
    ({"caller_id": "user"}, {"caller_id": "user"}),
])
async def test_call_limits_none_removes_them_and_omitted_keeps_them(sync, settings, sent):
    [request], config = await update(sync, {"caller_id": "user"}, **settings)
    assert json.loads(request.content) == sent
    assert config.call_limits is None


@pytest.mark.parametrize("sync", [False, True])
@pytest.mark.parametrize("call_limits", [
    {},
    2,
    [2],
    {"max_telephony_cost_usd": 0},
    {"max_telephony_cost_usd": -1},
    {"max_telephony_cost_usd": "2"},
    {"max_telephony_cost_usd": True},
    {"max_telephony_cost_usd": None},
    {"max_telephony_cost_usd": float("nan")},
    {"max_telephony_cost_usd": float("inf")},
    {"max_telephony_cost_usd": 2, "max_calls": 1},
    CallLimits(),
    CallLimits(max_telephony_cost_usd=0),
    CallLimits(max_telephony_cost_usd=2, max_calls=1),
])
async def test_invalid_call_limits_never_send_a_request(sync, call_limits):
    with pytest.raises(ValueError):
        await update(sync, {}, call_limits=call_limits)


@pytest.mark.parametrize(("stored", "cost"), [
    ({**LIMITS, "max_calls": 1}, 2.5),
    ({"max_telephony_cost_usd": None, "max_calls": 1}, None),
    ({"max_calls": 1}, None),
])
def test_session_config_keeps_limits_added_by_the_server(stored, cost):
    config = SessionConfig(call_limits=stored)
    assert config.call_limits.max_telephony_cost_usd == cost
    assert config.call_limits.model_extra == {"max_calls": 1}

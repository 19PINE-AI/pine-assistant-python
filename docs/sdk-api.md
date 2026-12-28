# Python SDK

This page lists the API of the `pine_assistant` package. The sections before
[Platform API (partners)](#platform-api-partners) apply to everyone: a Pine
user who signs in with email, and a partner acting for one of its managed
users. That last part adds what only a partner uses.

This page covers the Python layer: method signatures, what the SDK checks
before a request, and examples. What a route, a state or an error means is in
[docs/http-api.md](http-api.md); what an event means is in
[docs/socketio.md](socketio.md).

## Clients and sign-in

### Clients

`AsyncPineAI` has REST and real-time Socket.IO. `PineAI` has REST only. Both
take `access_token`, `user_id` and `api_key`, but their positional order
differs: `PineAI`'s second parameter is `base_url`, and its `user_id` is
keyword-only. Pass these arguments by keyword.

| Arguments | Mode |
|---|---|
| `access_token=token, user_id=id` | Acts for the Pine user who signed in. See [Sign in](#sign-in). REST calls need only `access_token`; `connect()` also needs `user_id`. |
| `api_key=key`, with or without `user_id` | A partner. See [Partner client](#partner-client). |

A client tracks one session. Concurrent sessions need one client each.

`disconnect()` only ends the real-time connection. `aclose()` (including the
end of `async with`) also releases the SDK-owned HTTP client. If you pass an
`httpx.AsyncClient`, it remains your responsibility to close it. Use
`api_base_path` to select an API prefix; it defaults to `/api` for compatibility.

`PineAI` is a synchronous REST client. It returns values directly for auth and
session resources; use `AsyncPineAI` for Socket.IO and streaming.

```python
from pine_assistant import PineAI

with PineAI(access_token="...") as client:      # REST only: no user_id needed
    print(client.auth.me().user_id)
    for session in client.sessions.list(limit=20).sessions:
        print(session.id, session.title)
```

### Sign in

A Pine user signs in with an emailed code. The steps are described in
[Sign in](http-api.md#sign-in).

| Method | Returns |
|---|---|
| `auth.request_code(email)` | `dict` with `request_token`. |
| `auth.verify_code(email, code, request_token)` | `dict` with `access_token` and `id`, the user ID. The client then uses this `access_token`. |
| `auth.me()` | `AuthIdentity` with `user_id`. |

```python
async with AsyncPineAI() as client:
    sent = await client.auth.request_code("ada@example.com")
    user = await client.auth.verify_code("ada@example.com", "1234", sent["request_token"])
# Store user["access_token"] securely; pass it with user_id=user["id"].
```

The CLI does the same with `pine auth login` and saves the token to
`~/.pine/config.json`.

A partner does not sign in: it uses its key. See
[Platform API (partners)](#platform-api-partners).

## Sessions over REST

| Method | Returns |
|---|---|
| `auth.me()` | `AuthIdentity` with `user_id` |
| `sessions.create()` | the new session (`dict`) |
| `sessions.list(...)` | `SessionListResponse` |
| `sessions.get(session_id)` | `SessionInfo` |
| `sessions.send_message(session_id, content, ..., client_now_date=None)` | `SessionMessageStatus` |
| `sessions.history(session_id, *, limit=30, before_message_id=None)` | `SessionHistoryPage`: one page of stored messages, newest first |
| `sessions.start_task(session_id)` | `dict` |
| `sessions.stop_task(session_id)` | `dict` |
| `sessions.end_task(session_id)` | `SessionInfo` |
| `sessions.outcomes(session_id, ...)` | `SessionOutcomesPage` |
| `sessions.upload_attachment(file_path)` | `list` of attachments |

The routes behind these methods are listed in
[Session routes](http-api.md#session-routes). The session settings,
`sessions.get_config()` and `sessions.update_config()`, are in
[Session settings](#session-settings).

```python
async with AsyncPineAI(access_token="...") as client:
    identity = await client.auth.me()               # AuthIdentity(user_id="...")
    sessions = await client.sessions.list(limit=20) # SessionListResponse
    session = await client.sessions.get("123")     # SessionInfo
```

The list call sends `ensure_copilot=false` by default. It is read-only when
used with a backend that supports this query option; older backends may ignore
it and retain their legacy Copilot behavior.

Use `await client.sessions.end_task(session_id)` to request a user-ended task;
the synchronous client provides the same method without `await`. The backend
checks ownership and eligibility, and the method returns the updated
`SessionInfo`. This is not proof that the task objective succeeded or that an
external action has already stopped. The SDK never retries this write: after a
timeout or server error, query the session and its history before deciding
whether to retry, because the state may already have changed.

Use `sessions.send_message()` when an application needs the REST write
acknowledgement without joining Socket.IO. It returns a typed status: `received`
means the message was persisted, `delivered` means it was handed to the agent,
and `delivery_failed` means that handoff failed. None of these statuses means
that a task has finished. A timeout or connection error leaves persistence
unknown, so the SDK never retries a send; read the session's history before
deciding what to do next.

```python
status = await client.sessions.send_message(
    "123", "Continue the task", request_id="ui-click-42",
)
if status.status == "delivered":
    print(status.message_id, status.revision)

outcomes = await client.sessions.outcomes("123")
for outcome in outcomes.items:
    print(outcome.outcome_id, outcome.outcome_narrative)
```

`outcomes()` returns newest-first persisted Outcomes. Follow `next_cursor` to
request older pages with `before=...`; `total` is a first-page snapshot and is
not a pagination signal.

### How a task runs

The agent talks with the user, prepares the task, and then starts it on its
own. `sessions.get()` returns the session's `state`. The states are listed in
[How a task runs](http-api.md#how-a-task-runs).
Use `sessions.start_task()` only for a task that did not start on its own, that
is paused, or that you stopped with `sessions.stop_task()`. See
[Stop and continue](http-api.md#stop-and-continue).

Without Socket.IO, send with `sessions.send_message()` and read the replies
with `sessions.history()`. To read older messages, pass `next_message_id` as
`before_message_id`. When `next_message_id` is `None`, there are no older
messages. What each message holds, and when a reply appears, is described in
[Session routes](http-api.md#session-routes).

### Attachments

```python
attachments = await client.sessions.upload_attachment("bill.pdf")
```

## Real time (`AsyncPineAI` only)

We recommend these methods to talk with the agent. You get its replies, its
questions and each change of `state` as they happen. What each event means is
in [docs/socketio.md](socketio.md): see
[The supported surface](socketio.md#the-supported-surface),
[What to respond to](socketio.md#what-to-respond-to) and
[When a session cannot proceed](socketio.md#when-a-session-cannot-proceed).

| Method | What it does |
|---|---|
| `connect()` | Opens Socket.IO and waits for the server to be ready. |
| `join_session(session_id)` | Joins a session. Do this before the methods below. |
| `rebuild(session_id)` | Loads all stored messages of the session. |
| `chat(session_id, content, ...)` | Sends a message and yields the events of the turn. |
| `send_message(session_id, content, ...)` | Sends a message and does not wait. |
| `listen(session_id, ...)` / `subscribe(session_id)` | Yields events without sending. |
| `submit_form_response(session_id, message_id, answers)` | Replies to an agent form. |
| `leave_session(session_id)` | Leaves a session. |
| `disconnect()` / `aclose()` | Closes Socket.IO / closes everything. |

### When a turn ends

`chat()` yields until the agent has spoken and then gone quiet — two seconds of
silence following text, a form, or a document. Silence following anything else
is read as work still running: an agent that says "placing the call now" and
starts a call is not finished, and the wait stays long.

A turn also ends when `session:state` settles — `task_finished`,
`task_cancelled`, `credits_exhausted` or `task_paused`. What each means is in
[When a session cannot proceed](socketio.md#when-a-session-cannot-proceed).

Nothing else ends a turn, so a turn whose last event is neither content nor a
settled state waits. Pass `turn_timeout` to bound it in wall-clock seconds;
whatever arrived before the deadline is still yielded.

```python
async for event in client.chat(sid, "...", turn_timeout=120):
    ...
```

Without `turn_timeout` a turn is waited on indefinitely. Note also that a task
outlives the turn that started it: an outbound call reports through
`session:tool_status` minutes after `chat()` has returned, which `subscribe()`
is for.

### Everything else passes through

The server emits many more events. The SDK delivers every one of them unchanged
rather than dropping them, but it models none of them:

```python
from pine_assistant import is_supported_event

async for event in client.chat(session_id, "..."):
    if not is_supported_event(event.type):
        continue          # or handle it yourself, at your own risk
```

An unsupported event may also change without a new SDK version. To send one,
use `client.emit_event(...)`. Some of them are questions to the user that the
SDK has no interface for. What to do with them is in
[Other events](socketio.md#other-events).

### Continuing an existing session

```python
result = await client.sessions.list(limit=20)

await client.join_session(existing_session_id)
messages = await client.rebuild(existing_session_id)
async for event in client.chat(existing_session_id, "What is the status?"):
    ...
```

To hand a session back to the user in the web app:

```python
print(AsyncPineAI.session_url(session_id))
```

### Recovery

State is rebuilt, never resumed. `join_session()` always joins from scratch,
and `rebuild()` pages through history until the cursor is exhausted — a short
or empty page does not mean the range is done.

```python
remove = client.on_reconnect(lambda: asyncio.create_task(reload(session_id)))
```

Rebuild on every join, on every reconnect, and whenever a session you are
tracking has been silent for a while; see
[Handle a disconnect](socketio.md#handle-a-disconnect).

`rebuild()` returns messages of every type, including unsupported ones.
Filtering them is yours to do.

### When a session cannot proceed

What each state and event means is in
[When a session cannot proceed](socketio.md#when-a-session-cannot-proceed).
In Python:

```python
from pine_assistant import S2CEvent

if event.type == S2CEvent.SESSION_STATE:
    state = (event.data or {}).get("content")
    if state == "credits_exhausted":
        ...   # waiting on the account, not on the agent
    if state == "task_paused":
        ...   # waiting for sessions.start_task()
    if state in ("task_finished", "task_cancelled"):
        ...   # the task is over
if event.type == S2CEvent.SESSION_RESTRICTION:
    ...   # an account restriction — the task will not complete
if event.type == S2CEvent.SESSION_ERROR:
    ...   # the only channel for server-reported failures
```

When `sessions.get()` returns `is_stale` set, continue the expired session in a new one:

```python
new = await client.sessions.create()
await client.join_session(new["id"])
client.send_message(new["id"], "...", referenced_sessions=[{"session_id": old_id}])
```

## Answer a form

When the agent needs information, it sends a `session:form_to_user` form. Read
its fields, then pass one answer per field `name` to `submit_form_response()`.

- **Live:** the form arrives as an event from `chat()`, `listen()` or
  `subscribe()`. Use `event.message_id`, and read the fields from `event.data`.
- **Later**, for example after a reconnect: find the newest
  `session:form_to_user` message from the agent in `rebuild()` or
  `sessions.history()`. For `sessions.history()`, read `data` with
  `json.loads()`.

Answer only a form whose `form.is_submitted` is `false`.

```python
from pine_assistant.models import FormToUserData

if event.type == "session:form_to_user":
    form = FormToUserData.model_validate(event.data).form
    answers = {field.name: ... for field in form.fields}
    await client.submit_form_response(session_id, event.message_id, answers)
```

`submit_form_response()` is an async method on a connected client:

```python
await client.connect()
try:
    receipt = await client.submit_form_response(
        "123", "456", {"contact_name": "Example User"},
    )
finally:
    await client.disconnect()
```

The method re-reads the original agent form from authenticated history, preserves
its message and request IDs, validates visible required fields, and JSON-encodes
array answers like the web app. Callers cannot override field privacy levels.
The backend's `session:message_status` receipt supplies the persisted reply ID:
`delivered` means it reached the agent and `received` means it was persisted but
delivery was not observed before the deadline. `unknown` requires checking
history before deciding whether to submit again. Each Socket.IO connection sends
a form only once because a late receipt cannot identify an attempt; reconnects
never retry or replay form submissions. A transport ACK is not a delivery
receipt. The legacy synchronous `send_form_response()` is deprecated because it
cannot verify the original form request.

## The user's time

Send the user's current local time, with its UTC offset, as `client_now_date`
with each message. What Pine does with it is described in
[The user's time](http-api.md#the-users-time).

- A value without an offset raises `ValueError` before any request is sent.
- `chat()` and `send_message()` on Socket.IO take the same `client_now_date`.

```python
from datetime import datetime
from zoneinfo import ZoneInfo

now = datetime.now(ZoneInfo("America/New_York")).isoformat(timespec="seconds")
await client.sessions.send_message(session_id, "Book a table for tomorrow at 7 pm", client_now_date=now)
```

## Errors

Every error from the server is a `PineAIError` with `code` and `status_code`.
Some methods raise a subclass: `PlatformError` from `platform.*`, `AuthError`
from `auth.*`, and `SessionError` from `sessions.list`, `get`, `get_config`,
`update_config`, `send_message`, `history`, `outcomes` and `end_task`. Other `sessions`
methods, such as `create` and `start_task`, raise `PineAIError` itself.
`connect()` raises `ConnectionError`.

The codes are listed with each route in [docs/http-api.md](http-api.md). Like
every SDK error, an error never reproduces the upstream body, the key, the
`external_id` or the user ID.

## Helpers

| Name | Use |
|---|---|
| `validate_client_now_date(value)` | Checks that a `client_now_date` has a UTC offset. |

## Platform API (partners)

This part lists the SDK API that a partner uses to act for its managed users.
What applies to a managed user is stated in
[Platform API (partners)](http-api.md#platform-api-partners). The partner flow, how to get a key, what each route and error means, and the
partner's limits are in
[Platform API (partners)](http-api.md#platform-api-partners) and
[Limits and production](http-api.md#limits-and-production).

### Partner client

| Arguments | Mode |
|---|---|
| `api_key=key` | Partner client. It can call only `platform.*` and `settings.assistant_identities()`. Other calls, such as `sessions.list()` or `connect()`, raise `ValueError` before any request is sent. |
| `api_key=key, user_id=user.id` | Acts for that managed user. See [Act for a managed user](#act-for-a-managed-user). |
| `api_key` with `access_token` | Not allowed: `ValueError`. |
| No `api_key` | `platform.*` raises `ValueError`. |

`user_id` must be a string such as `"123456789"`, never an `int`. A client
with `api_key` keeps its key: `set_token()` and `auth.verify_code()` raise
`ValueError`. Use a separate client for a user token.

### Managed users

| Method | Returns |
|---|---|
| `platform.managed_users.create(external_id, *, email=None, name, phone=None, assistant=None)` | `ManagedUser`. |
| `platform.managed_users.get(external_id)` | `ManagedUser` |
| `platform.managed_users.update(external_id, *, email=None, name=None, phone=None, assistant=None)` | `ManagedUser` after the change. |
| `settings.assistant_identities()` | `AssistantIdentityCatalog`: the identities to choose an assistant from. |

What each field means, and the rules for create and update, are in
[Managed users](http-api.md#managed-users). The partner client also reads its
limits, balance and credit usage; see
[Quotas, balance and usage](#quotas-balance-and-usage).

Create the managed user once, and store its `id` in your own user table.
`get()` finds a user by `external_id` if you did not store the `id`.

```python
import os

from pine_assistant import AsyncPineAI

api_key = os.environ["PINE_API_KEY"]

async with AsyncPineAI(api_key=api_key) as partner_client:
    user = await partner_client.platform.managed_users.create(
        "usr_01J9Z3K8QF",
        email="ada@example.com",
        name="Ada Lovelace",
        phone="+14155550100",
    )
    same_user = await partner_client.platform.managed_users.get("usr_01J9Z3K8QF")
    moved_user = await partner_client.platform.managed_users.update("usr_01J9Z3K8QF", phone="+14155550123")
# Save user.id with your own user record.
```

`ManagedUser` has `id`, `external_id`, `email`, `name`, `phone`, `assistant`
and `created_at`. Pass `id` as `user_id`. `assistant` is a
`ManagedUserAssistant` with `identity_id` and `name`, or `None` when the user
uses Pine's default assistant. `email` is `""` when the user has no email.

`update()` changes only the arguments that you give. An argument that is
`None` is not sent, and its stored value does not change. `phone=""` removes
the phone, and `email=""` removes the email. With no arguments, `update()`
changes nothing and returns the stored user.

### Assistant identity

What the assistant is, the catalog, and what each form of `assistant` does
are in [Assistant identity](http-api.md#assistant-identity).

Read the catalog with `settings.assistant_identities()`; a partner client
reads it without a user. Pass `assistant` to `create()` or `update()` as a
`dict` with `identity_id`, `name` or both. A `dict` with other keys or with
values that are not strings raises `ValueError` before any request is sent.

```python
catalog = await partner_client.settings.assistant_identities()
identity = next(item for item in catalog.identities if item.status == "active")
user = await partner_client.platform.managed_users.update(
    "usr_42", assistant={"identity_id": identity.id, "name": "Zoe Park"},
)
```

### Act for a managed user

`user.id` is the Pine user ID, a decimal string such as `"123456789"`. To act
as that user, pass it as `user_id` together with the key. Every user-scoped
REST request then sends the key and a `Pine-Managed-User-Id` header. The
Socket.IO handshake sends the key and `managed_user_id`, and every Socket.IO
message carries the same ID. The SDK checks the form of `user_id` when you
create the client. It accepts only a string, never an `int`. `PineAI` accepts
the same `api_key` and `user_id` for synchronous REST.

```python
async with AsyncPineAI(api_key=api_key, user_id=user.id) as client:
    await client.connect()
    session = await client.sessions.create()
    await client.join_session(session["id"])
    message = "Call my dentist to move Tuesday's appointment"
    async for event in client.chat(session["id"], message):
        print(event.type, event.data)
```

Errors are raised as described in [Errors](#errors). Their codes and causes
are in [Act for a managed user](http-api.md#act-for-a-managed-user),
[Managed users](http-api.md#managed-users) and
[Limits and production](http-api.md#limits-and-production). In Python:

- `client.auth.mint_ticket()` always fails with 403
  `platform_route_not_allowed`, raised as `AuthError`. Managed users cannot mint
  login tickets. Other routes closed to a partner key fail in the same way.
- If the server refuses the Socket.IO handshake, it closes the connection and
  sends no error code. `connect()` then raises `ConnectionError` when
  `ready_timeout` (15 seconds by default) ends. Its `code` is always
  `connection_error`, so it does not tell you the cause. The message tells you
  to check `api_key` and `user_id`.

### Session settings

| Method | Returns |
|---|---|
| `sessions.get_config(session_id)` | `SessionConfig` |
| `sessions.update_config(session_id, *, caller_id=None, ai_disclosure=None, recording_disclosure=None, call_artifacts=<not passed>, call_limits=<not passed>)` | `SessionConfig` after the change. Leave `call_artifacts` or `call_limits` out to keep it; `None` stops recording or removes the limits. |

What each setting does, who may use it, its defaults and the errors are in
[Session settings](http-api.md#session-settings).

- `caller_id` is `"user"` or `"platform"`. Any other value raises `ValueError`
  before any request is sent.
- `ai_disclosure` is `"proactive"`, `"on_request"` or `"disabled"`.
  `AIDisclosure`, exported from `pine_assistant`, types the modes accepted by
  `update_config()`.
- `update_config()` changes only the settings given; `None` leaves a setting
  unchanged and is not sent. A call with no setting to change, a non-string or
  an unknown mode raises `ValueError` before any request is sent.
- `get_config()` returns the effective `ai_disclosure` from the server. It is
  `None` when an older server omits it. It is read as a plain string, so a
  mode added later by the server still parses. The SDK does not choose product
  defaults locally.
- `recording_disclosure` is `"proactive"` or `"disabled"`, typed by
  `RecordingDisclosure`.
- `call_artifacts` is a `CallArtifacts` or a dict with `files`, `variants`
  and optionally `encryption`; see [Call recording](#call-recording). Unlike
  the other settings, `call_artifacts=None` is sent and stops recording, as
  `None` in `SessionConfig` means. Leave the argument out to keep the stored
  value.
- `call_limits` is a `CallLimits` or a dict with `max_telephony_cost_usd`, a
  number above 0; see [Call limits](http-api.md#call-limits). Any other shape
  raises `ValueError` before any request is sent. `call_limits=None` is sent
  and removes the limits; leave the argument out to keep them.
- Both `AsyncPineAI` and `PineAI` support these settings. Errors are raised as
  `SessionError`. When unsure whether a change was saved, call `get_config()`.

```python
session = await client.sessions.create()
await client.sessions.update_config(session["id"], caller_id="platform")
config = await client.sessions.update_config(
    session["id"], ai_disclosure="on_request",
)
await client.sessions.send_message(session["id"], "Call the clinic to book a visit")
```

Limit the telephony cost of each call, then remove the limit:

```python
await client.sessions.update_config(session["id"], call_limits={"max_telephony_cost_usd": 2})
await client.sessions.update_config(session["id"], call_limits=None)
```

### Call recording

What recording does, its rules and errors are in
[Call recording](http-api.md#call-recording).

| Method | Returns |
|---|---|
| `platform.encryption_keys.create(*, name, public_key)` | `EncryptionKey` |
| `platform.encryption_keys.list()` | `EncryptionKeyList` |
| `platform.encryption_keys.get(key_id)` | `EncryptionKey` |
| `platform.encryption_keys.delete(key_id)` | `None` |
| `phone_calls.list(*, session_id=None, started_after=None, started_before=None, cursor=None, limit=None)` | `PhoneCallPage` |
| `phone_calls.get(call_id)` | `PhoneCall` |
| `phone_calls.delete(call_id)` | `None` |

- `encryption_keys` acts as the partner; `phone_calls` acts as the managed
  user, with the client built with `api_key` and `user_id`.
- `update_config()` checks the shape of `call_artifacts` before any request:
  `files` and `variants` are non-empty lists of known values, no unknown
  member is set, also on a `CallArtifacts`, and `key_id` is a decimal ID.
  The server decides the rest, such as `"unredacted"` without encryption.
- `encryption_keys.create()` refuses a `public_key` that holds a private key
  before sending it.
- The SDK does not download or decrypt files.
  [examples/decrypt_call_file.py](../examples/decrypt_call_file.py) does both;
  see [Decrypt a file](http-api.md#decrypt-a-file).
- `PhoneCallFile` leaves `url` and `content` out of its `repr`, so that
  logging a call does not log a signed URL or a transcript. They are still
  attributes, and `model_dump()` has them.
- `started_after` and `started_before` are timezone-aware datetimes, sent in
  UTC. `limit` is 1-100.
- Statuses, errors and end reasons are plain strings, so a value added by the
  server still parses. A transcript's `content` is a dict.
- Errors of `encryption_keys` raise `PlatformError`; errors of
  `update_config()` and `phone_calls` raise `SessionError`. Both carry the
  server's `code`, such as `encryption_required` or `phone_call_not_found`.

Record redacted calls without encryption:

```python
user = PineAI(api_key=API_KEY, user_id=managed_user.id)
user.sessions.update_config(
    session_id,
    recording_disclosure="proactive",
    call_artifacts={"files": ["audio", "transcript"], "variants": ["redacted"]},
)
```

Record both variants, encrypted with your key:

```python
from pathlib import Path

key = partner.platform.encryption_keys.create(
    name="production", public_key=Path("public.pem").read_text(),
)
user.sessions.update_config(
    session_id,
    recording_disclosure="proactive",
    call_artifacts={
        "files": ["audio", "transcript"],
        "variants": ["redacted", "unredacted"],
        "encryption": {"key_id": key.id},
    },
)
```

Stop recording, and the notice with it:

```python
user.sessions.update_config(session_id, call_artifacts=None, recording_disclosure="disabled")
```

Read the calls:

```python
page = user.phone_calls.list(session_id=session_id)
for item in page.items:
    call = user.phone_calls.get(item.call_id)
    if call.artifacts and call.artifacts.redacted:
        audio = call.artifacts.redacted.audio
        print(call.end_reason, audio.status if audio else None)
```

Both `phone_calls.list()` and `phone_calls.get()` return calls with an
optional `end_reason_details` attribute. When present, it holds a
`PhoneCallEndReasonDetails` object whose `cause` is a string. You can
inspect failed dials directly on the page without fetching each call.

```python
for call in page.items:
    if call.end_reason == "dial_failed":
        details = call.end_reason_details
        print(call.call_id, details.cause if details else "unknown")
```

See [call history](http-api.md#read-the-calls) for the list of known causes and
the `dial_busy` and `dial_no_answer` values on older calls.

### Quotas, balance and usage

A partner client reads its own limits, what it owes, and the credits its
managed users used. Each method sends one request and returns one figure or
one page. What each figure means, the range and page rules, the rate limit
and the errors are described in
[Quotas, balance and usage](http-api.md#quotas-balance-and-usage).

| Method | Returns |
|---|---|
| `platform.quotas.get()` | `Quotas` |
| `platform.billing.get_balance()` | `CreditBalance` |
| `platform.billing.list_balance_transactions(*, starting_at=None, ending_before=None, cursor=None, limit=None)` | `BalanceTransactionsPage` |
| `platform.usage.get(*, starting_at, ending_before)` | `CreditUsage` |
| `platform.usage.list_sessions(*, starting_at, ending_before, external_id=None, cursor=None, limit=None)` | `SessionUsagePage` |
| `platform.usage.list_session_charges(session_id, *, starting_at=None, ending_before=None, cursor=None, limit=None)` | `SessionChargesPage` |

`PineAI` has the same methods. They need a client built with `api_key`; with
`user_id` too, they still act as the partner and send no
`Pine-Managed-User-Id`.

```python
quotas = await partner_client.platform.quotas.get()
print(quotas.monthly_credits.used, "of", quotas.monthly_credits.limit)
```

#### Arguments

- `starting_at` and `ending_before` are timezone-aware `datetime` values,
  sent in UTC. `usage.get()` and `usage.list_sessions()` need both; the other
  methods take both or neither.
- `cursor`, `limit` and `external_id` are not sent when `None`, so the server
  default applies.
- A naive `datetime`, a string time, only one end of a range, a `limit`
  outside 1 to 100, an empty `cursor`, an invalid `external_id` or an invalid
  `session_id` raises `ValueError` before any request is sent. The server
  checks the span and the order of the range.

To read every page, pass `next_cursor` back as `cursor` with the same other
arguments until it is `None`:

```python
from datetime import datetime, timezone
from decimal import Decimal

november = {
    "starting_at": datetime(2026, 11, 1, tzinfo=timezone.utc),
    "ending_before": datetime(2026, 12, 1, tzinfo=timezone.utc),
}
cursor = None
while True:
    page = await partner_client.platform.usage.list_sessions(**november, cursor=cursor, limit=100)
    for row in page.sessions:
        print(row.managed_user.external_id, row.session_id, Decimal(row.credits_used))
    if page.next_cursor is None:
        break
    cursor = page.next_cursor
```

#### Models

The models keep the server's values: credit amounts and times are `str`, as
sent. Use `decimal.Decimal` for credit arithmetic.

| Model | Members |
|---|---|
| [`Quotas`](http-api.md#quotas) | `managed_users: CountQuota`, `running_sessions: CountQuota`, `monthly_credits: MonthlyCreditsQuota` |
| `CountQuota` | `used: int`, `limit: int` |
| `MonthlyCreditsQuota` | `used: str`, `limit: str`, `period_start: str`, `period_end: str` |
| [`CreditBalance`](http-api.md#balance) | `credits_used: str`, `credits_granted: str`, `credits_paid: str`, `credits_outstanding: str` |
| [`BalanceTransactionsPage`](http-api.md#balance-transactions) | `balance_transactions: list[BalanceTransaction]`, `next_cursor: str \| None` |
| `BalanceTransaction` | `id: str`, `type: str`, `credits: str`, `description: str \| None`, `payment: BalanceTransactionPayment \| None`, `reversed_transaction_id: str \| None`, `created_at: str` |
| `BalanceTransactionPayment` | `amount: str`, `currency: str`, `reference: str \| None`, `paid_at: str` |
| [`CreditUsage`](http-api.md#usage) | `starting_at: str`, `ending_before: str`, `credits_used: str` |
| [`SessionUsagePage`](http-api.md#usage-per-session) | `sessions: list[SessionUsage]`, `next_cursor: str \| None` |
| `SessionUsage` | `session_id: str \| None`, `managed_user: ManagedUserReference`, `credits_used: str`, `first_charged_at: str`, `last_charged_at: str` |
| `ManagedUserReference` | `id: str`, `external_id: str` |
| [`SessionChargesPage`](http-api.md#charges-of-a-session) | `charges: list[SessionCharge]`, `next_cursor: str \| None` |
| `SessionCharge` | `id: str`, `credits: str`, `group_id: str \| None`, `charged_at: str` |

#### Reporting errors

A failure raises `PlatformError` with the status and code listed in
[docs/http-api.md](http-api.md#errors), including 429 `too_many_requests`;
the SDK does not retry. A response that does not match the model raises
`PlatformError` with code `invalid_response`.

### Helpers for partners

| Name | Use |
|---|---|
| `validate_user_id(value)` | Checks the form of a managed user's `id`. |
| `validate_external_id(value)` | Checks the form of an `external_id`. |
| `API_KEY_PREFIXES` | The prefixes that a valid key starts with. |
| `MANAGED_USER_HEADER` | `"Pine-Managed-User-Id"` |

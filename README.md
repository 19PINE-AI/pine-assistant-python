# pine-assistant

[![PyPI version](https://img.shields.io/pypi/v/pine-assistant)](https://pypi.org/project/pine-assistant/)
[![Python versions](https://img.shields.io/pypi/pyversions/pine-assistant)](https://pypi.org/project/pine-assistant/)
[![license](https://img.shields.io/pypi/l/pine-assistant)](./LICENSE)

Pine AI SDK for Python. Let Pine AI handle your digital chores.

You tell Pine what you need, and its agent talks with you, then does the task
for you: for example, it calls a business or sends an email. You can use this
SDK in two ways:

- **Personal use.** Sign in with the email of your Pine account. The SDK acts
  for you.
- **Partner use.** A *partner* is a business that builds on Pine through the
  Platform API. It holds a Platform API key and acts for its own end users,
  each a *managed user*. See [Platform API for partners](#platform-api-for-partners).

## Use Pine through MCP (recommended)

Pine is usually used by an agent, agent to agent, so we recommend integrating
through MCP rather than hard-coding an integration.

The MCP server is `https://mcp.pine.im/mcp`. To install and connect, see
[pine.im/features/mcp](https://pine.im/features/mcp).

Partners connect to the hosted MCP server with the Platform API key and the
`Pine-Managed-User-Id` header; see
[Platform API agents over MCP](https://github.com/19PINE-AI/pine-mcp-server/blob/main/docs/platform-api-agents.md).

## Install

```bash
pip install pine-assistant          # SDK only
pip install pine-assistant[cli]     # SDK + CLI
```

## Quick Start (Async)

Get `access_token` and `user_id` by signing in; see
[Sign in](https://github.com/19PINE-AI/pine-assistant-python/blob/main/docs/sdk-api.md#sign-in).

```python
from pine_assistant import AsyncPineAI

client = AsyncPineAI(access_token="...", user_id="...")
async with client:
    await client.connect()

    session = await client.sessions.create()
    await client.join_session(session["id"])
    await client.rebuild(session["id"])          # load the session's messages

    async for event in client.chat(session["id"], "Negotiate my Comcast bill",
                                   turn_timeout=120):
        print(event.type, event.data)
```

## Quick Start (Sync REST)

`PineAI` is a synchronous REST client. It returns values directly for auth and
session resources; use `AsyncPineAI` for Socket.IO and streaming.

```python
from pine_assistant import PineAI

with PineAI(access_token="...") as client:
    print(client.auth.me().user_id)
    for session in client.sessions.list(limit=20).sessions:
        print(session.id, session.title)
```

## Quick Start (CLI)

```bash
pine auth login                          # Email verification
pine chat                                # Interactive REPL
pine send "Negotiate my Comcast bill"    # One-shot message
pine sessions list                       # List sessions
pine task start <session-id>             # Start task
```

## Usage

### Follow a task

`chat()` yields until the agent has spoken and then gone quiet — two seconds of
silence following text, a form, or a document. A turn also ends when
`session:state` settles. Pass `turn_timeout` to bound a turn in wall-clock
seconds; without it a turn is waited on indefinitely.

A task outlives the turn that started it: an outbound call reports through
`session:tool_status` minutes after `chat()` has returned, which `subscribe()`
is for.

```python
async for event in client.chat(session_id, "...", turn_timeout=120):
    print(event.type, event.data)

async for event in client.subscribe(session_id):
    print(event.type, event.data)
```

Details: [When a turn ends](https://github.com/19PINE-AI/pine-assistant-python/blob/main/docs/sdk-api.md#when-a-turn-ends).

### Respond to the agent

Respond only to what asks you something: `session:form_to_user`, a direct
question, and the task lifecycle. Replying to an acknowledgement starts a loop
in which each side answers the other's filler.

When the agent needs information, it sends a `session:form_to_user` form. Pass
one answer per field `name` to `submit_form_response()`, on a connected client.
Answer only a form whose `form.is_submitted` is `false`.

```python
from pine_assistant.models import FormToUserData

if event.type == "session:form_to_user":
    form = FormToUserData.model_validate(event.data).form
    answers = {field.name: ... for field in form.fields}
    receipt = await client.submit_form_response(session_id, event.message_id, answers)
```

Details: [What to respond to](https://github.com/19PINE-AI/pine-assistant-python/blob/main/docs/socketio.md#what-to-respond-to) and
[Answer a form](https://github.com/19PINE-AI/pine-assistant-python/blob/main/docs/sdk-api.md#answer-a-form).

### REST without real time

Use `sessions.send_message()` when an application needs the REST write
acknowledgement without joining Socket.IO. `received` means the message was
persisted, `delivered` means it was handed to the agent, and `delivery_failed`
means that handoff failed. None of these statuses means that a task has
finished. Read the replies with `sessions.history()` and the outcomes with
`sessions.outcomes()`. `sessions.end_task()` requests a user-ended task.

```python
status = await client.sessions.send_message("123", "Continue the task")
if status.status == "delivered":
    print(status.message_id, status.revision)

page = await client.sessions.history("123")
outcomes = await client.sessions.outcomes("123")
for outcome in outcomes.items:
    print(outcome.outcome_id, outcome.outcome_narrative)
```

Details: [Sessions over REST](https://github.com/19PINE-AI/pine-assistant-python/blob/main/docs/sdk-api.md#sessions-over-rest).

### Continue a session and recover

State is rebuilt, never resumed. `join_session()` always joins from scratch,
and `rebuild()` pages through history until the cursor is exhausted. Rebuild
on every join, on every reconnect, and whenever a session you are tracking has
been silent for a while.

```python
await client.join_session(existing_session_id)
messages = await client.rebuild(existing_session_id)
remove = client.on_reconnect(lambda: asyncio.create_task(reload(existing_session_id)))
async for event in client.chat(existing_session_id, "What is the status?"):
    ...
```

Details: [Continuing an existing session](https://github.com/19PINE-AI/pine-assistant-python/blob/main/docs/sdk-api.md#continuing-an-existing-session)
and [Recovery](https://github.com/19PINE-AI/pine-assistant-python/blob/main/docs/sdk-api.md#recovery).

### When a session cannot proceed

Several `session:state` values say that nothing further will arrive until
something changes outside the session:

- `credits_exhausted`: waiting on the account, not on the agent.
- `task_paused`: the task was stopped, or, for a managed user, a limit of the
  partner was reached. It waits for `sessions.start_task()`.
- `task_finished` and `task_cancelled`: the task is over.

`session:restriction` is an account restriction — the task will not complete.
`session:error` is the only channel for server-reported failures. An expired
session is read from the `is_stale` field on the session object.

Details: [When a session cannot proceed](https://github.com/19PINE-AI/pine-assistant-python/blob/main/docs/socketio.md#when-a-session-cannot-proceed).

### Errors

Every error from the server is a `PineAIError` with `code` and `status_code`,
so catch `PineAIError`. Some methods raise a subclass: `PlatformError` from
`platform.*`, `AuthError` from `auth.*`, and `SessionError` from
`sessions.list`, `get`, `get_config`, `update_config`, `send_message`,
`history`, `outcomes` and `end_task`. `connect()` raises `ConnectionError`.

The SDK never retries a write, such as a sent message, `end_task()` or a form
submission: after a timeout or server error, query the session and its history
before deciding whether to retry, because the state may already have changed.

```python
from pine_assistant import PineAIError

try:
    session = await client.sessions.get("123")
except PineAIError as exc:
    print(exc.status_code, exc.code)
```

Details: [Errors](https://github.com/19PINE-AI/pine-assistant-python/blob/main/docs/sdk-api.md#errors).

### Attachments

```python
attachments = await client.sessions.upload_attachment("bill.pdf")
```

Details: [Sessions over REST](https://github.com/19PINE-AI/pine-assistant-python/blob/main/docs/sdk-api.md#sessions-over-rest).

## Platform API for partners

Platform API support starts in the 0.5.0 pre-releases:

```bash
pip install --pre pine-assistant
```

Methods listed under Unreleased in the
[CHANGELOG](https://github.com/19PINE-AI/pine-assistant-python/blob/main/CHANGELOG.md) need the next release.

A partner holds a secret key. To get one, see
[Get a key](https://github.com/19PINE-AI/pine-assistant-python/blob/main/docs/http-api.md#get-a-key). Create each end user once as a
managed user, named by your own `external_id`, and store the returned `id`,
its Pine user ID. Then pass the key and that `id` to act for the user.

```python
import os
from datetime import datetime, timezone

from pine_assistant import AsyncPineAI

api_key = os.environ["PINE_API_KEY"]

async with AsyncPineAI(api_key=api_key) as partner_client:
    user = await partner_client.platform.managed_users.create(
        "usr_01J9Z3K8QF", email="ada@example.com", name="Ada Lovelace",
    )
# Save user.id with your own user record.

async with AsyncPineAI(api_key=api_key, user_id=user.id) as client:
    session = await client.sessions.create()
    await client.sessions.send_message(
        session["id"], "Call my dentist to move Tuesday's appointment",
    )

async with AsyncPineAI(api_key=api_key) as partner_client:
    quotas = await partner_client.platform.quotas.get()
    print(quotas.monthly_credits.used, "of", quotas.monthly_credits.limit)
    usage = await partner_client.platform.usage.get(
        starting_at=datetime(2026, 11, 1, tzinfo=timezone.utc),
        ending_before=datetime(2026, 12, 1, tzinfo=timezone.utc),
    )
    print(usage.credits_used)
```

Everything for personal use applies to a managed user too, except signing in
(a partner uses its key), the CLI, and the routes in
[What a managed user cannot do](https://github.com/19PINE-AI/pine-assistant-python/blob/main/docs/http-api.md#what-a-managed-user-cannot-do).

Read next:

- The partner flow, limits, and credit reporting:
  [HTTP API: Platform API](https://github.com/19PINE-AI/pine-assistant-python/blob/main/docs/http-api.md#platform-api-partners).
- The Python methods for partners:
  [Python SDK: Platform API](https://github.com/19PINE-AI/pine-assistant-python/blob/main/docs/sdk-api.md#platform-api-partners).

## Documentation

| Document | What it is |
|---|---|
| [docs/sdk-api.md](https://github.com/19PINE-AI/pine-assistant-python/blob/main/docs/sdk-api.md) | Python reference |
| [docs/http-api.md](https://github.com/19PINE-AI/pine-assistant-python/blob/main/docs/http-api.md) | HTTP reference, including the Platform API |
| [docs/socketio.md](https://github.com/19PINE-AI/pine-assistant-python/blob/main/docs/socketio.md) | Real-time events |
| [skills/pine/SKILL.md](https://github.com/19PINE-AI/pine-assistant-python/blob/main/skills/pine/SKILL.md) | Pine skill for agents |
| [pine-mcp-server](https://github.com/19PINE-AI/pine-mcp-server) | MCP |

## License

MIT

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
  each a *managed user*. Everything for personal use applies to a managed
  user too, except signing in (a partner uses its key), the CLI, and the
  routes in [What a managed user cannot do](https://github.com/19PINE-AI/pine-assistant-python/blob/main/docs/http-api.md#what-a-managed-user-cannot-do).
  See [Platform API for partners](#platform-api-for-partners).

## Install

```bash
pip install pine-assistant          # SDK only
pip install pine-assistant[cli]     # SDK + CLI
```

## Where to go

| You use | Personal use | Partner |
|---|---|---|
| An MCP client, such as an AI app | [Pine MCP server](https://github.com/19PINE-AI/pine-mcp-server) | [Platform API agents over MCP](https://github.com/19PINE-AI/pine-mcp-server/blob/main/docs/platform-api-agents.md) |
| Your own agent, or a language other than Python | [Pine skill](https://github.com/19PINE-AI/pine-assistant-python/blob/main/skills/pine/SKILL.md); in Instinct, [Set up Pine in Instinct](https://github.com/19PINE-AI/pine-assistant-python/blob/main/install/instinct.md) | [HTTP API: Platform API](https://github.com/19PINE-AI/pine-assistant-python/blob/main/docs/http-api.md#platform-api-partners) |
| Python | [Python SDK](https://github.com/19PINE-AI/pine-assistant-python/blob/main/docs/sdk-api.md) | [Python SDK: Platform API](https://github.com/19PINE-AI/pine-assistant-python/blob/main/docs/sdk-api.md#platform-api-partners) |
| Raw HTTP and Socket.IO | [HTTP API](https://github.com/19PINE-AI/pine-assistant-python/blob/main/docs/http-api.md) and [Socket.IO](https://github.com/19PINE-AI/pine-assistant-python/blob/main/docs/socketio.md) | [HTTP API: Platform API](https://github.com/19PINE-AI/pine-assistant-python/blob/main/docs/http-api.md#platform-api-partners) |

The Pine skill connects with a user token. It prefers Socket.IO when available
and uses REST in HTTP-only environments; Python is not required.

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

## Platform API for partners

Platform API support starts in the 0.5.0 pre-releases:

```bash
pip install --pre pine-assistant
```

Methods listed under Unreleased in the
[CHANGELOG](https://github.com/19PINE-AI/pine-assistant-python/blob/main/CHANGELOG.md) need the next release.

A partner holds a secret key. To get one, see
[Get a key](https://github.com/19PINE-AI/pine-assistant-python/blob/main/docs/http-api.md#get-a-key).

Create each end user once as a managed user, named by your own `external_id`,
and store the returned `id`, its Pine user ID. Then pass the key and that `id`
to act for the user.

```python
import os

from pine_assistant import AsyncPineAI

api_key = os.environ["PINE_API_KEY"]

async with AsyncPineAI(api_key=api_key) as partner_client:
    user = await partner_client.platform.managed_users.create(
        "usr_01J9Z3K8QF", email="ada@example.com", name="Ada Lovelace",
    )
# Save user.id with your own user record.

async with AsyncPineAI(api_key=api_key, user_id=user.id) as client:
    await client.connect()

    session = await client.sessions.create()
    await client.join_session(session["id"])
    await client.rebuild(session["id"])          # load the session's messages

    message = "Call my dentist to move Tuesday's appointment"
    async for event in client.chat(session["id"], message):
        print(event.type, event.data)
```

Read next:

- The partner flow, what a managed user cannot do, limits, and credit
  reporting: [HTTP API: Platform API](https://github.com/19PINE-AI/pine-assistant-python/blob/main/docs/http-api.md#platform-api-partners).
- The Python methods for partners: [Python SDK: Platform API](https://github.com/19PINE-AI/pine-assistant-python/blob/main/docs/sdk-api.md#platform-api-partners).

## License

MIT

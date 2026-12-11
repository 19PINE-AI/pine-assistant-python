# Socket.IO

This page is a guide to Socket.IO for everyone: a Pine user who signs in with
email, and a partner acting for one of its managed users. The contract is the
[client AsyncAPI](https://www.19pine.ai/api/docs/client.asyncapi.json); this
page is not a contract.

This page covers only part of the Socket.IO protocol. While you use Socket.IO,
the server can also send events that this page does not describe.

## Connect

- URL: `wss://www.19pine.ai`, path `/api/v2/socket.io/`, WebSocket transport.
- Handshake `auth`:
  - A Pine user: `{"token": "<access_token>"}`, the token from
    [Sign in](http-api.md#sign-in), without the `Bearer` prefix.
  - A partner: `{"token": "<key>", "managed_user_id": "<id>"}`.
    `managed_user_id` is the managed user's `id` and must be a JSON string.
- When the connection is ready, the server sends `ready`. Send nothing before
  it.
- If the server refuses the handshake, it closes the connection. It sends no
  `connect_error` and no error code, and it never sends `ready`.

For a partner, the server checks the key and the user again while the
connection is open. It closes the connection if the partner is suspended, the
key is revoked, or the user is banned or archived. A partner's connections
and events count against its limits; see
[Limits and production](http-api.md#limits-and-production).

## Envelope

Every event that the client sends is one envelope:

```json
{
  "metadata": {
    "event_id": "<uuid>",
    "request_id": "<uuid>",
    "timestamp": "<ISO 8601>",
    "source": {"role": "user", "user_id": "<id>", "device_id": "<your device id>"}
  },
  "type": "<event name>",
  "payload": {"session_id": "<session id>", "message_id": null, "type": "<event name>", "data": {}}
}
```

`metadata.source.user_id` must be the user ID of the signed-in user, or the
managed user's `id`. Otherwise the server replies with `session:error` and does
not process the event.

## Events

| Event | Direction | `payload.data` | Use |
|---|---|---|---|
| `session:join` | client → server | `{"since_revision": "<revision>"}` | Join a session. Do this before the other events. Use `"0"` if you have nothing stored. |
| `session:leave` | client → server | `null` | Leave a session. |
| `session:history` | both | request: `{"max_messages", "max_bytes", "order", "from_message_id"}` | Read stored messages. The reply has `messages` and `next_message_id`. |
| `session:messages_since` | both | request: `{"since_revision", "limit"}` | Read the changes after a revision. See [Handle a disconnect](#handle-a-disconnect). |
| `session:message` | client → server | `{"content": "...", "attachments": [], "client_now_date": "2026-10-21T09:00:00-04:00"}` | Send a message. `client_now_date` is optional: the user's local time with its UTC offset. See [The user's time](http-api.md#the-users-time). |
| `session:message_status` | server → client | `{"status", "message_id", "request_id"}` | Report the state of a message: `received`, `delivered` or a failure. |
| `session:form_to_user` | server → client | `{"form": ...}` | The agent asks the user to fill in a form. |
| `session:form_to_user` | client → server | `{"content": {...}}` | Reply to a form. Set `payload.message_id` and `metadata.request_id` to the values of the form. |

The server also sends other events, such as agent text and session state. See
[The supported surface](#the-supported-surface).

## The supported surface

The supported surface is the part of the protocol whose event names,
payloads, and semantics change compatibly or with notice. The Python SDK
models these events.

**Connection and session**

| Event | What it is for |
|---|---|
| `ready` | Authentication succeeded and the connection is usable. Nothing is sent before it |
| `session:join` | Enter a session and read its current state. Sent both ways under this name |
| `session:history` | Read persisted messages. Also the only recovery mechanism in this scope |
| `session:error` | The only channel for server-reported failures |

**Conversation**

| Event | What it is for |
|---|---|
| `session:message` | Your input. Sent to the server, and returned under the same name in history |
| `session:text` | A complete agent message — the durable record |
| `session:text_part` | Streaming increments of one message, assembled by `message_id` |
| `session:rich_content` | A structured document, such as a search report. Its body is **not** repeated in `session:text`; ignore this event and the content is lost |
| `session:llm_thinking` | Reasoning and tool-call trace. Search has no event of its own — it appears here as a `tool_call` step |

**Session state**

| Event | What it is for |
|---|---|
| `session:state` | Where the task stands in its lifecycle |
| `session:message_status` | What became of a message you sent — the only way to tell a rejected or rate-limited one from one still being worked on |
| `session:update_title` | The session title, as the agent revises it |
| `session:restriction` | An account restriction. The only statement that a task will not complete |

**Interaction**

| Event | What it is for |
|---|---|
| `session:form_to_user` | Structured data collection — how a task asks for the account details it needs to act. Sent both ways under this name, and the most frequent interaction here |

**Task and result**

| Event | What it is for |
|---|---|
| `session:task_finished` | The result. `status` is, for example, `succeeded`, `failed`, `partially_succeeded` or `user_closed`, and `completion` is optional. `completion.result_title`, `result_description` and `outcome_narrative` carry the text; `completion.summary` is quantified, and `brief` is its only prose |
| `session:tool_status` | The record of one asynchronous operation. An outbound call reports here: the number, the duration, the credits, and `summary.text`. It updates in place, reusing its `message_id`, so expect several with the same one |

Payloads may gain fields at any time — tolerate fields you do not recognize.

A `tool_call` step in `session:llm_thinking` describes the same operation as the
matching `session:tool_status`. Do not show both.

A turn commonly delivers `session:text_part` alone: the composer reopens once
the agent has finished speaking, and the complete `session:text` is the durable
record, read back from history. Assemble the parts by `message_id` rather than
waiting for the complete message to arrive live.

## Other events

The server emits many more events than the supported surface. An unsupported
event may be renamed, have its payload changed, or stop being emitted, without
notice. Tolerating one is required; depending on one is not.

Some of them are questions to the user. Ignoring one leaves the conversation
suspended, and the composer stays open — show the message text and let the
user answer in ordinary conversation. Never fabricate an answer: the formats
have no representation for refusal, and an empty submission is
indistinguishable from empty answers, so the agent may act on it. Sending
nothing is safe.

## What to respond to

Pine works the way a person would: a message is acknowledged, then reasoned
about, and only then answered. Acknowledgements and `session:llm_thinking`
arrive before the real response — a form, a text answer, or a task ready to run.

Respond only to what asks you something: `session:form_to_user`, a direct
question, and the task lifecycle. Replying to an acknowledgement starts a loop
in which each side answers the other's filler.

## When a session cannot proceed

`session:state` reports where the task stands, and several of its values say
that nothing further will arrive until something changes outside the session:

- `credits_exhausted`: waiting on the account, not on the agent.
- `task_paused`: the task was stopped, or, for a managed user, a limit of the
  partner was reached. It waits for `POST /v2/sessions/{id}/start`. See [How a task runs](http-api.md#how-a-task-runs).
- `task_finished` and `task_cancelled`: the task is over.

Two more events state a stop outright:

- `session:restriction`: an account restriction — the task will not complete.
- `session:error`: the only channel for server-reported failures.

An expired session is read over REST, from the `is_stale` field on the session
object — expiry is a property of the session, not one of its states. On finding
one expired, create a new session and reference the old one in your first
message, with `referenced_sessions: [{"session_id": "<old id>"}]` in the
`session:message` data.

## Handle a disconnect

A connection can drop at any time, and it can stay open after delivery has
stopped. The server does not send again the events
that you missed while you were disconnected. After a drop:

1. Connect again and wait for `ready`.
2. Send `session:join` again for each session.
3. Load what you missed, in one of the two ways below.

### Way 1: read the history again

This way always works.

Read the stored messages with `session:history` or with
`GET /v2/sessions/{id}/messages`. Start from the newest message and read older
pages until `next_message_id` is empty. Then replace your copy of the session.

A stored message can also change or be deleted later. So read all pages, not
only the pages up to the last message that you have.

The Python SDK uses this way: `rebuild()` reads all pages, and `on_reconnect()`
tells you when to call it.

### Way 2: catch up from a revision

This way loads only the changes, but the server does not support it on every
connection. Use Way 1 when it is not available.

Each stored message has `payload.revision`, a number as a string. A message gets
a new, higher revision each time it is created, changed or deleted. Keep the
highest revision that you have stored for each session. A live event without
`revision` is not stored yet; do not use it to move your revision.

1. Join with `{"since_revision": "<your revision>"}`. Use `"0"` if you have
   nothing stored.
2. Read the join reply:
   - No `max_message_revision`: this connection does not support Way 2. Use
     Way 1.
   - `resync: true`: you have nothing stored, your revision is not valid, or
     too many messages changed. Use Way 1, then set your revision to
     `max_message_revision`.
   - `max_message_revision` equals your revision: you missed nothing.
3. Otherwise, send `session:messages_since` with
   `{"since_revision": "<your revision>", "limit": 50}`. The limit is 100 at
   most.
4. The reply has `messages`, `next_revision` and `has_more`. `messages` are in
   the order of their change, oldest first. For each message:
   - `payload.deleted` is `true`: remove the message with that `message_id`.
   - Otherwise: add the message, or replace the message with the same
     `message_id`.
5. Set your revision to `next_revision`. If `has_more` is `true`, go back to
   step 3.

The reply has the `metadata.request_id` of your request, so you can match
replies when you send more than one.

# HTTP API

This page describes the raw HTTP API of Pine. The sections before
[Platform API (partners)](#platform-api-partners) apply to everyone: a Pine
user who signs in with email, and a partner acting for one of its managed
users. That last part adds what only a partner uses. For the Python SDK, see
[docs/sdk-api.md](sdk-api.md); for Socket.IO, see [docs/socketio.md](socketio.md).

## Response format

All paths start with `https://www.19pine.ai/api`.

- Success: `{"status": "success", "data": ...}`
- Error: `{"status": "error", "error": {"code": "...", "message": "..."}}`

Use `error.code` in your code. The `message` text can change.

## Sign in

A Pine user signs in with a code sent to their email:

1. `POST /v2/auth/email/request` with `{"email": "..."}`. Keep the returned
   `request_token`. The code expires after 10 minutes. Email and IP rate
   limits apply: do not send the request again automatically after a failure.
2. `POST /v2/auth/email/verify` with `{"email": "...", "code": "...", "request_token": "..."}`.
   If no account has this email, Pine creates one. Store the returned
   `access_token` securely. `id` is the user ID.
3. Send `Authorization: Bearer <access_token>` on each request.
   `GET /v2/auth/me` returns `{"user_id": "<id>"}`.

A partner does not sign in. It sends its key and the managed user's ID; see
[Act for a managed user](#act-for-a-managed-user).

## Session routes

These routes take `Authorization: Bearer <access_token>`, or a partner's two
headers from [Act for a managed user](#act-for-a-managed-user).

| Request | What it does | SDK |
|---|---|---|
| `GET /v2/auth/me` | Returns `{"user_id": "<id>"}`. | `auth.me()` |
| `POST /v2/sessions` | Creates a session. | `sessions.create()` |
| `GET /v2/sessions` | Lists the user's sessions. | `sessions.list()` |
| `GET /v2/sessions/{id}` | Returns one session. | `sessions.get()` |
| `POST /v2/sessions/{id}/messages` | Sends a message. Body: `{"content": "...", "client_now_date": "..."}`; `client_now_date` is optional, see [The user's time](#the-users-time). | `sessions.send_message()` |
| `GET /v2/sessions/{id}/messages` | Reads the stored messages, newest first. | `sessions.history()` |
| `POST /v2/sessions/{id}/start` | Starts a prepared or paused task, or continues a stopped session. See [Stop and continue](#stop-and-continue). | `sessions.start_task()` |
| `POST /v2/sessions/{id}/stop` | Stops the agent. See [Stop and continue](#stop-and-continue). | `sessions.stop_task()` |
| `POST /v2/sessions/{id}/close` | Closes the session as finished by the user. This is not a completion. Only a session whose `can_close_session` is `true` can be closed. | `sessions.end_task()` |
| `GET /v2/sessions/{id}/outcomes` | Lists the session's outcomes. | `sessions.outcomes()` |

The session settings, `GET` and `PUT /v2/sessions/{id}/config`, are in
[Session settings](#session-settings).

Stop and start can also return:

| Status | Code | Cause |
|---|---|---|
| 400 | `session_state_not_allowed` | Stop: the session is finished or cancelled. |
| 400 | `session_not_in_ready_state` | Start: there is nothing to start or continue. |
| 402 | `credits_insufficient` | Start: the user's credit balance is not positive. A managed user gets 402 `platform_spend_limit_reached` instead; see [Limits and production](#limits-and-production). |
| 409 | `session_user_closed` | Start: the session was closed by the user (`POST /v2/sessions/{id}/close`). |
| 429 | `too_many_requests` | Stop or start: the session is busy with another change. Send the request again. |

For a managed user, routes that make the agent work can also return the
errors in [Limits and production](#limits-and-production).

`GET /v2/sessions/{id}/messages` takes two optional query values: `limit`
(1-100, default 30) and `before_message_id`. Each message has `message_id`,
`type`, `version`, `data` (a JSON string) and `created_at`. To read older
messages, send the returned `next_message_id` as `before_message_id`. An empty
`next_message_id` means there are no older messages.
A reply appears in this list only after the agent finishes it. This can take
a minute or more. Socket.IO shows the reply at once. If the `state` changed
but the reply is missing, read again later.

## How a task runs

1. Create a session and send the user's request as a message.
2. The agent talks with the user to get the information that it needs.
3. The agent prepares the task. The task then starts on its own.
4. The agent does the task. It can ask the user more questions.
5. The task ends.

The session's `state` shows where the task is:

| `state` | Meaning |
|---|---|
| `init` | The session is new. |
| `chat` | The agent talks with the user. |
| `task_ready` | The task is prepared. It usually starts on its own. For a managed user, if the partner's running-task limit is reached, it stays here: call `start` later. |
| `task_processing` | The task runs. |
| `task_paused` | The task is paused because you stopped it, or, for a managed user, because a limit of the partner is reached. Call `start` to continue (after the limit allows it). |
| `task_finished` | The task is done. Read the result as described in [Where the result is](#where-the-result-is). |
| `task_cancelled` | The task was cancelled. |
| `credits_exhausted` | The agent is suspended for credits. The session is shown in this state instead of the state it is stored in; `stop` acts on the stored state, usually `chat`. |

## Stop and continue

`POST /v2/sessions/{id}/stop` stops the agent:

| `state` when you stop | What happens |
|---|---|
| `chat` | The agent starts no new action, and the task does not start on its own. A reply or action already in progress finishes. The `state` stays `chat`. |
| `task_ready` | The task does not start on its own. |
| `task_processing` | The task pauses (`task_paused`). The agent starts no new action. A phone call that is not dialed yet is not dialed, and a call in progress is hung up. |
| `init`, `task_paused`, or already stopped | Nothing changes. The answer is 200. |

To continue, call `POST /v2/sessions/{id}/start`. A message sent while the
session is stopped is saved but does not continue it. You can send the user's
message before or after `start`; before is better, because the agent then reads
the message before it goes on. If you start first, the agent may continue the
stopped step (for example, place the call) before the message arrives.

## Talk with the agent

We recommend Socket.IO ([docs/socketio.md](socketio.md)) to talk with the
agent. You get its replies, its questions and each change of `state` as they
happen.

Over HTTP only, send messages with `POST /v2/sessions/{id}/messages`. Read the
replies and the `state` with `GET /v2/sessions/{id}/messages` and
`GET /v2/sessions/{id}`.

## The user's time

The agent must know the user's time zone to understand words such as
"tomorrow at 9 am". Send the user's current local time, with its UTC offset,
as `client_now_date` with each message. The Pine app does the same.

- The value is an RFC 3339 time with an offset, for example
  `2026-10-21T09:00:00-04:00`. Pine uses only the offset.
- A value without an offset is ignored.
- If a session never got `client_now_date`, the agent uses UTC. After one
  message with it, the agent keeps that offset until a message brings a new
  one.
- On Socket.IO, put the same field in the `session:message` data.

## Before an account is used

Two conditions have no remedy once a session is running:

- **Metered billing.** The account must be billed against a credit balance. On
  the alternative path a session halts at a payment step that a client of this
  API cannot answer.
- **Phone verification.** A Pine user account must verify its phone at
  provisioning time. It has no in-session remedy and no in-session signal. A
  managed user needs no verification: its phone is the one the partner gives.
  Without a phone, the agent still places calls, from a number of the
  platform's pool.

## Where the result is

The session's `state` tells you that a task ended: `task_finished` or
`task_cancelled`. An empty page of messages, or an event that you do not know,
does not mean that the task ended. Read the result from these places:

| Where | What it is for |
|---|---|
| The `session:task_finished` message, live on Socket.IO or in the stored messages | The task's conclusion. See [The supported surface](socketio.md#the-supported-surface). |
| `GET /v2/sessions/{id}/outcomes` | The session's stored outcomes (`session:outcome_updated` messages), newest first. They stay readable after the session is finished or closed. An empty list is not an error. |
| `session:tool_status` messages | One operation each, such as a phone call. See [The supported surface](socketio.md#the-supported-surface). |
| The agent's text messages | The conversation with the user. Use `state`, not the last message, to know that a task ended. |

The credits in a completion summary or a tool status are figures for display.
For a managed user, the record of credit use is
[Quotas, balance and usage](#quotas-balance-and-usage).

## Platform API (partners)

A *partner* is a business that builds on Pine through the Platform API. Each
end user of its product is a *managed user*, and the partner acts for it with
its key. Everything before this part applies to a managed user too, except
signing in (a partner uses its key), the `pine` CLI of the Python SDK, and the
routes in [What a managed user cannot do](#what-a-managed-user-cannot-do). The
steps:

1. [Get a key](#get-a-key).
2. [Create a managed user](#create-a-managed-user) for each end user, and store
   its `id`.
3. [Act for the managed user](#act-for-a-managed-user) with the key and that
   `id`.
4. Create a session. If you need them, set `caller_id`, `ai_disclosure`,
   `recording_disclosure`, `call_artifacts` and `call_limits` before the first message; see
   [Session settings](#session-settings) and [Call recording](#call-recording). Then send the user's request. The
   task then starts on its own; see [How a task runs](#how-a-task-runs).
5. Follow the task on Socket.IO or over HTTP; see
   [Talk with the agent](#talk-with-the-agent) and
   [Where the result is](#where-the-result-is).
6. Check your limits and costs; see
   [Limits and production](#limits-and-production) and
   [Quotas, balance and usage](#quotas-balance-and-usage).

### Get a key

To get a Platform API secret key, contact support@19pine.ai.

Keep the key on your servers: read it from an environment variable or secret
store. Do not put it in browser, mobile or other client-side code, in prompts,
or in logs.

A key's prefix tells where it works: a `pine_sk_live_` key works only against
production, and a `pine_sk_test_` key only against non-production
environments. A key used against another environment returns 401
`unauthorized`.

Send a key only over HTTPS. A key that was ever sent over plain HTTP is
exposed, even if the request seemed to succeed: ask Pine to revoke it and
issue a new one.

### Managed users

All managed users of one partner use that partner's credits. A partner can
limit the total credits that its managed users use.

Each end user of your product is a *managed user*. You name the user with your
own `external_id` when you create it. Pine gives it a Pine user ID, `id`. Store
`id` in your own user table: you need it for every request that acts for the
user.

The `/platform/v1` routes take only `Authorization: Bearer <key>`. Their
request bodies are limited to 4 KiB.

#### Create a managed user

`POST /platform/v1/managed-users` with `Authorization: Bearer <key>`.

| Field | Required | Rule |
|---|---|---|
| `external_id` | yes | 1-128 letters, digits, `.`, `_`, `:`, `|`, `-`; must not start with `.`; no personal data |
| `email` | no | email address; omit it or send `""` for a user without an email |
| `name` | yes | 1-100 characters |
| `phone` | no | E.164, for example `+14155550100`; a number you have verified |
| `assistant` | no | `{"identity_id": "...", "name": "..."}`; see [Assistant identity](#assistant-identity) |

No value may be `null`: omit a field instead. Unknown fields return 400.

> **Caution:** use only the end user's own email address and phone number, and
> verify them first. Never use an email address or phone number that does not
> belong to that user. Pine trusts these values and does tasks with them: for
> example, the agent can send email for the user. If Pine finds misuse, Pine
> can revoke the key and cancel the partner's access.

The call is idempotent per `external_id`. The first call returns 201. A
repeated call returns 200 with the stored user unchanged, even if the fields
you send are different.

The response `data` is the managed user:
`{"id", "external_id", "email", "name", "phone", "assistant", "created_at"}`.
`email` is `""` when the user has no email. A managed user without an email
cannot do email tasks.
`phone` is `null` when the user has no phone. `assistant` is
`{"identity_id", "name"}`, or `null` when the user uses Pine's default assistant.

Errors: 400 `invalid_request`, 401 `unauthorized`, 403
`platform_access_suspended`, 409 `platform_managed_user_limit_reached`, 429
`too_many_requests`.

#### Get a managed user

`GET /platform/v1/managed-users/{external_id}` with `Authorization: Bearer <key>`.
Percent-encode `external_id` in the path (for example `|` is `%7C`).

It returns the same managed user as create. A user that does not exist, or that
belongs to another partner, returns 404 `platform_managed_user_not_found`.
It can also return 429 `too_many_requests`.

#### Update a managed user

`PATCH /platform/v1/managed-users/{external_id}` with `Authorization: Bearer <key>`.

Send only the fields that you change. A field that you omit keeps its stored
value. `{}` changes nothing.

| Field | Rule |
|---|---|
| `email` | email address, or `""` to remove the email |
| `name` | 1-100 characters |
| `phone` | E.164, or `""` to remove the phone |
| `assistant` | `{"identity_id": "...", "name": "..."}`; either member can be omitted; see [Assistant identity](#assistant-identity) |

The rules for `null` and unknown fields are the same as for create.
`external_id` cannot change. The agent uses the new profile from the user's
next message. A call in progress does not change. The response is the same as
for get.

Errors: 400 `invalid_request` (nothing is changed; for example, the phone is
not E.164, the identity is unknown or not active, or a name is sent for a user
with no identity), 401 `unauthorized`, 403 `platform_access_suspended`, 404
`platform_managed_user_not_found`, 429 `too_many_requests`.

### Assistant identity

The assistant is the voice of Pine on the phone. It places calls for the
user, for example to a business, and it answers calls for the user. Each
user has one assistant. By default, it is Pine's built-in assistant.

You can choose another identity from the catalog. The identity sets the
assistant's voice and the name that it gives on calls. You can also give it
your own name.

The catalog:

`GET /v2/app/settings/assistance_identities?identities=catalog`

You can send it without any header. The response `data` is
`{"version", "identities": [{"id", "first_name", "last_name", "locale", "description", "greeting_audio_url", "status"}]}`.
Use only an identity whose `status` is `"active"`. To hear an identity, play
its `greeting_audio_url`.

| `assistant` | Result |
|---|---|
| `{"identity_id": "agt_..."}` | The assistant gets the identity and the identity's own name. On update, this also replaces a custom name: to keep it, send `name` too. |
| `{"identity_id": "agt_...", "name": "Zoe Park"}` | The assistant gets the identity and this name. |
| `{"name": "Zoe Park"}` | Update only: the current identity gets a new name. A user with no identity gets 400. |

The `name` has at most 100 characters. It can contain only letters (CJK
included) and spaces between words. One word is enough. A user created
without `assistant` uses Pine's default assistant.

### Act for a managed user

Send both headers on a `/v2` request:

```
Authorization: Bearer <key>
Pine-Managed-User-Id: <id>
```

`<id>` is the `id` from create or get, as a decimal string: 1 to
9223372036854775807, with no sign, spaces or leading zeros. Do not send
`Pine-Managed-User-Id` on `/platform/v1` requests.

| Status | Code | Cause |
|---|---|---|
| 400 | `invalid_request` | One of the two headers is missing, the header is sent more than once, or the ID is not in the form above. |
| 401 | `unauthorized` | The key is malformed, unknown, revoked, or issued for another environment. |
| 403 | `platform_access_suspended` | The partner is suspended. |
| 403 | `platform_managed_user_unavailable` | The managed user is banned or archived. |
| 403 | `platform_route_not_allowed` | The route is closed to keys. See [What a managed user cannot do](#what-a-managed-user-cannot-do). |
| 404 | `platform_managed_user_not_found` | The ID is not a managed user of this partner. |

A request with the two headers acts as that managed user, exactly like a
user's own token, except on the routes closed to keys. Pine issues no token per user. The same `id` is the user ID
in `/v2` paths (such as `/v2/users/{id}/...`), in responses and in Socket.IO
envelopes. `external_id` is used only to create and look up managed users.

Every request checks the key, the partner and the managed user, so a
suspension or a revoked key takes effect at the next request.

Other `/v2` routes accept the key and header in the same way. This page does
not describe them.

### What a managed user cannot do

These routes are closed to keys. They return 403 `platform_route_not_allowed`
before any other check:

- Login tickets: `POST /v2/auth/desktop/ticket` and `POST /v2/auth/tickets`.
- Phone verification: `POST /v2/auth/phone/request`,
  `POST /v2/auth/phone/verify` and `POST /v2/users/{id}/verify-phone`. Set the
  phone with [create](#create-a-managed-user) or
  [update](#update-a-managed-user) instead.
- Login linking: `POST /v2/auth/microsoft/link-request`,
  `POST /v2/auth/microsoft/link-verify` and `POST /v2/auth/apple/bind`.
- Push registration: `POST /v2/users/{id}/device-token`, `voip-token`,
  `apns-token`, `start-token` and `activity-token`.
- Purchases and subscriptions: `/v2/payments`, `/v2/subscriptions`,
  `/v2/commerce`, and buying or claiming credits under `/v2/credits`.
- Computer settings and saved website logins:
  `/v2/users/{id}/computer-settings` and
  `/v2/projects/{projectId}/computer-settings`, with everything under them. A
  managed user has no computer.
- Signup onboarding: `POST /v2/users/{id}/onboarding/analysis` and
  `POST /v2/users/{id}/onboarding/tasks`. A managed user has no signup.
- A phone call to the user's own phone:
  `POST /v2/sessions/{id}/call?channel=phone`.

### Session settings

A managed user can read and set these settings; other users, except Pine
test accounts, get 403 `forbidden`. Set them before you send the first message, so that
this message already uses them.

| Request | What it does | SDK |
|---|---|---|
| `GET /v2/sessions/{id}/config` | Returns session config with the effective `ai_disclosure` and `recording_disclosure` values, `call_artifacts` and `call_limits`. | `sessions.get_config()` |
| `PUT /v2/sessions/{id}/config` | Updates supplied session settings. See [Caller ID](#caller-id), [AI disclosure](#ai-disclosure), [Recording disclosure](#recording-disclosure), [Call limits](#call-limits) and [Call recording](#call-recording). | `sessions.update_config()` |

#### Caller ID

When the agent calls a third party, such as a business, the call shows a
caller ID. `caller_id` is a session setting that selects it:

| `caller_id` | The call shows |
|---|---|
| `"user"`, or not set | The user's assistant number if it has one, else the user's phone, else a number of the platform's pool. |
| `"platform"` | A number of the platform's pool. |

- Set or change it at any time. The agent uses the value for its next call. A
  call already placed, including its retries, keeps its caller ID. A change
  while the session is paused applies when the session resumes.
- `caller_id` does not change how the agent reaches the user. The agent still
  uses the user's phone for that.
- Invalid values or unsupported config keys return 400 `invalid_request`.
- 503 `session_config_push_failed` means that the value is saved, but delivery to
  the running agent was not confirmed. Send the same request again. A 500 normally
  means the change was not saved; if unsure, GET the settings or resend the same
  PUT. After a timeout, a dropped connection or a 502/504 the change may or may
  not be saved: GET the settings or send the same PUT again; sending it again is
  safe.

#### AI disclosure

The config API also accepts `ai_disclosure`, which controls whether the
assistant says it is an AI on a call:

| Value | Meaning |
|---|---|
| `"proactive"` | Introduce itself as AI. |
| `"on_request"` | Disclose that identity when asked. |
| `"disabled"` | Do not disclose it. |

For example, `PUT /v2/sessions/{id}/config` with
`{"ai_disclosure": "on_request"}` changes it. Omitted fields stay unchanged;
`null` is invalid. Changes affect subsequent calls; calls already placed keep
their settings. The same 503 and 500 behavior described above applies.

`GET` returns the effective value, including the default. Managed users default
to `"proactive"`; Pine test accounts default to `"disabled"`. The server decides
which modes a user may set: managed users cannot set `ai_disclosure="disabled"`,
and the request returns 400 `invalid_request`.

This field requires a server with session disclosure support. An older server
may silently accept it for test accounts without applying it.

#### Recording disclosure

The config API also accepts `recording_disclosure`, which sets whether the
assistant announces on a call that it is recorded. It is an announcement, not
a switch that turns recording on or off:

| Value | Meaning |
|---|---|
| `"proactive"` | Announce the recording. |
| `"disabled"` | Do not announce it. |

It defaults to `"disabled"` for all users, and either value may be set.
Omitted fields stay unchanged; `null` is invalid. A call already placed keeps
the setting it had when it was created. To record calls, it must be
`"proactive"`; see [Call recording](#call-recording).

#### Call limits

The config API also accepts `call_limits`, which limits each single call the
agent places to a third party, not the session's calls together. There is no
limit until you set one:

```json
PUT /v2/sessions/{id}/config
{"call_limits": {"max_telephony_cost_usd": 2}}
```

`max_telephony_cost_usd` is the most one call may cost in telephony charges, in
US dollars, and must be above 0. The call ends when it reaches the time the
amount pays for at the rate of the dialed number, ringing included, or after
two hours if that comes first. The rate depends on the country and the type of
number, so the same amount allows a shorter call to a more expensive
destination. Pine uses its own rate table.

- The amount covers the line to the third party only. It does not include the
  lines of people invited into the call, Pine's service fee or any other charge.
- Calls to the user are not limited.
- A call that the amount cannot pay for one second is not placed.
- In the call history, an answered call that reaches the amount has the
  `end_reason` `duration_limit_reached`. If the amount runs out while the phone
  still rings, the call counts as unanswered: `dial_failed` with the cause
  `no_answer`. Set an amount that leaves enough time for the ringing.
- The object replaces the stored one whole. Omit `call_limits` to keep it; send
  `null` to remove the limits.
- The limits apply to the calls placed from then on, and a task the agent
  proposes in the session inherits them.
- `GET` returns `call_limits` only when limits are set.

This field is for managed users and requires a server with call limits. An
older server refuses it with 400 `invalid_request`.

### Call recording

Pine can record the calls that the agent places for a managed user, and keep
the audio and the transcript for 30 days. Nothing is recorded until you turn
it on for a session.

#### Turn recording on

Send `call_artifacts` with `recording_disclosure` set to `"proactive"`:

```json
PUT /v2/sessions/{id}/config
{
  "recording_disclosure": "proactive",
  "call_artifacts": {
    "files": ["audio", "transcript"],
    "variants": ["redacted"],
    "encryption": {"key_id": "700000000000000001"}
  }
}
```

| Member | Meaning |
|---|---|
| `files` | Required. `"audio"` (MP3), `"transcript"` or both. |
| `variants` | Required. `"redacted"`: sensitive values are silent in the audio and placeholders such as `{{account_pin_001}}` in the transcript. `"unredacted"`: the call as spoken. |
| `encryption` | Optional. `key_id` names one of your [encryption keys](#encryption-keys). Pine then encrypts every file of the call, of both variants. Left out or `null`, the files are not encrypted. |

- The object replaces the stored one whole: a request without `encryption`
  turns encryption off. Omit `call_artifacts` to keep it; send `null` to stop
  recording.
- The agent records the calls it places from then on, and a task it proposes
  in the session inherits the setting. A call already placed keeps its
  setting.
- `GET` returns `call_artifacts`, with `encryption` `null` when the files are
  not encrypted.
- An unredacted file can hold card security codes, which PCI DSS does not
  allow to be kept after authorization, even encrypted.

| Status | Code | Cause |
|---|---|---|
| 400 | `call_recording_requires_disclosure` | The request would leave `call_artifacts` set while `recording_disclosure` is not `"proactive"`. |
| 400 | `encryption_required` | `"unredacted"` without `encryption`. |
| 400 | `encryption_key_not_found` | You have no key with this `key_id`, or you deleted it. |
| 403 | `feature_disabled` | Call recording is not available for integrations in this environment. |

#### Encryption keys

Register an RSA public key, then name its `id` in a session's
`call_artifacts.encryption` to encrypt every file of that session's calls.
Registering a key alone encrypts nothing. Only you hold
the private key: Pine cannot decrypt the files, nor recover them when you lose
the private key. Send only `Authorization: Bearer <key>`, as for
`/platform/v1/managed-users`.

| Request | What it does | SDK |
|---|---|---|
| `POST /platform/v1/encryption-keys` | Registers `{"name", "public_key"}`. Answers 201, or 200 with the registered key when you register the same key again. | `platform.encryption_keys.create()` |
| `GET /platform/v1/encryption-keys` | Lists your keys, newest first, without the deleted ones. | `platform.encryption_keys.list()` |
| `GET /platform/v1/encryption-keys/{key_id}` | Returns one key, a deleted one too. | `platform.encryption_keys.get()` |
| `DELETE /platform/v1/encryption-keys/{key_id}` | Deletes the key for good. Answers 204, also for a key deleted before. | `platform.encryption_keys.delete()` |

Make a key pair, and register `public.pem`; never send the private key:

```
openssl genpkey -algorithm RSA -pkeyopt rsa_keygen_bits:3072 -out private.pem
openssl pkey -in private.pem -pubout -out public.pem
```

- The key must be a PEM public key (`BEGIN PUBLIC KEY`) holding an RSA key of
  3072 or 4096 bits. You have at most 3 keys, deleted ones not counted.
- To replace a key, register the new one, set it on your sessions, then
  delete the old one.
- Deleting a key does not reach the sessions that are working: they can go on
  recording with it until their next message or config update. Before you
  delete a key, or right after when it leaked, send each session that uses it
  another key, or `call_artifacts` `null`. After that, a session that still
  names the deleted key places calls without recording them: Pine never
  falls back to files in clear.
- Keep each private key until the last call that it encrypted has passed
  `files_expire_at`.

| Status | Code | Cause |
|---|---|---|
| 400 | `invalid_encryption_public_key` | The key is not one PEM public key holding an RSA key of 3072 or 4096 bits. If you sent a private key, make a new key pair. |
| 404 | `encryption_key_not_found` | You have no key with this `key_id`. |
| 409 | `encryption_key_deleted` | The key was deleted and cannot be registered again. |
| 409 | `encryption_key_limit_reached` | You have 3 keys already. |

#### Read the calls

Read a managed user's calls as the managed user, with your key and
`Pine-Managed-User-Id`; see [Act for a managed user](#act-for-a-managed-user).

| Request | What it does | SDK |
|---|---|---|
| `GET /v2/phone-calls` | One page of calls, recorded or not, newest started first, without URLs. Filters: `session_id`, `started_after` (inclusive), `started_before` (exclusive); `limit` 1-100, default 20. Pass `next_cursor` back as `cursor` with the same filters. | `phone_calls.list()` |
| `GET /v2/phone-calls/{call_id}` | One call, with a signed `url` for each ready file and the `content` of a ready transcript that is not encrypted. | `phone_calls.get()` |
| `DELETE /v2/phone-calls/{call_id}` | Deletes the call and its files. | `phone_calls.delete()` |

`call_id` is the `operation_id` of the call's `session:tool_status` card. The
card has the statuses of the files under `artifacts`, as the call has; get
the call once no file is `pending`.

A call has its files under `artifacts`, which is absent when the call was not
recorded:

| Member | Meaning |
|---|---|
| `files_expire_at` | When the files can no longer be read. The call stays listed. |
| `urls_expire_at` | When the signed URLs of this response stop working. Get the call again for new ones. |
| `encryption` | `key_id` and `public_key_sha256` of the key that encrypted every file. Absent when the files are not encrypted. |
| `redacted`, `unredacted` | The files of each variant asked for: `audio` and `transcript`, and in `redacted`, `redaction_status`: `ok`, or `degraded` when some sensitive values may remain. |

Each file has a `status`: `pending`, `ready`, `failed` with an `error`,
`expired` once `files_expire_at` has passed, or `none` when the call was not
answered or nobody spoke. More values may be added. A ready file also has
`sha256` and `size_bytes` of the file as stored. An encrypted file has a `url`
alone, transcripts too: check the download against `sha256` before you
decrypt it, as anyone with the public key can make a file that decrypts.

Other members of a call: `direction`, `status`, `duration_seconds`,
`summary`, `counterpart_name`, `started_at`, `dialed_at`, `answered_at` and
`ended_at`. The `duration_seconds` of an outbound call includes the ringing;
the talk time is `ended_at` minus `answered_at`.

`end_reason` says why the call ended. More values may be added:

- `remote_hangup`
- `agent_hangup`
- `canceled`
- `dial_failed` (the outbound call did not connect)
- `silence_timeout`
- `duration_limit_reached`
- `error`

For an unanswered outbound call, both the list and detail responses can
include the cause of the final dial attempt. For example, a busy line
appears as follows.

```json
{
  "status": "failed",
  "end_reason": "dial_failed",
  "end_reason_details": {"cause": "user_busy"}
}
```

When `end_reason` is `dial_failed`, the `end_reason_details` object is
optional. If present, it must contain a `cause` string. If omitted, the
specific cause is unknown.

**Answer and availability**

| Cause | Meaning |
|---|---|
| `user_busy` | The line was busy. |
| `no_answer` | The call went unanswered. |
| `no_user_response` | The destination did not signal that it was ringing or had answered. |
| `call_rejected` | The call was rejected, possibly by an automated system. |
| `subscriber_absent` | The subscriber was unavailable. |
| `user_not_registered` | The user was not registered on the network. |

**Number and routing**

| Cause | Meaning |
|---|---|
| `unallocated_number` | The number was unassigned. |
| `no_route_destination` | The network could not find a route to the destination. |
| `exchange_routing_error` | A telephone exchange encountered a routing error. |
| `destination_out_of_order` | A fault prevented the network from reaching the destination. |
| `incompatible_destination` | The destination could not support the requested call parameters. |

**Network, signaling and media**

| Cause | Meaning |
|---|---|
| `gateway_down` | The gateway was unavailable. |
| `network_out_of_order` | The network reported a failure. |
| `normal_temporary_failure` | The network reported a temporary failure. |
| `service_not_implemented` | The network did not support the requested service. |
| `mandatory_ie_missing` | A signaling message lacked a required information element. |
| `wrong_call_state` | A signaling message was invalid for the current call state. |
| `recovery_on_timer_expire` | A signaling timer expired. |
| `media_timeout` | Media packets did not arrive before the timeout. |

**Cancellation and release**

| Cause | Meaning |
|---|---|
| `originator_cancel` | The calling side canceled the attempt before answer. |
| `lose_race` | Another destination in a simultaneous dial answered first. |
| `manager_request` | A management or API request ended the attempt. |
| `system_shutdown` | The telephony system shut down during the attempt. |
| `normal_clearing` | The attempt ended with a normal release signal. This alone does not indicate an answer. |
| `normal_unspecified` | The network reported a normal release without a specific reason. |

Allow for additional causes. When reporting on older calls, also check
`end_reason` for `dial_no_answer` and `dial_busy`. These records omit
`end_reason_details`, and `dial_busy` can include rejected calls.

Only the other party's number is known, in E.164: `to_number` of
an outbound call, `from_number` of an inbound one, absent when the caller
withheld it. An unknown call, or one deleted before, answers 404
`phone_call_not_found`.

#### Decrypt a file

An encrypted file holds what you need, with your private key, to decrypt it,
and nothing secret. [examples/decrypt_call_file.py](../examples/decrypt_call_file.py)
downloads and decrypts the files of a call with the `cryptography` package.

**Layout.** A 4-byte big-endian header length, the header as UTF-8 JSON, then
the encrypted content:

```json
{
  "format": "artifact-encryption/v1",
  "key_algorithm": "RSA_OAEP_SHA256",
  "content_algorithm": "AES256_GCM_HKDF_1MB",
  "public_key_sha256": "<lowercase hex>",
  "encrypted_key": "<standard base64>",
  "call_id": "<call id>",
  "variant": "unredacted",
  "name": "<file name>"
}
```

| Member | Meaning |
|---|---|
| `format` | The format's version. Refuse a version you do not know. |
| `key_algorithm` | `RSA_OAEP_SHA256`: RSA-OAEP with SHA-256 as both the hash and the MGF1 hash, and an empty label. |
| `content_algorithm` | `AES256_GCM_HKDF_1MB`: Tink's streaming AEAD AES-GCM-HKDF, with HKDF-SHA256, a 32-byte derived key and 1 MiB ciphertext segments. |
| `public_key_sha256` | The key that encrypted the file, as in the call's `encryption`. |
| `encrypted_key` | The file's own 32-byte data key, encrypted with your public key. |
| `call_id`, `variant`, `name` | The call, the variant and the file name. |

**To decrypt a file:**

1. Check the download against the file's `sha256` in the call. Anyone with
   your public key can make a file that decrypts.
2. Read the header. Refuse a `format` other than `artifact-encryption/v1`,
   and a `call_id` or `variant` other than those of the call and variant
   where you found the file.
3. Pick the private key that `public_key_sha256` names, and decrypt
   `encrypted_key` with it: RSA-OAEP, SHA-256 and MGF1-SHA-256, empty label.
   Set both hashes: some libraries default to SHA-1.
4. Decrypt the rest as Tink's AES-GCM-HKDF streaming ciphertext with that data
   key, HKDF-SHA256, a 32-byte derived key and 1 MiB segments, and the exact
   header bytes as the associated data. A segment that fails ends the file:
   use the content only when the whole file decrypts.

The private key can stay in a key management service that decrypts RSA-OAEP
with SHA-256, such as a Cloud KMS key of algorithm
`RSA_DECRYPT_OAEP_3072_SHA256` or an AWS KMS RSA key with
`RSAES_OAEP_SHA_256`. The service decrypts `encrypted_key`, and you decrypt
the content locally with the data key.

### Limits and production

Routes that make the agent work can also return these errors:

| Status | Code | Cause |
|---|---|---|
| 402 | `platform_spend_limit_reached` | The partner's credit limit is reached. |
| 409 | `platform_session_limit_reached` | Start: the partner's running-task limit is reached. |
| 409 | `platform_session_state_conflict` | Message: the session is finished or cancelled. |

- `platform_session_limit_reached` also applies when a task that is ready
  starts on its own; the session keeps its state. Only sessions in
  `task_processing` count, and creating a session takes no slot. A task ends
  when it produces its result, which frees its slot; continue in a new
  session.
- A running task whose partner runs out of its limit is paused.
  `POST /v2/sessions/{id}/start` resumes it once the limit allows.

**Request quota.** Each partner may make 3000 requests per minute, shared by
all of its keys: Platform API requests other than the reporting reads,
`/v2` requests acting for managed users, Socket.IO handshakes and Socket.IO
events. It is counted in fixed one-minute windows, so a burst across a window
boundary can approach twice the quota within 60 seconds. A Socket.IO event past
the quota is dropped without an acknowledgement, and the connection stays
open. The reporting reads have their own limit; see [Rate limit](#rate-limit).

**Per-IP limit.** A separate limit of 30000 requests per minute per client IP
applies before the key is checked, on every use of a key. It protects the
service and is not a quota.

**429.** Both limits return 429 `too_many_requests` without `Retry-After`.
Retry with exponential backoff and jitter. Creating a managed user is
idempotent per `external_id`, so a retry never creates a duplicate.
`X-RateLimit-*` response headers are not part of this API and may change or
disappear.

**Socket.IO connections.** A partner has at most 1000 concurrent Socket.IO
connections; a handshake past that is closed. When the server closes other
connections is described in [Connect](socketio.md#connect).

**Following a task.** Hold a Socket.IO connection to get each event as it
happens. Without one, poll the session's `state`, its messages and its
outcomes over HTTP; see [Where the result is](#where-the-result-is).

### Quotas, balance and usage

These `GET` routes report your limits, what you owe, and the credits your
managed users used. Send only `Authorization: Bearer <key>`, as for
`/platform/v1/managed-users`; do not send `Pine-Managed-User-Id`.

| Request | What it returns | SDK |
|---|---|---|
| `GET /platform/v1/quotas` | Each limit with its current use. | `platform.quotas.get()` |
| `GET /platform/v1/billing/balance` | What you owe. | `platform.billing.get_balance()` |
| `GET /platform/v1/billing/balance-transactions` | Credit grants, payments and reversals, newest first. | `platform.billing.list_balance_transactions()` |
| `GET /platform/v1/usage` | The credits used in a range. | `platform.usage.get()` |
| `GET /platform/v1/usage/sessions` | The credits used per session in a range. | `platform.usage.list_sessions()` |
| `GET /platform/v1/usage/sessions/{session_id}/charges` | One session's charges, oldest first. | `platform.usage.list_session_charges()` |

#### Credits and times

Every credit amount is a decimal string with exactly two fractional digits,
such as `"1250.50"`; zero is `"0.00"`. Parse it as a decimal, never as a
float. Every time in a response is RFC 3339 in UTC.

Each piece of a managed user's work that costs credits is recorded once as a
*charge*, with the time it was recorded, `charged_at`. These routes are the
record of credit use: not the credits a task summary or a tool status shows.

#### Time ranges and pages

| Query | Rule |
|---|---|
| `starting_at` | Start of the range (inclusive), RFC 3339 with any offset, for example `2026-11-01T00:00:00Z`. |
| `ending_before` | End of the range (exclusive), in the same form. Later than `starting_at`, at most 93 days (93 × 24 hours) after it. |
| `limit` | 1-100, default 20. |
| `cursor` | The `next_cursor` of the previous page, unchanged. |

Send `starting_at` and `ending_before` together. Precision is one
microsecond. Encode `+` in an offset as `%2B` in the query.

A list returns `next_cursor`. While it is not `null`, request the next page
with `cursor` set to it and the same range (and `external_id`); `limit` may
change. `null` means the last page. The cursor is opaque and valid only with
the arguments it was returned for.

#### Quotas

`GET /platform/v1/quotas` returns, in one snapshot:

```json
{
  "managed_users": {"used": 37, "limit": 50},
  "running_sessions": {"used": 3, "limit": 10},
  "monthly_credits": {"used": "182340.50", "limit": "500000.00",
                      "period_start": "2026-11-01T00:00:00Z", "period_end": "2026-12-01T00:00:00Z"}
}
```

- `managed_users`: all your managed users, banned and archived ones included.
  Creating one fails once `used` reaches `limit`.
- `running_sessions`: your managed users' sessions that are executing a task
  (in `task_processing`). Starting or resuming a task fails once `used`
  reaches `limit`. Chats that are not tasks, sessions that have not started or
  are paused, deleted sessions, sessions with no recent activity, and sessions
  of banned or archived managed users do not count.
- `monthly_credits`: the credits used in the current UTC calendar month,
  `[period_start, period_end)`. New work is refused once `used` reaches
  `limit`.

A `limit` of 0 allows nothing. `used` can exceed `limit`: lowering a limit
removes nothing, and work already running is paused only after the charge
that reaches the monthly limit.

#### Balance

`GET /platform/v1/billing/balance` returns what you owe, in one snapshot:
`{"credits_used", "credits_granted", "credits_paid", "credits_outstanding"}`.
The balance carries forward: there are no billing periods or invoices.

- `credits_used`: every credit your managed users used, across all months.
- `credits_granted` and `credits_paid`: the credits of all credit grants and
  of all payments, each net of its reversals.
- `credits_outstanding`: `credits_used - credits_granted - credits_paid`,
  negative while you hold a credit balance. Read it as returned.

#### Balance transactions

`GET /platform/v1/billing/balance-transactions` takes an optional range,
`cursor` and `limit`. A range selects transactions by `created_at`. The
response `data` is `{"balance_transactions": [...], "next_cursor"}`, newest
first. Each transaction has every member; the ones its type does not use are
`null`:

| Member | Meaning |
|---|---|
| `id` | The transaction's ID, a decimal string. |
| `type` | `credit_grant`, `payment` or `reversal`. More may be added: treat an unknown type by its `credits`. |
| `credits` | The signed effect on the amount owed: negative for grants and payments. |
| `description` | Why the credits were granted or reversed; `null` for a payment. |
| `payment` | `{"amount", "currency", "reference", "paid_at"}` for a payment, else `null`. `amount` is money in `currency` (`USD`), not credits. `reference` may be `null`. |
| `reversed_transaction_id` | For a reversal, the `id` of the grant or payment it cancels in full; else `null`. |
| `created_at` | When Pine recorded the transaction. |

Transactions never change. An error is cancelled by a `reversal`.

#### Usage

`GET /platform/v1/usage` needs a range. It returns
`{"starting_at", "ending_before", "credits_used"}`: the credits of the charges
with `charged_at` in the range, and the range in UTC. Over a whole UTC
calendar month it equals that month's `monthly_credits.used`, except for the
charges of managed users that Pine has permanently deleted, which stay only in
the monthly figure.

#### Usage per session

`GET /platform/v1/usage/sessions` needs a range and takes optional
`external_id`, `cursor` and `limit`. The response `data` is
`{"sessions": [...], "next_cursor"}`, one row per session and managed user
charged in it, by `session_id` descending:

| Member | Meaning |
|---|---|
| `session_id` | The session; `null` for a managed user's older charges recorded without a session, listed last. |
| `managed_user` | `{"id", "external_id"}` of the managed user. |
| `credits_used` | The credits of the session's charges in the range. |
| `first_charged_at`, `last_charged_at` | `charged_at` of the session's first and last charge in the range. |

A row covers only the charges inside the range, and the rows sum to
`/usage` for the same range. Deleted sessions are listed too. With
`external_id`, only that managed user's sessions are listed; an `external_id`
that is not one of yours returns an empty list.

#### Charges of a session

`GET /platform/v1/usage/sessions/{session_id}/charges` takes an optional
range, `cursor` and `limit`. The response `data` is
`{"charges": [...], "next_cursor"}`, oldest first:

| Member | Meaning |
|---|---|
| `id` | Stable and opaque. Use it to remove duplicates. |
| `credits` | The credits charged, greater than zero. |
| `group_id` | The conversation turn that was current when the charge was recorded, the `metadata.group_id` of that turn's messages; `null` when there is none. |
| `charged_at` | When the charge was recorded. |

The charges in a range sum to the session's row in `/usage/sessions` for that
range. A session with charges, but none in the range, returns an empty list.

#### Freshness

A charge is normally readable within seconds of its `charged_at`. A range
that ends more than 10 minutes in the past normally returns the same result on
every read. Charges of managed users that Pine has permanently deleted leave
the usage routes but stay in `monthly_credits.used` and the balance.

#### Rate limit

These six routes share a limit of 120 requests per minute per partner,
across all its keys, counted in fixed one-minute windows. They do not count
against the limit of your other requests. Past it, they return 429
`too_many_requests` without `Retry-After`: retry with exponential backoff and
jitter.

#### Errors

| Status | Code | Cause |
|---|---|---|
| 400 | `invalid_request` | A query value is malformed; a required range is missing or only one end is sent; `ending_before` is not later than `starting_at`, or the range is longer than 93 days; `limit` is outside 1-100; or `cursor` is malformed or was returned for other arguments. |
| 401 | `unauthorized` | The key is missing, malformed, unknown, revoked, or issued for another environment. |
| 403 | `platform_access_suspended` | Your access is suspended. |
| 404 | `platform_session_not_found` | Charges only: none of your managed users was charged in the session, including a session with no charge yet. |
| 429 | `too_many_requests` | More than 120 of these requests in a minute, or more than 30000 requests in a minute from one client IP (checked before the key, for every use of a key). |
| 500 | `server_internal_error` | The server failed. |

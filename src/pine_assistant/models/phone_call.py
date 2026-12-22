"""Typed responses of the call history, ``/v2/phone-calls``."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from pine_assistant.models.session import SessionInfo


class PhoneCallFile(BaseModel):
    """One file of a call: its ``status`` and, on a failed file, ``error``.

    Only :meth:`PhoneCallsAPI.get` gives ``url`` and ``content_type`` of a ready
    file, and ``content``, the transcript JSON, of a ready transcript that is
    not encrypted. ``sha256`` and ``size_bytes`` are of the file as stored,
    encrypted when the call is.
    """

    model_config = ConfigDict(extra="allow")

    # A plain string, not a Literal, on purpose: a status added by the server still parses.
    status: str
    error: str | None = None
    duration_ms: int | None = None
    url: str | None = Field(default=None, repr=False)
    content_type: str | None = None
    content: dict[str, Any] | None = Field(default=None, repr=False)
    sha256: str | None = None
    size_bytes: int | None = None


class PhoneCallVariant(BaseModel):
    """The files of one variant; a file the call did not ask for is ``None``.

    ``redaction_status`` is set in ``redacted`` only, once a file is ready.
    """

    model_config = ConfigDict(extra="allow")

    redaction_status: str | None = None
    audio: PhoneCallFile | None = None
    transcript: PhoneCallFile | None = None


class PhoneCallEncryption(BaseModel):
    """The key that encrypted every file of the call; ``key_id`` may name a deleted key."""

    model_config = ConfigDict(extra="allow")

    key_id: str | None = None
    public_key_sha256: str


class PhoneCallArtifacts(BaseModel):
    """The files of a recorded call, per variant. Times are RFC 3339 strings."""

    model_config = ConfigDict(extra="allow")

    files_expire_at: str
    urls_expire_at: str | None = None
    encryption: PhoneCallEncryption | None = None
    redacted: PhoneCallVariant | None = None
    unredacted: PhoneCallVariant | None = None


class PhoneCallEndReasonDetails(BaseModel):
    """The reported cause of the final unsuccessful outbound dial attempt."""

    model_config = ConfigDict(extra="allow")

    cause: str


class PhoneCall(BaseModel):
    """One call of the call history; docs/http-api.md says what each member means.

    ``artifacts`` is ``None`` when the call was not recorded. Only the other
    party's number is known: ``to_number`` of an outbound call and
    ``from_number`` of an inbound one. Times are RFC 3339 strings.
    """

    model_config = ConfigDict(extra="allow")

    call_id: str
    session_id: str
    direction: str
    status: str
    duration_seconds: int | None = None
    summary: str | None = None
    counterpart_name: str | None = None
    from_number: str | None = None
    to_number: str | None = None
    started_at: str
    dialed_at: str | None = None
    answered_at: str | None = None
    ended_at: str | None = None
    end_reason: str | None = None
    end_reason_details: PhoneCallEndReasonDetails | None = None
    updated_at: str
    artifacts: PhoneCallArtifacts | None = None

    @field_validator("session_id", mode="before")
    @classmethod
    def normalize_session_id(cls, value: Any) -> str:
        return SessionInfo.normalize_id(value)


class PhoneCallPage(BaseModel):
    """One page of calls, newest started first; ``next_cursor`` is ``None`` on the last page."""

    model_config = ConfigDict(extra="allow")

    items: list[PhoneCall]
    next_cursor: str | None = None

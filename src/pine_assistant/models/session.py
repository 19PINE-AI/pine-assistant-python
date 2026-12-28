"""
Session models — the REST session object.
"""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, field_validator

CallerID = Literal["user", "platform"]
AIDisclosure = Literal["disabled", "on_request", "proactive"]
RecordingDisclosure = Literal["disabled", "proactive"]


class SessionInfo(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str
    type: str | None = None
    title: str = ""
    # Expiry is carried here and nowhere on the Socket.IO surface.
    is_stale: bool | None = None
    is_processed: bool | None = None
    state: str = "init"
    version: str | None = None
    created_at: str = ""
    updated_at: str = ""

    @field_validator("id", mode="before")
    @classmethod
    def normalize_id(cls, value: Any) -> str:
        if isinstance(value, bool) or not isinstance(value, (str, int)):
            raise ValueError("id must be a string or integer")
        value = str(value).strip()
        if not value.isdecimal() or int(value) <= 0:
            raise ValueError("id must be a positive decimal identifier")
        return value


class CallArtifactsEncryption(BaseModel):
    """The encryption key, by the ``id`` of a key registered with ``platform.encryption_keys.create()``."""

    model_config = ConfigDict(extra="allow")

    key_id: str


class CallArtifacts(BaseModel):
    """What is recorded of each call the agent places: ``files`` in each of ``variants``.

    ``encryption`` is ``None`` when the files are not encrypted.
    """

    model_config = ConfigDict(extra="allow")

    files: list[str]
    variants: list[str]
    encryption: CallArtifactsEncryption | None = None


class CallLimits(BaseModel):
    """The limits on each single call the agent places to a third party.

    ``max_telephony_cost_usd`` is the most one call may cost in telephony charges, in US dollars.
    To set it, supply a number above 0. To remove it, pass ``call_limits=None`` to ``update_config()``.
    """

    model_config = ConfigDict(extra="allow")

    max_telephony_cost_usd: float | None = None


class SessionConfig(BaseModel):
    """A session's config. ``caller_id`` is ``None`` until set, which acts as ``"user"``.

    ``call_artifacts`` is ``None`` when calls are not recorded, and ``call_limits``
    is ``None`` when no telephony cost limit is set.
    """

    model_config = ConfigDict(extra="allow")

    caller_id: str | None = None
    # A plain string, not the update Literal, on purpose: a mode added by the
    # server still parses.
    ai_disclosure: str | None = None
    recording_disclosure: str | None = None
    call_artifacts: CallArtifacts | None = None
    call_limits: CallLimits | None = None


class SessionListResponse(BaseModel):
    sessions: list[SessionInfo]
    total: int
    limit: int
    offset: int


class SessionMessageStatus(BaseModel):
    """The synchronous acknowledgement of a REST session-message send."""

    model_config = ConfigDict(extra="allow")

    message_id: str | None = None
    request_id: str | None = None
    status: str
    reason: str | None = None
    details: dict[str, Any] | None = None
    revision: str | None = None

    @field_validator("message_id", "revision", mode="before")
    @classmethod
    def normalize_optional_id(cls, value: Any) -> str | None:
        if value is None:
            return None
        return SessionInfo.normalize_id(value)


class SessionOutcomeRating(BaseModel):
    model_config = ConfigDict(extra="allow")

    stars: int
    reasons: list[str] = []
    comment: str = ""
    rated_at: str = ""


class SessionOutcome(BaseModel):
    """A persisted, newest-first ``session:outcome_updated`` record."""

    model_config = ConfigDict(extra="allow")

    outcome_id: str
    session_id: str
    kind: str = ""
    importance: str = ""
    milestone_fact: str
    evidence_excerpts: list[str] = []
    brief: str = ""
    story_description: str = ""
    outcome_narrative: str = ""
    share_draft: str = ""
    engage_prompt: str = ""
    engage_call_objective: str = ""
    estimated_time_saved_min: int = 0
    previous_briefs: list[str] = []
    created_at: str
    rating: SessionOutcomeRating | None = None

    @field_validator("outcome_id", "session_id", mode="before")
    @classmethod
    def normalize_id(cls, value: Any) -> str:
        return SessionInfo.normalize_id(value)


class SessionOutcomesPage(BaseModel):
    model_config = ConfigDict(extra="allow")

    items: list[SessionOutcome]
    next_cursor: str | None = None
    total: int | None = None

    @field_validator("next_cursor", mode="before")
    @classmethod
    def normalize_cursor(cls, value: Any) -> str | None:
        if value is None:
            return None
        return SessionInfo.normalize_id(value)


class SessionHistoryMessage(BaseModel):
    """One stored message; ``data`` is the stored protocol JSON as a string."""

    model_config = ConfigDict(extra="allow")

    message_id: str
    type: str
    version: int = 0
    data: str = ""
    created_at: str | None = None

    @field_validator("message_id", mode="before")
    @classmethod
    def normalize_id(cls, value: Any) -> str:
        return SessionInfo.normalize_id(value)


class SessionHistoryPage(BaseModel):
    model_config = ConfigDict(extra="allow")

    messages: list[SessionHistoryMessage]
    next_message_id: str | None = None

    @field_validator("next_message_id", mode="before")
    @classmethod
    def normalize_cursor(cls, value: Any) -> str | None:
        if value is None or value == "":
            return None
        else:
            return SessionInfo.normalize_id(value)

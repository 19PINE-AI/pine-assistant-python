"""Typed responses for the Pine Platform API."""

from pydantic import BaseModel, ConfigDict, field_validator

from pine_assistant.models.session import SessionInfo


class ManagedUserAssistant(BaseModel):
    """The managed user's assistant: a catalog identity and the name it uses."""

    model_config = ConfigDict(extra="allow")

    identity_id: str
    name: str


class ManagedUser(BaseModel):
    """One end user of a Platform integration, addressed by its ``external_id``.

    ``id`` is the Pine user ID. Store it, and pass it as ``user_id`` with the
    ``api_key`` to act as this user on ``/api/v2`` and Socket.IO. The Platform
    API never accepts it as input. ``email`` is ``""`` when the user has no
    email.
    """

    model_config = ConfigDict(extra="allow")

    id: str
    external_id: str
    email: str
    name: str
    phone: str | None
    assistant: ManagedUserAssistant | None = None
    created_at: str

    @field_validator("id", mode="before")
    @classmethod
    def normalize_id(cls, value: object) -> str:
        return SessionInfo.normalize_id(value)


class CountQuota(BaseModel):
    """A count limit and the current count."""

    model_config = ConfigDict(extra="allow")

    used: int
    limit: int


class MonthlyCreditsQuota(BaseModel):
    """Credits used in the current UTC calendar month against the monthly limit.

    ``used`` and ``limit`` are decimal strings such as ``"1250.50"``; use
    :class:`decimal.Decimal` for arithmetic. ``period_start`` and
    ``period_end`` are RFC 3339 times in UTC.
    """

    model_config = ConfigDict(extra="allow")

    used: str
    limit: str
    period_start: str
    period_end: str


class Quotas(BaseModel):
    """The partner's limits with their current use; docs/http-api.md says what each counts."""

    model_config = ConfigDict(extra="allow")

    managed_users: CountQuota
    running_sessions: CountQuota
    monthly_credits: MonthlyCreditsQuota


class CreditBalance(BaseModel):
    """What the partner owes; docs/http-api.md says what each amount means.

    Every amount is a decimal string such as ``"1250.50"``, and
    ``credits_outstanding`` can be negative; use :class:`decimal.Decimal` for
    arithmetic.
    """

    model_config = ConfigDict(extra="allow")

    credits_used: str
    credits_granted: str
    credits_paid: str
    credits_outstanding: str


class BalanceTransactionPayment(BaseModel):
    """The payment behind a ``payment`` transaction; ``amount`` is money in ``currency``, not credits."""

    model_config = ConfigDict(extra="allow")

    amount: str
    currency: str
    reference: str | None
    paid_at: str


class BalanceTransaction(BaseModel):
    """One credit grant, payment or reversal.

    ``credits`` is a signed decimal string such as ``"-500.00"``; use
    :class:`decimal.Decimal` for arithmetic. ``created_at`` is an RFC 3339
    time in UTC. Members a ``type`` does not use are ``None``.
    """

    model_config = ConfigDict(extra="allow")

    id: str
    # A plain string, not a Literal, on purpose: a type added by the server still parses.
    type: str
    credits: str
    description: str | None
    payment: BalanceTransactionPayment | None
    reversed_transaction_id: str | None
    created_at: str


class BalanceTransactionsPage(BaseModel):
    """One page of balance transactions, newest first; ``next_cursor`` is ``None`` on the last page."""

    model_config = ConfigDict(extra="allow")

    balance_transactions: list[BalanceTransaction]
    next_cursor: str | None


class CreditUsage(BaseModel):
    """The credits used in a range.

    ``credits_used`` is a decimal string such as ``"182340.50"``; use
    :class:`decimal.Decimal` for arithmetic. ``starting_at`` and
    ``ending_before`` are the requested range as RFC 3339 times in UTC.
    """

    model_config = ConfigDict(extra="allow")

    starting_at: str
    ending_before: str
    credits_used: str


class ManagedUserReference(BaseModel):
    """A managed user by its Pine user ID, ``id``, and your ``external_id``."""

    model_config = ConfigDict(extra="allow")

    id: str
    external_id: str

    @field_validator("id", mode="before")
    @classmethod
    def normalize_id(cls, value: object) -> str:
        return SessionInfo.normalize_id(value)


class SessionUsage(BaseModel):
    """The credits one session used in a range.

    ``session_id`` is ``None`` for charges recorded without a session.
    ``credits_used`` is a decimal string; use :class:`decimal.Decimal` for
    arithmetic. The times are RFC 3339 in UTC.
    """

    model_config = ConfigDict(extra="allow")

    session_id: str | None
    managed_user: ManagedUserReference
    credits_used: str
    first_charged_at: str
    last_charged_at: str


class SessionUsagePage(BaseModel):
    """One page of per-session usage; ``next_cursor`` is ``None`` on the last page."""

    model_config = ConfigDict(extra="allow")

    sessions: list[SessionUsage]
    next_cursor: str | None


class SessionCharge(BaseModel):
    """The credits one piece of a managed user's work cost; docs/http-api.md says what each member means.

    ``credits`` is a decimal string such as ``"12.00"``; use
    :class:`decimal.Decimal` for arithmetic. ``charged_at`` is an RFC 3339
    time in UTC.
    """

    model_config = ConfigDict(extra="allow")

    id: str
    credits: str
    group_id: str | None
    charged_at: str


class SessionChargesPage(BaseModel):
    """One page of a session's charges, oldest first; ``next_cursor`` is ``None`` on the last page."""

    model_config = ConfigDict(extra="allow")

    charges: list[SessionCharge]
    next_cursor: str | None


class EncryptionKey(BaseModel):
    """A public key that Pine encrypts call files with; only the partner holds its private key.

    ``public_key_sha256`` is the lowercase hex SHA-256 of the key's DER, the
    name that encrypted files and calls give it. ``deleted_at`` is ``None``
    until the key is deleted. Times are RFC 3339 strings.
    """

    model_config = ConfigDict(extra="allow")

    id: str
    name: str
    public_key: str
    public_key_sha256: str
    created_at: str
    deleted_at: str | None

    @field_validator("id", mode="before")
    @classmethod
    def normalize_id(cls, value: object) -> str:
        return SessionInfo.normalize_id(value)


class EncryptionKeyList(BaseModel):
    """The partner's keys, newest first, without the deleted ones."""

    model_config = ConfigDict(extra="allow")

    encryption_keys: list[EncryptionKey]

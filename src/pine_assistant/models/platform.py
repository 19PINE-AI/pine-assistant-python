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
    """A limit on a count and the current count, which can exceed it after the limit is lowered.

    A ``limit`` of 0 allows none.
    """

    model_config = ConfigDict(extra="allow")

    used: int
    limit: int


class MonthlyCreditsQuota(BaseModel):
    """Credits used in the current UTC calendar month against the monthly credit limit.

    ``used`` and ``limit`` are decimal strings with two fractional digits, such
    as ``"1250.50"``; use :class:`decimal.Decimal` for arithmetic. ``used`` can
    exceed ``limit``: work already running is paused only after the charge
    that reaches it. ``period_start`` (inclusive) and ``period_end``
    (exclusive) bound the month, as RFC 3339 times in UTC.
    """

    model_config = ConfigDict(extra="allow")

    used: str
    limit: str
    period_start: str
    period_end: str


class Quotas(BaseModel):
    """The partner's limits with their current use, read in one snapshot.

    ``managed_users`` counts all managed users, banned and archived ones
    included. ``running_sessions`` counts sessions executing a task.
    """

    model_config = ConfigDict(extra="allow")

    managed_users: CountQuota
    running_sessions: CountQuota
    monthly_credits: MonthlyCreditsQuota


class CreditBalance(BaseModel):
    """What the partner owes, read in one snapshot; the balance carries forward with no billing periods.

    Every amount is a decimal string with two fractional digits, such as
    ``"1250.50"``; use :class:`decimal.Decimal` for arithmetic.
    ``credits_used`` covers all months; ``credits_granted`` and
    ``credits_paid`` are net of reversals. ``credits_outstanding`` is
    ``credits_used - credits_granted - credits_paid`` and is negative while the
    partner holds a credit balance; read it as returned.
    """

    model_config = ConfigDict(extra="allow")

    credits_used: str
    credits_granted: str
    credits_paid: str
    credits_outstanding: str


class BalanceTransactionPayment(BaseModel):
    """The payment behind a ``payment`` transaction.

    ``amount`` is money, not credits: a decimal string in ``currency`` with its
    minor-unit digits. ``reference`` is Pine's reference for the payment, or
    ``None``. ``paid_at`` is when it was paid, an RFC 3339 time in UTC.
    """

    model_config = ConfigDict(extra="allow")

    amount: str
    currency: str
    reference: str | None
    paid_at: str


class BalanceTransaction(BaseModel):
    """One credit grant, payment or reversal; transactions never change once recorded.

    ``type`` is ``"credit_grant"``, ``"payment"`` or ``"reversal"``; more may be
    added, so treat an unknown type by its ``credits``. ``credits`` is the
    signed effect on the amount owed, a decimal string such as ``"-500.00"``:
    negative for grants and payments. ``description`` is ``None`` for a payment,
    ``payment`` is ``None`` for other types, and ``reversed_transaction_id``
    names the transaction a reversal cancels. ``created_at`` is when Pine
    recorded it, an RFC 3339 time in UTC.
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
    """The credits charged with ``charged_at`` in ``[starting_at, ending_before)``.

    ``credits_used`` is a decimal string with two fractional digits, such as
    ``"182340.50"``; use :class:`decimal.Decimal` for arithmetic.
    ``starting_at`` and ``ending_before`` echo the requested range as RFC 3339
    times in UTC.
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
    """The credits one session was charged in the requested range.

    ``session_id`` is ``None`` for a managed user's charges recorded without a
    session. ``credits_used`` is a decimal string with two fractional digits;
    use :class:`decimal.Decimal` for arithmetic. ``first_charged_at`` and
    ``last_charged_at`` are the ``charged_at`` of the session's first and last
    charge in the range, as RFC 3339 times in UTC.
    """

    model_config = ConfigDict(extra="allow")

    session_id: str | None
    managed_user: ManagedUserReference
    credits_used: str
    first_charged_at: str
    last_charged_at: str


class SessionUsagePage(BaseModel):
    """One page of per-session usage, by ``session_id`` descending; ``next_cursor`` is ``None`` on the last page."""

    model_config = ConfigDict(extra="allow")

    sessions: list[SessionUsage]
    next_cursor: str | None


class Charge(BaseModel):
    """The credits one piece of a managed user's work cost; a charge never changes once recorded.

    ``id`` is opaque and stable: use it to de-duplicate charges read more than
    once. ``credits`` is a decimal string with two fractional digits, greater
    than zero; use :class:`decimal.Decimal` for arithmetic. ``group_id`` is the
    conversation turn that was current when the charge was recorded, the
    ``metadata.group_id`` of that turn's messages, or ``None``. ``charged_at``
    is when the charge was recorded, an RFC 3339 time in UTC; ranges select
    charges by it.
    """

    model_config = ConfigDict(extra="allow")

    id: str
    credits: str
    group_id: str | None
    charged_at: str


class SessionChargesPage(BaseModel):
    """One page of a session's charges, oldest first; ``next_cursor`` is ``None`` on the last page."""

    model_config = ConfigDict(extra="allow")

    charges: list[Charge]
    next_cursor: str | None

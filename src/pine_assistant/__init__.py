"""
pine-assistant — Pine AI SDK for Python.

Let Pine AI handle your digital chores.
Socket.IO + REST client for the Pine AI backend.

The SDK models the supported protocol scope. Events outside it are delivered
verbatim but carry no compatibility guarantee: tolerate them, do not depend on
them. `is_supported_event` tells the two apart.
"""

from pine_assistant.auth import Auth, SyncAuth
from pine_assistant.chat import ChatEvent
from pine_assistant.client import AsyncPineAI, PineAI
from pine_assistant.errors import AuthError, ConnectionError, PineAIError, PlatformError, SessionError
from pine_assistant.models.auth import AuthIdentity, AuthTicket, RedeemedTicket
from pine_assistant.models.events import (
    SUPPORTED_EVENTS,
    C2SEvent,
    S2CEvent,
    is_supported_event,
)
from pine_assistant.models.phone_call import (
    PhoneCall,
    PhoneCallArtifacts,
    PhoneCallEncryption,
    PhoneCallEndReasonDetails,
    PhoneCallFile,
    PhoneCallPage,
    PhoneCallVariant,
)
from pine_assistant.models.platform import (
    BalanceTransaction,
    BalanceTransactionPayment,
    BalanceTransactionsPage,
    CountQuota,
    CreditBalance,
    CreditUsage,
    EncryptionKey,
    EncryptionKeyList,
    ManagedUser,
    ManagedUserAssistant,
    ManagedUserReference,
    MonthlyCreditsQuota,
    Quotas,
    SessionCharge,
    SessionChargesPage,
    SessionUsage,
    SessionUsagePage,
)
from pine_assistant.models.session import (
    AIDisclosure,
    CallArtifacts,
    CallArtifactsEncryption,
    CallerID,
    CallLimits,
    RecordingDisclosure,
    SessionConfig,
    SessionHistoryMessage,
    SessionHistoryPage,
    SessionInfo,
    SessionListResponse,
    SessionMessageStatus,
    SessionOutcome,
    SessionOutcomeRating,
    SessionOutcomesPage,
)
from pine_assistant.models.settings import AssistantIdentity, AssistantIdentityCatalog
from pine_assistant.phone_calls import PhoneCallsAPI, SyncPhoneCallsAPI
from pine_assistant.platform_api import (
    BillingAPI,
    EncryptionKeysAPI,
    ManagedUsersAPI,
    PlatformAPI,
    QuotasAPI,
    SyncBillingAPI,
    SyncEncryptionKeysAPI,
    SyncManagedUsersAPI,
    SyncPlatformAPI,
    SyncQuotasAPI,
    SyncUsageAPI,
    UsageAPI,
    validate_external_id,
    validate_user_id,
)
from pine_assistant.sessions import SessionsAPI, SyncSessionsAPI, validate_client_now_date
from pine_assistant.settings import SettingsAPI, SyncSettingsAPI
from pine_assistant.transport.http import API_KEY_PREFIXES, MANAGED_USER_HEADER

__version__ = "0.5.0rc6"
__all__ = [
    "PineAI",
    "AsyncPineAI",
    "Auth",
    "SyncAuth",
    "SessionsAPI",
    "SyncSessionsAPI",
    "PhoneCallsAPI",
    "SyncPhoneCallsAPI",
    "SettingsAPI",
    "SyncSettingsAPI",
    "PlatformAPI",
    "SyncPlatformAPI",
    "ManagedUsersAPI",
    "SyncManagedUsersAPI",
    "QuotasAPI",
    "SyncQuotasAPI",
    "BillingAPI",
    "SyncBillingAPI",
    "UsageAPI",
    "SyncUsageAPI",
    "EncryptionKeysAPI",
    "SyncEncryptionKeysAPI",
    "EncryptionKey",
    "EncryptionKeyList",
    "ManagedUser",
    "ManagedUserAssistant",
    "ManagedUserReference",
    "Quotas",
    "CountQuota",
    "MonthlyCreditsQuota",
    "CreditBalance",
    "BalanceTransaction",
    "BalanceTransactionPayment",
    "BalanceTransactionsPage",
    "CreditUsage",
    "SessionUsage",
    "SessionUsagePage",
    "SessionCharge",
    "SessionChargesPage",
    "AssistantIdentity",
    "AssistantIdentityCatalog",
    "API_KEY_PREFIXES",
    "MANAGED_USER_HEADER",
    "validate_external_id",
    "validate_user_id",
    "validate_client_now_date",
    "AuthIdentity",
    "AuthTicket",
    "RedeemedTicket",
    "SessionInfo",
    "SessionConfig",
    "CallerID",
    "AIDisclosure",
    "RecordingDisclosure",
    "CallArtifacts",
    "CallArtifactsEncryption",
    "CallLimits",
    "PhoneCall",
    "PhoneCallArtifacts",
    "PhoneCallEncryption",
    "PhoneCallEndReasonDetails",
    "PhoneCallFile",
    "PhoneCallPage",
    "PhoneCallVariant",
    "SessionHistoryMessage",
    "SessionHistoryPage",
    "SessionListResponse",
    "SessionMessageStatus",
    "SessionOutcome",
    "SessionOutcomeRating",
    "SessionOutcomesPage",
    "ChatEvent",
    "PineAIError",
    "AuthError",
    "SessionError",
    "PlatformError",
    "ConnectionError",
    "C2SEvent",
    "S2CEvent",
    "SUPPORTED_EVENTS",
    "is_supported_event",
]

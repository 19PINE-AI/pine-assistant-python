"""
REST HTTP client for Pine AI — spec sections 4.1, 4.3.
"""

from typing import Any

import httpx

from pine_assistant.errors import PineAIError

DEFAULT_BASE_URL = "https://www.19pine.ai"
DEFAULT_API_BASE_PATH = "/api"
_USER_AGENT = "pine-assistant-sdk"
API_KEY_PREFIXES = ("pine_sk_live_", "pine_sk_test_")
MANAGED_USER_HEADER = "Pine-Managed-User-Id"
_IDENTITY_HEADERS = ("Authorization", MANAGED_USER_HEADER)
KEY_ONLY_MESSAGE = (
    "a client built with api_key alone can call only the Platform API; "
    "pass user_id to act as a managed user"
)
PLATFORM_KEY_MESSAGE = "the Platform API needs a client built with api_key"
FIXED_KEY_MESSAGE = "a client built with api_key cannot change its token; use a separate client for a user token"

# Public HTTPX timeout inputs accepted by both sync and async clients.  HTTPX's
# internal ``TimeoutTypes`` alias is not exported in every supported release.
TimeoutConfig = (
    httpx.Timeout
    | float
    | None
    | tuple[float | None, float | None, float | None, float | None]
)


def _api_url(base_url: str, api_base_path: str) -> str:
    if not base_url:
        raise ValueError("base_url must not be empty")
    path = api_base_path.strip()
    if not path:
        return base_url.rstrip("/")
    return f"{base_url.rstrip('/')}/{path.strip('/')}"


def _error_code(response: httpx.Response) -> str:
    try:
        payload = response.json()
    except (ValueError, TypeError):
        return "http_error"
    if not isinstance(payload, dict):
        return "http_error"
    error = payload.get("error")
    if isinstance(error, dict) and isinstance(error.get("code"), str):
        return error["code"]
    if isinstance(payload.get("code"), str):
        return payload["code"]
    return "http_error"


def _input_state_details(response: httpx.Response) -> dict[str, Any] | None:
    """Return the bounded, public shape of a session-message input conflict.

    The message endpoint is unusual: its 409 uses the normal error status but
    puts the state gate in ``data`` rather than an error body.  Preserve only
    that documented DTO, never an arbitrary upstream response body.
    """
    if response.status_code != 409:
        return None
    try:
        payload = response.json()
    except (ValueError, TypeError):
        return None
    if not isinstance(payload, dict) or payload.get("status") != "error":
        return None
    data = payload.get("data")
    if not isinstance(data, dict) or not isinstance(data.get("content"), str):
        return None
    input_state = {key: data[key] for key in ("content", "detail", "code") if isinstance(data.get(key), str)}
    return {"input_state": input_state}


def _error_message(response: httpx.Response) -> str:
    """Preserve the public credit explanation without exposing other error bodies."""
    if response.status_code == 402:
        try:
            payload = response.json()
        except (ValueError, TypeError):
            payload = None
        error = payload.get("error") if isinstance(payload, dict) else None
        if isinstance(error, dict) and error.get("code") == "credits_insufficient":
            message = error.get("message")
            if isinstance(message, str) and message.strip():
                return message
    return f"Pine API request failed with HTTP {response.status_code}"


def _json_data(response: httpx.Response) -> Any:
    if not 200 <= response.status_code < 300:
        raise PineAIError(
            _error_code(response),
            _error_message(response),
            _input_state_details(response),
            status_code=response.status_code,
        )
    if response.status_code == 204:
        return None
    try:
        payload = response.json()
    except (ValueError, TypeError) as exc:
        raise PineAIError("invalid_response", "Pine API returned invalid JSON") from exc
    if isinstance(payload, dict) and "status" in payload and "data" in payload:
        return payload["data"]
    return payload


class _RequestIdentity:
    """The credential and managed user ID shared by the sync and async transports."""

    def __init__(self, token: str | None, api_key: str | None, managed_user_id: str | None) -> None:
        if token is not None and api_key is not None:
            raise ValueError("pass either token or api_key, not both")
        self._token = token if api_key is None else api_key
        # A managed user is bound to the API key it was configured with and is
        # never asserted with any other token.
        self._api_key = api_key
        self._managed_user_id = managed_user_id

    @property
    def key_only(self) -> bool:
        return self._api_key is not None and self._managed_user_id is None

    def ensure_token_can_change(self) -> None:
        if self._api_key is not None:
            raise ValueError(FIXED_KEY_MESSAGE)

    def set_token(self, token: str | None) -> None:
        self.ensure_token_can_change()
        self._token = token

    def _identity(self, authenticated: bool, token: str | None, as_partner: bool) -> dict[str, str]:
        """The identity headers a request carries; Platform API requests omit the user."""
        if as_partner and self._api_key is None:
            raise ValueError(PLATFORM_KEY_MESSAGE)
        identity: dict[str, str] = {}
        actual_token = self._token if token is None else token
        if authenticated and actual_token:
            identity["Authorization"] = f"Bearer {actual_token}"
            if actual_token == self._api_key and not as_partner:
                if self._managed_user_id is None:
                    raise ValueError(KEY_ONLY_MESSAGE)
                identity[MANAGED_USER_HEADER] = self._managed_user_id
        return identity

    @staticmethod
    def _apply_identity(request: httpx.Request, identity: dict[str, str]) -> None:
        """Make the identity headers exactly the computed ones.

        Applied last, so neither an injected client's defaults nor caller
        headers can authenticate a request or choose who it acts as.
        """
        for name in _IDENTITY_HEADERS:
            if name in identity:
                request.headers[name] = identity[name]
            else:
                request.headers.pop(name, None)


class HttpClient(_RequestIdentity):
    """Async HTTP client; injected clients remain caller-owned."""

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        token: str | None = None,
        *,
        api_base_path: str = DEFAULT_API_BASE_PATH,
        client: httpx.AsyncClient | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        timeout: TimeoutConfig = 30.0,
        api_key: str | None = None,
        managed_user_id: str | None = None,
    ):
        if client is not None and transport is not None:
            raise ValueError("pass either client or transport, not both")
        super().__init__(token, api_key, managed_user_id)
        self._api_base_url = _api_url(base_url, api_base_path)
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            headers={"User-Agent": _USER_AGENT, "Accept": "application/json"},
            timeout=timeout,
            transport=transport,
            follow_redirects=False,
        )

    def _url(self, path: str) -> str:
        # Absolute paths keep an injected client's base_url from changing the
        # destination, and redirects are refused to protect bearer credentials.
        return f"{self._api_base_url}/{path.lstrip('/')}"

    async def _request(
        self,
        method: str,
        path: str,
        *,
        body: dict[str, Any] | None = None,
        params: dict[str, str | int] | None = None,
        authenticated: bool = True,
        token: str | None = None,
        files: Any = None,
        extra_headers: dict[str, str] | None = None,
        as_partner: bool = False,
    ) -> Any:
        identity = self._identity(authenticated, token, as_partner)
        headers = {"Content-Type": "application/json", **(extra_headers or {})}
        if files is not None:
            # httpx must generate the multipart boundary itself.
            headers.pop("Content-Type", None)
        try:
            request = self._client.build_request(
                method, self._url(path), json=body, params=params, headers=headers, files=files,
            )
            self._apply_identity(request, identity)
            response = await self._client.send(request, follow_redirects=False, auth=None)
        except httpx.TimeoutException as exc:
            raise PineAIError("timeout", "Pine API request timed out") from exc
        except httpx.RequestError as exc:
            raise PineAIError("connection_error", "Pine API request could not be completed") from exc
        return _json_data(response)

    async def get(self, path: str, authenticated: bool = True, *, token: str | None = None,
                  params: dict[str, str | int] | None = None, as_partner: bool = False) -> Any:
        return await self._request(
            "GET", path, authenticated=authenticated, token=token, params=params, as_partner=as_partner,
        )

    async def post(self, path: str, body: dict[str, Any] | None = None, authenticated: bool = True,
                   *, token: str | None = None, headers: dict[str, str] | None = None,
                   as_partner: bool = False) -> Any:
        return await self._request(
            "POST", path, body=body, authenticated=authenticated, token=token, extra_headers=headers,
            as_partner=as_partner,
        )

    async def put(self, path: str, body: dict[str, Any] | None = None, authenticated: bool = True,
                  *, token: str | None = None) -> Any:
        return await self._request("PUT", path, body=body, authenticated=authenticated, token=token)

    async def patch(self, path: str, body: dict[str, Any] | None = None, *, as_partner: bool = False) -> Any:
        return await self._request("PATCH", path, body=body, as_partner=as_partner)

    async def delete(self, path: str, params: dict[str, str | int] | None = None, authenticated: bool = True,
                     *, token: str | None = None, as_partner: bool = False) -> Any:
        return await self._request(
            "DELETE", path, params=params, authenticated=authenticated, token=token, as_partner=as_partner,
        )

    async def upload(self, path: str, file_path: str, authenticated: bool = True) -> Any:
        """Upload a file via multipart form data."""
        import os
        with open(file_path, "rb") as file_handle:
            return await self._request(
                "POST", path, authenticated=authenticated,
                files={"files": (os.path.basename(file_path), file_handle)},
            )

    async def close(self) -> None:
        if self._owns_client:
            await self._client.aclose()


class SyncHttpClient(_RequestIdentity):
    """Synchronous REST transport with the same serialization and error rules."""

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        token: str | None = None,
        *,
        api_base_path: str = DEFAULT_API_BASE_PATH,
        client: httpx.Client | None = None,
        transport: httpx.BaseTransport | None = None,
        timeout: TimeoutConfig = 30.0,
        api_key: str | None = None,
        managed_user_id: str | None = None,
    ) -> None:
        if client is not None and transport is not None:
            raise ValueError("pass either client or transport, not both")
        super().__init__(token, api_key, managed_user_id)
        self._api_base_url = _api_url(base_url, api_base_path)
        self._owns_client = client is None
        self._client = client or httpx.Client(
            headers={"User-Agent": _USER_AGENT, "Accept": "application/json"},
            timeout=timeout,
            transport=transport,
            follow_redirects=False,
        )

    def _url(self, path: str) -> str:
        return f"{self._api_base_url}/{path.lstrip('/')}"

    def _request(
        self,
        method: str,
        path: str,
        *,
        body: dict[str, Any] | None = None,
        params: dict[str, str | int] | None = None,
        authenticated: bool = True,
        token: str | None = None,
        files: Any = None,
        extra_headers: dict[str, str] | None = None,
        as_partner: bool = False,
    ) -> Any:
        identity = self._identity(authenticated, token, as_partner)
        headers = {"Content-Type": "application/json", **(extra_headers or {})}
        if files is not None:
            headers.pop("Content-Type", None)
        try:
            request = self._client.build_request(
                method, self._url(path), json=body, params=params, headers=headers, files=files,
            )
            self._apply_identity(request, identity)
            response = self._client.send(request, follow_redirects=False, auth=None)
        except httpx.TimeoutException as exc:
            raise PineAIError("timeout", "Pine API request timed out") from exc
        except httpx.RequestError as exc:
            raise PineAIError("connection_error", "Pine API request could not be completed") from exc
        return _json_data(response)

    def get(self, path: str, authenticated: bool = True, *, token: str | None = None,
            params: dict[str, str | int] | None = None, as_partner: bool = False) -> Any:
        return self._request(
            "GET", path, authenticated=authenticated, token=token, params=params, as_partner=as_partner,
        )

    def post(self, path: str, body: dict[str, Any] | None = None, authenticated: bool = True,
             *, token: str | None = None, headers: dict[str, str] | None = None,
             as_partner: bool = False) -> Any:
        return self._request(
            "POST", path, body=body, authenticated=authenticated, token=token, extra_headers=headers,
            as_partner=as_partner,
        )

    def put(self, path: str, body: dict[str, Any] | None = None, authenticated: bool = True,
            *, token: str | None = None) -> Any:
        return self._request("PUT", path, body=body, authenticated=authenticated, token=token)

    def patch(self, path: str, body: dict[str, Any] | None = None, *, as_partner: bool = False) -> Any:
        return self._request("PATCH", path, body=body, as_partner=as_partner)

    def delete(self, path: str, params: dict[str, str | int] | None = None, authenticated: bool = True,
               *, token: str | None = None, as_partner: bool = False) -> Any:
        return self._request(
            "DELETE", path, params=params, authenticated=authenticated, token=token, as_partner=as_partner,
        )

    def upload(self, path: str, file_path: str, authenticated: bool = True) -> Any:
        import os
        with open(file_path, "rb") as file_handle:
            return self._request(
                "POST", path, authenticated=authenticated,
                files={"files": (os.path.basename(file_path), file_handle)},
            )

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

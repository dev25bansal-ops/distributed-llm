"""Error envelope regression tests (ErrorCode StrEnum wire values).

Guards the fix where ``str(ErrorCode.SERVER_ERROR)`` used to render the
enum member repr ("ErrorCode.SERVER_ERROR") into the error payload /
OpenAPI example instead of the OpenAI-compatible wire value ("server_error").
"""

from __future__ import annotations

from distllm.api.errors import ErrorCode, ErrorResponse, error_openapi_entry


class TestErrorCodeWireValue:
    def test_error_code_is_strenum(self) -> None:
        """ErrorCode members stringify to their wire value."""
        assert str(ErrorCode.SERVER_ERROR) == "server_error"
        assert str(ErrorCode.INVALID_REQUEST) == "invalid_request"
        assert str(ErrorCode.RATE_LIMIT_EXCEEDED) == "rate_limit_exceeded"

    def test_error_response_default_code_is_value(self) -> None:
        """The default error envelope carries the wire value, not 'ErrorCode.X'."""
        body = ErrorResponse().error
        assert body["code"] == ErrorCode.SERVER_ERROR.value
        assert body["code"] == "server_error"
        assert "ErrorCode." not in body["code"]

    def test_openapi_entry_default_code_is_value(self) -> None:
        """The OpenAPI example default uses the invalid_request wire value."""
        content = error_openapi_entry("Bad request")["content"]["application/json"]
        assert content["example"]["error"]["code"] == ErrorCode.INVALID_REQUEST.value
        assert content["example"]["error"]["code"] == "invalid_request"

    def test_openapi_entry_explicit_code_passes_through(self) -> None:
        content = error_openapi_entry(
            "Missing key", type_="auth_error", code="authentication_error",
        )["content"]["application/json"]
        assert content["example"]["error"]["code"] == "authentication_error"
        assert content["example"]["error"]["type"] == "auth_error"

    def test_error_code_members_keep_wire_values(self) -> None:
        """Conversion must not change .value / equality / JSON behavior."""
        assert ErrorCode.SERVER_ERROR.value == "server_error"
        assert ErrorCode.SERVER_ERROR == "server_error"
        assert list(ErrorCode)[0].value == "rate_limit_exceeded"
        assert ErrorCode("invalid_request") is ErrorCode.INVALID_REQUEST

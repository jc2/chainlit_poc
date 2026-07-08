"""Unit tests for LLM retry policy helpers."""

from pydantic import ValidationError

from src.orchestration.agent_common import (
    is_structured_output_error,
    should_retry_agent_call,
)


def test_structured_output_keyerror_is_retryable():
    assert is_structured_output_error(KeyError("Need More Info"))
    assert should_retry_agent_call(KeyError("Need More Info"))


def test_structured_output_validation_error_is_retryable():
    err = ValidationError.from_exception_data("x", [])
    assert is_structured_output_error(err)
    assert should_retry_agent_call(err)


def test_generic_error_not_retryable():
    assert not should_retry_agent_call(ValueError("nope"))

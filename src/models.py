"""Pydantic models for validating input file data."""

from typing import Any

from pydantic import BaseModel


class TestPrompt(BaseModel):
    """Represents a single test prompt from function_calling_tests.json."""

    prompt: str


class FunctionDefinition(BaseModel):
    """Represents a single function from functions_definition.json."""

    name: str
    description: str = ""
    parameters: dict[str, Any] = {}
    returns: dict[str, Any] = {}

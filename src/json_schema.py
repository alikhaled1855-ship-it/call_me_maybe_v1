"""JSON schema module for constrained JSON generation using token sequences."""

import re
from enum import Enum, auto

from typing import Any
from src.vocabulary import Vocabulary


class JsonState(Enum):
    """Represents the current state of JSON generation."""

    START = auto()
    EXPECT_NAME_KEY = auto()
    EXPECT_COLON_AFTER_NAME_KEY = auto()
    EXPECT_NAME_VALUE = auto()
    EXPECT_COMMA_AFTER_NAME = auto()
    EXPECT_PARAMETERS_KEY = auto()
    EXPECT_COLON_AFTER_PARAMETERS_KEY = auto()
    EXPECT_PARAMETERS_OPEN_BRACE = auto()
    EXPECT_PARAM_KEY_OR_CLOSE = auto()
    EXPECT_COLON_AFTER_PARAM_KEY = auto()
    EXPECT_PARAM_VALUE = auto()
    EXPECT_COMMA_OR_CLOSE_PARAMS = auto()
    EXPECT_FINAL_CLOSE = auto()
    DONE = auto()


def _get_first_token_id(text: str, model: Any) -> int:
    """Get the first token ID that the model would produce for a given text.

    Args:
        text: The text to encode.
        model: The LLM model used for encoding.

    Returns:
        The first token ID in the encoded sequence.
    """
    token_ids = model.encode(text).flatten().tolist()
    return int(token_ids[0])


def get_valid_tokens_for_state(
    state: JsonState,
    vocab: Vocabulary,
    model: Any,
    function_names: list[str],
    param_names: list[str],
    param_type: str,
    current_output: str,
    written_params: list[str],
) -> list[int]:
    """Return valid token IDs for the current JSON generation state.

    Args:
        state: The current JSON generation state.
        vocab: The vocabulary for token ID lookups.
        model: The LLM model used for encoding strings.
        function_names: List of available function names.
        param_names: Parameter names for the selected function.
        param_type: Type of the current parameter being generated.
        current_output: The text generated so far in the current state.

    Returns:
        A list of valid token IDs for the next generation step.
    """
    if state == JsonState.START:
        return vocab.get_exact_token_id("{")

    if state == JsonState.EXPECT_NAME_KEY:
        target = '"name"'
        remaining = target[len(current_output):]
        if remaining:
            return [_get_first_token_id(remaining, model)]
        return []

    if state == JsonState.EXPECT_COLON_AFTER_NAME_KEY:
        return vocab.get_exact_token_id(":")

    if state == JsonState.EXPECT_NAME_VALUE:
        valid_ids: list[int] = []
        for name in function_names:
            quoted = f'"{name}"'
            if quoted.startswith(current_output):
                remaining = quoted[len(current_output):]
                if remaining:
                    valid_ids.append(_get_first_token_id(remaining, model))
        return list(set(valid_ids))

    if state == JsonState.EXPECT_COMMA_AFTER_NAME:
        return vocab.get_exact_token_id(",")

    if state == JsonState.EXPECT_PARAMETERS_KEY:
        target = '"parameters"'
        remaining = target[len(current_output):]
        if remaining:
            return [_get_first_token_id(remaining, model)]
        return []

    if state == JsonState.EXPECT_COLON_AFTER_PARAMETERS_KEY:
        return vocab.get_exact_token_id(":")

    if state == JsonState.EXPECT_PARAMETERS_OPEN_BRACE:
        return vocab.get_exact_token_id("{")

    if state == JsonState.EXPECT_PARAM_KEY_OR_CLOSE:
        valid_ids = []
        for param in param_names:
            if param in written_params:
                continue
            quoted = f'"{param}"'
            if quoted.startswith(current_output):
                remaining = quoted[len(current_output):]
                if remaining:
                    valid_ids.append(_get_first_token_id(remaining, model))
        if not current_output and not param_names:
            valid_ids.extend(vocab.get_exact_token_id("}"))
        return list(set(valid_ids))

    if state == JsonState.EXPECT_COLON_AFTER_PARAM_KEY:
        return vocab.get_exact_token_id(":")

    if state == JsonState.EXPECT_PARAM_VALUE:
        if param_type in ["number", "integer"]:
            number_valid_ids: list[int] = []
            if param_type == "integer":
                prefix_pattern = re.compile(r"\s*-?(?:0|[1-9]\d*)?")
                complete_pattern = re.compile(r"\s*-?(?:0|[1-9]\d*)")
            else:
                prefix_pattern = re.compile(
                    r"\s*-?(?:0(?:\.\d*)?|[1-9]\d*(?:\.\d*)?)?"
                )
                complete_pattern = re.compile(
                    r"\s*-?(?:0|[1-9]\d*)(?:\.\d+)?"
                )
            number_is_complete = bool(
                complete_pattern.fullmatch(current_output)
            )
            if len(current_output) < 18 or not number_is_complete:
                for token_id in vocab.get_all_token_ids():
                    token_str = vocab.token_id_to_string(token_id)
                    token_str = token_str.replace("Ġ", " ")
                    candidate = current_output + token_str
                    if (
                        token_str
                        and len(candidate) <= 18
                        and prefix_pattern.fullmatch(candidate)
                        and (
                            len(candidate) < 18
                            or complete_pattern.fullmatch(candidate)
                        )
                    ):
                        number_valid_ids.append(token_id)
            if number_is_complete:
                unwritten = [
                    name for name in param_names
                    if name not in written_params
                ]
                separator = "," if unwritten else "}"
                number_valid_ids.extend(
                    vocab.get_exact_token_id(separator)
                )
            return number_valid_ids

        if param_type == "boolean":
            valid_ids = []
            for candidate in ["true", "false"]:
                if candidate.startswith(current_output):
                    remaining = candidate[len(current_output):]
                    if remaining:
                        valid_ids.append(
                            _get_first_token_id(remaining, model)
                        )
            return list(set(valid_ids))

        if not current_output:
            return vocab.get_exact_token_id('"')
        return vocab.get_all_token_ids()

    if state == JsonState.EXPECT_COMMA_OR_CLOSE_PARAMS:
        unwritten = [p for p in param_names if p not in written_params]
        if unwritten:
            return vocab.get_exact_token_id(",")
        return vocab.get_exact_token_id("}")

    if state == JsonState.EXPECT_FINAL_CLOSE:
        return vocab.get_exact_token_id("}")

    return []

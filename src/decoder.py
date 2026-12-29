"""Decoder module for constrained JSON generation using the LLM."""

import numpy as np
import json
from typing import Any

from src.vocabulary import Vocabulary
from src.json_schema import JsonState, get_valid_tokens_for_state


NUMERIC_TYPES = ["number", "integer"]
NON_STRING_TYPES = ["number", "integer", "boolean"]


def _unescape_string_value(value: str) -> str:
    """Unescape quoted characters while preserving ordinary backslashes."""
    result = ""
    index = 0
    while index < len(value):
        if (value[index] == "\\" and index + 1 < len(value)
                and value[index + 1] in ['"', "\\"]):
            result += value[index + 1]
            index += 2
        else:
            result += value[index]
            index += 1
    return result


def decode(
    prompt: str,
    functions: list[dict],
    vocab: Vocabulary,
    model: Any,
) -> str:
    """Generate a constrained JSON function call from a language prompt.

    Args:
        prompt: The formatted prompt string to send to the LLM.
        functions: List of available function definitions.
        vocab: The vocabulary for token ID lookups.
        model: The LLM model instance from the SDK.
    Returns:
        A JSON string representing the function call.
    """
    function_names = [f["name"] for f in functions]
    state = JsonState.START
    json_output = ""
    current_output = ""
    chosen_function: dict = {}
    current_param_name = ""
    written_params: list[str] = []
    string_token_ids: list[int] = []
    max_tokens = 500
    token_count = 0

    input_ids = model.encode(prompt).flatten().tolist()

    while state != JsonState.DONE and token_count < max_tokens:
        logits = np.array(model.get_logits_from_input_ids(input_ids))

        valid_ids = get_valid_tokens_for_state(
            state=state,
            vocab=vocab,
            model=model,
            function_names=function_names,
            param_names=list(chosen_function.get("parameters", {}).keys()),
            param_type=chosen_function.get("parameters", {}).get(
                current_param_name, {}
            ).get("type", "string"),
            current_output=current_output,
            written_params=written_params,
        )
        mask = np.ones(len(logits), dtype=bool)
        mask[valid_ids] = False
        logits[mask] = -float('inf')

        next_token_id = int(np.argmax(logits))
        next_token_str = vocab.token_id_to_string(next_token_id)
        input_ids.append(next_token_id)

        param_type = chosen_function.get("parameters", {}).get(
            current_param_name, {}
        ).get("type", "string")
        if (state == JsonState.EXPECT_PARAM_VALUE
                and param_type in NUMERIC_TYPES):
            next_token_str = model.decode([next_token_id])
        in_string_value = (
            state == JsonState.EXPECT_PARAM_VALUE
            and param_type not in NON_STRING_TYPES
            and current_output.startswith('"')
        )
        string_ended = False
        if in_string_value:
            string_token_ids.append(next_token_id)
            current_output = model.decode(string_token_ids)
            close_pos = current_output.find('"', 1)
            while close_pos >= 0:
                slash_count = 0
                pos = close_pos - 1
                while pos >= 1 and current_output[pos] == "\\":
                    slash_count += 1
                    pos -= 1
                if slash_count % 2 == 0:
                    break
                close_pos = current_output.find('"', close_pos + 1)
            if close_pos >= 0:
                raw_value = current_output[1:close_pos]
                string_value = _unescape_string_value(raw_value)
                json_output += json.dumps(
                    string_value, ensure_ascii=False
                )[1:-1]
                json_output += '"'
                string_ended = True
        else:
            json_output += next_token_str
            current_output += next_token_str
            if (
                state == JsonState.EXPECT_PARAM_VALUE
                and param_type not in NON_STRING_TYPES
                and current_output == '"'
            ):
                string_token_ids = [next_token_id]
        token_count += 1

        if state == JsonState.START:
            state = JsonState.EXPECT_NAME_KEY
            current_output = ""

        elif state == JsonState.EXPECT_NAME_KEY:
            if current_output == '"name"':
                state = JsonState.EXPECT_COLON_AFTER_NAME_KEY
                current_output = ""

        elif state == JsonState.EXPECT_COLON_AFTER_NAME_KEY:
            state = JsonState.EXPECT_NAME_VALUE
            current_output = ""

        elif state == JsonState.EXPECT_NAME_VALUE:
            for name in function_names:
                if current_output == f'"{name}"':
                    chosen_function = next(
                        (f for f in functions if f["name"] == name),
                        {}
                    )
                    written_params = []
                    state = JsonState.EXPECT_COMMA_AFTER_NAME
                    current_output = ""
                    break

        elif state == JsonState.EXPECT_COMMA_AFTER_NAME:
            state = JsonState.EXPECT_PARAMETERS_KEY
            current_output = ""

        elif state == JsonState.EXPECT_PARAMETERS_KEY:
            if current_output == '"parameters"':
                state = JsonState.EXPECT_COLON_AFTER_PARAMETERS_KEY
                current_output = ""

        elif state == JsonState.EXPECT_COLON_AFTER_PARAMETERS_KEY:
            state = JsonState.EXPECT_PARAMETERS_OPEN_BRACE
            current_output = ""

        elif state == JsonState.EXPECT_PARAMETERS_OPEN_BRACE:
            state = JsonState.EXPECT_PARAM_KEY_OR_CLOSE
            current_output = ""

        elif state == JsonState.EXPECT_PARAM_KEY_OR_CLOSE:
            if next_token_str == "}":
                state = JsonState.EXPECT_FINAL_CLOSE
                current_output = ""
            else:
                for param in chosen_function.get("parameters", {}):
                    if current_output == f'"{param}"':
                        current_param_name = param
                        written_params.append(param)
                        state = JsonState.EXPECT_COLON_AFTER_PARAM_KEY
                        current_output = ""
                        break

        elif state == JsonState.EXPECT_COLON_AFTER_PARAM_KEY:
            state = JsonState.EXPECT_PARAM_VALUE
            current_output = ""
            string_token_ids = []

        elif state == JsonState.EXPECT_PARAM_VALUE:
            param_type = chosen_function.get("parameters", {}).get(
                current_param_name, {}
            ).get("type", "string")
            if param_type in NUMERIC_TYPES:
                if next_token_str in [",", "}"]:
                    unwritten = [
                        name for name in chosen_function.get(
                            "parameters", {}
                        )
                        if name not in written_params
                    ]
                    if next_token_str == "," and not unwritten:
                        raise ValueError(
                            "decoder offered a comma after the final parameter"
                        )
                    if next_token_str == "}" and unwritten:
                        raise ValueError(
                            "decoder closed parameters before all were written"
                        )
                    if next_token_str == "}":
                        state = JsonState.EXPECT_FINAL_CLOSE
                    else:
                        state = JsonState.EXPECT_PARAM_KEY_OR_CLOSE
                    current_output = ""
            elif param_type == "boolean":
                if current_output in ["true", "false"]:
                    state = JsonState.EXPECT_COMMA_OR_CLOSE_PARAMS
                    current_output = ""
            else:
                if string_ended:
                    state = JsonState.EXPECT_COMMA_OR_CLOSE_PARAMS
                    current_output = ""

        elif state == JsonState.EXPECT_COMMA_OR_CLOSE_PARAMS:
            unwritten = [
                name for name in chosen_function.get("parameters", {})
                if name not in written_params
            ]
            if next_token_str == "," and not unwritten:
                raise ValueError(
                    "decoder offered a comma after the final parameter"
                )
            if next_token_str == "}" and unwritten:
                raise ValueError(
                    "decoder closed parameters before all were written"
                )
            if next_token_str == "}":
                state = JsonState.EXPECT_FINAL_CLOSE
            else:
                state = JsonState.EXPECT_PARAM_KEY_OR_CLOSE
            current_output = ""

        elif state == JsonState.EXPECT_FINAL_CLOSE:
            state = JsonState.DONE
            current_output = ""

    if (
        state == JsonState.EXPECT_PARAM_VALUE
        and param_type not in NON_STRING_TYPES
        and string_token_ids
    ):
        raw_value = model.decode(string_token_ids)
        if raw_value.startswith('"'):
            raw_value = raw_value[1:]
        string_value = _unescape_string_value(raw_value)
        json_output += json.dumps(
            string_value, ensure_ascii=False
        )[1:-1]
        json_output += '"}}'

    return json_output

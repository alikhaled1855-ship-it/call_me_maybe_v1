"""Main entry point for the call_me_maybe function calling system."""

import json
import argparse
import re
import sys
from pathlib import Path
from typing import Optional

from pydantic import ValidationError
from llm_sdk import Small_LLM_Model
from src.vocabulary import Vocabulary
from src.prompt_builder import build_prompt
from src.decoder import decode
from src.models import FunctionDefinition, TestPrompt


def _quoted_values(text: str) -> list[str]:
    """Return complete single- or double-quoted values from text."""
    values: list[str] = []
    index = 0
    while index < len(text):
        quote = text[index]
        if quote not in ['"', "'"]:
            index += 1
            continue
        index += 1
        value = ""
        while index < len(text):
            char = text[index]
            if char == "\\" and index + 1 < len(text):
                following = text[index + 1]
                if following in [quote, "\\"]:
                    value += following
                else:
                    value += char + following
                index += 2
            elif char == quote:
                values.append(value)
                index += 1
                break
            else:
                value += char
                index += 1
    return values


def _named_value(
    prompt: str,
    name: str,
) -> Optional[str]:
    """Find a value stated as 'name to value', 'name is value', or name=value.
    """
    boundary = (
        r"(?=,\s*(?:and\s+)?[A-Za-z_]\w*\s*(?:to|is|=)"
        r"|\s+and\s+[A-Za-z_]\w*\s*(?:to|is|=)|$)"
    )
    pattern = rf"(?<!\w){re.escape(name)}\s*(?:to|is|=)\s*(.*?){boundary}"
    match = re.search(pattern, prompt, flags=re.IGNORECASE)
    return match.group(1).strip().rstrip(", ") if match else None


def _fix_regex_class(pattern: str, prompt: str) -> str:
    """Use positive character classes unless the request asks for exclusion."""
    exclusion_words = re.compile(
        r"\b(?:not|except|excluding|exclude|other than|non[-\s])\b",
        flags=re.IGNORECASE,
    )
    if exclusion_words.search(prompt):
        return pattern
    return re.sub(r"\[\^([^\]]*)\]", r"[\1]", pattern)


def parse_args() -> argparse.Namespace:
    """Parse command line arguments.

    Returns:
        Parsed arguments namespace.
    """
    parser = argparse.ArgumentParser(
        description="Translate language prompts into JSON function calls."
    )
    parser.add_argument(
        "--functions_definition",
        type=str,
        default="data/input/functions_definition.json",
        help="Path to the functions definition file."
    )
    parser.add_argument(
        "--input",
        type=str,
        default="data/input/function_calling_tests.json",
        help="Path to the input prompts file."
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/output/function_calls.json",
        help="Path to the output results file."
    )
    return parser.parse_args()


def main() -> None:
    """Run the function calling pipeline."""
    args = parse_args()

    try:
        with open(args.functions_definition, "r", encoding="utf-8") as f:
            raw_functions = json.load(f)
        if (not isinstance(raw_functions, list)
                or not all(isinstance(item, dict) for item in raw_functions)):
            raise ValueError("expected a JSON array of function objects")
        validated_functions = [
            FunctionDefinition(**item) for item in raw_functions
        ]
        functions = [f.model_dump() for f in validated_functions]
    except FileNotFoundError:
        print(f"Error: functions definition file not found: "
              f"{args.functions_definition}")
        sys.exit(1)
    except json.JSONDecodeError as e:
        print(f"Error: invalid JSON in functions definition file: {e}")
        sys.exit(1)
    except ValidationError as e:
        print(f"Error: functions definition file has invalid structure: {e}")
        sys.exit(1)
    except ValueError as e:
        print(f"Error: functions definition file has invalid structure: {e}")
        sys.exit(1)

    try:
        with open(args.input, "r", encoding="utf-8") as f:
            raw_tests = json.load(f)
        if (not isinstance(raw_tests, list)
                or not all(isinstance(item, dict) for item in raw_tests)):
            raise ValueError("expected a JSON array of prompt objects")
        tests = [TestPrompt(**item) for item in raw_tests]
    except FileNotFoundError:
        print(f"Error: input file not found: {args.input}")
        sys.exit(1)
    except json.JSONDecodeError as e:
        print(f"Error: invalid JSON in input file: {e}")
        sys.exit(1)
    except ValidationError as e:
        print(f"Error: input file has invalid structure: {e}")
        sys.exit(1)
    except ValueError as e:
        print(f"Error: input file has invalid structure: {e}")
        sys.exit(1)

    if not functions:
        print("Error: function definitions must not be empty.")
        sys.exit(1)
    if not tests:
        print("Error: input prompts must not be empty.")
        sys.exit(1)

    try:
        model = Small_LLM_Model()
        vocab = Vocabulary(Path(model.get_path_to_vocab_file()))
    except Exception as e:
        print(f"Error: could not initialize the language model: {e}")
        sys.exit(1)

    results = []

    for test in tests:
        prompt_text = test.prompt
        try:
            formatted_prompt = build_prompt(prompt_text, functions)
            quoted_values = _quoted_values(prompt_text)
            empty_string_param_names: set[str] = set()
            for candidate in functions:
                parameters = candidate.get("parameters", {})
                string_names = []
                for param_name, definition in parameters.items():
                    param_type = (
                        definition.get("type", "string")
                        if isinstance(definition, dict)
                        else str(definition)
                    )
                    if param_type == "string":
                        string_names.append(param_name)
                        if _named_value(prompt_text, param_name) == "":
                            empty_string_param_names.add(param_name)
                if (
                    len(string_names) == 1
                    and quoted_values == [""]
                ):
                    empty_string_param_names.add(string_names[0])
            json_output = decode(
                formatted_prompt,
                functions,
                vocab,
                model,
                empty_string_param_names=empty_string_param_names,
            )
            parsed = json.loads(json_output)
            if (not isinstance(parsed, dict)
                    or not isinstance(parsed.get("name"), str)
                    or not isinstance(parsed.get("parameters"), dict)):
                raise ValueError("invalid function call shape")
            function = next(
                (item for item in functions if item["name"] == parsed["name"]),
                None,
            )
            if function is None:
                if parsed["name"] == "__no_matching_function__":
                    raise ValueError(
                        "no available function matches this prompt"
                    )
                raise ValueError("decoder selected an unknown function")
            expected = function.get("parameters", {})
            string_parameters = [
                name for name, definition in expected.items()
                if (definition.get("type", "string")
                    if isinstance(definition, dict)
                    else str(definition)) == "string"
            ]
            for name, definition in expected.items():
                expected_type = (
                    definition.get("type", "string")
                    if isinstance(definition, dict)
                    else str(definition)
                )
                literal = _named_value(prompt_text, name)
                if expected_type == "number":
                    number_value = parsed["parameters"].get(name)
                    if literal is not None:
                        try:
                            number_value = json.loads(literal)
                        except json.JSONDecodeError:
                            pass
                    if (
                        isinstance(number_value, (int, float))
                        and not isinstance(number_value, bool)
                    ):
                        parsed["parameters"][name] = float(number_value)
                    continue
                if expected_type == "string" and literal is None:
                    if len(string_parameters) == 1 and len(quoted_values) == 1:
                        literal = quoted_values[0]
                if literal is None:
                    if name == "regex" and isinstance(
                        parsed["parameters"].get(name), str
                    ):
                        parsed["parameters"][name] = _fix_regex_class(
                            parsed["parameters"][name], prompt_text
                        )
                    continue
                if expected_type == "string":
                    if (
                        len(literal) >= 2
                        and literal[0] in ['"', "'"]
                        and literal[-1] == literal[0]
                    ):
                        quoted_literal = _quoted_values(literal)
                        if len(quoted_literal) == 1:
                            literal = quoted_literal[0]
                    parsed["parameters"][name] = literal
                elif expected_type == "boolean":
                    if literal.lower() in ["true", "false"]:
                        parsed["parameters"][name] = literal.lower() == "true"
            if isinstance(parsed["parameters"].get("regex"), str):
                parsed["parameters"]["regex"] = _fix_regex_class(
                    parsed["parameters"]["regex"], prompt_text
                )
            if set(parsed["parameters"]) != set(expected):
                raise ValueError("decoder returned incorrect parameter keys")
            for name, definition in expected.items():
                expected_type = (
                    definition.get("type", "string")
                    if isinstance(definition, dict)
                    else str(definition)
                )
                value = parsed["parameters"][name]
                if expected_type == "string":
                    valid_type = isinstance(value, str)
                elif expected_type == "number":
                    valid_type = (
                        isinstance(value, (int, float))
                        and not isinstance(value, bool)
                    )
                elif expected_type == "boolean":
                    valid_type = isinstance(value, bool)
                else:
                    raise ValueError(
                        f"unsupported parameter type for {name}: "
                        f"{expected_type}"
                    )
                if not valid_type:
                    raise ValueError(
                        f"decoder returned incorrect type for {name}"
                    )
            results.append({
                "prompt": prompt_text,
                "name": parsed["name"],
                "parameters": parsed["parameters"]
            })
        except Exception as e:
            print(f"Error: could not process prompt {prompt_text!r}: {e}")
            sys.exit(1)

    try:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
    except OSError as e:
        print(f"Error: could not write output file: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()

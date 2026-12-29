"""Main entry point for the call_me_maybe function calling system."""

import json
import argparse
import sys
from pathlib import Path

from pydantic import ValidationError
from llm_sdk import Small_LLM_Model
from src.vocabulary import Vocabulary
from src.prompt_builder import build_prompt
from src.decoder import decode
from src.models import FunctionDefinition, TestPrompt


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


def describe_error(error: ValidationError) -> str:
    """Turn a pydantic validation error into one short line.

    Args:
        error: The validation error raised by pydantic.

    Returns:
        The location and message of the first problem.
    """
    first = error.errors()[0]
    location = ".".join(str(part) for part in first["loc"])
    return f"field '{location}': {first['msg']}"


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
    except OSError as e:
        print(f"Error: could not read functions definition file: {e}")
        sys.exit(1)
    except json.JSONDecodeError as e:
        print(f"Error: invalid JSON in functions definition file: {e}")
        sys.exit(1)
    except ValidationError as e:
        print(f"Error: functions definition file has invalid structure: "
              f"{describe_error(e)}")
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
    except OSError as e:
        print(f"Error: could not read input file: {e}")
        sys.exit(1)
    except json.JSONDecodeError as e:
        print(f"Error: invalid JSON in input file: {e}")
        sys.exit(1)
    except ValidationError as e:
        print(f"Error: input file has invalid structure: "
              f"{describe_error(e)}")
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
    had_prompt_errors = False

    for test in tests:
        prompt_text = test.prompt
        try:
            formatted_prompt = build_prompt(prompt_text, functions)
            json_output = decode(formatted_prompt, functions, vocab, model)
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
                raise ValueError("decoder selected an unknown function")
            expected = function.get("parameters", {})
            if set(parsed["parameters"]) != set(expected):
                raise ValueError("decoder returned incorrect parameter keys")
            for name, definition in expected.items():
                expected_type = (
                    definition.get("type", "string")
                    if isinstance(definition, dict)
                    else str(definition)
                )
                value = parsed["parameters"][name]
                is_bool = isinstance(value, bool)
                if expected_type == "string":
                    valid_type = isinstance(value, str)
                elif expected_type == "number":
                    valid_type = (
                        isinstance(value, (int, float)) and not is_bool
                    )
                    if valid_type:
                        parsed["parameters"][name] = float(value)
                elif expected_type == "integer":
                    valid_type = isinstance(value, int) and not is_bool
                elif expected_type == "boolean":
                    valid_type = is_bool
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
            had_prompt_errors = True

    try:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
    except OSError as e:
        print(f"Error: could not write output file: {e}")
        sys.exit(1)

    if had_prompt_errors:
        sys.exit(1)


if __name__ == "__main__":
    main()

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


def main() -> None:
    """Run the function calling pipeline."""
    args = parse_args()

    try:
        with open(args.functions_definition, "r", encoding="utf-8") as f:
            raw_functions = json.load(f)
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

    try:
        with open(args.input, "r", encoding="utf-8") as f:
            raw_tests = json.load(f)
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
        formatted_prompt = build_prompt(prompt_text, functions)
        json_output = decode(formatted_prompt, functions, vocab, model)
        try:
            parsed = json.loads(json_output)
            if (not isinstance(parsed, dict)
                    or not isinstance(parsed.get("name"), str)
                    or not isinstance(parsed.get("parameters"), dict)):
                raise ValueError("invalid function call shape")
            results.append({
                "prompt": prompt_text,
                "name": parsed["name"],
                "parameters": parsed["parameters"]
            })
        except (json.JSONDecodeError, KeyError, ValueError):
            results.append({
                "prompt": prompt_text,
                "name": "",
                "parameters": {}
            })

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

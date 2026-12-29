"""Prompt builder module for formatting LLM input prompts."""

from typing import Any


def build_prompt(prompt: str, functions: list[dict[str, Any]]) -> str:
    """Build a formatted prompt for the LLM from a user request and functions.

    Args:
        prompt: The user's natural language request.
        functions: List of available function definitions.

    Returns:
        A formatted prompt string ready to be encoded.
    """
    function_lines = []

    for func in functions:
        name = func["name"]
        description = func.get("description", "")
        params = func.get("parameters", {})

        param_parts = []
        for param_name, param_info in params.items():
            if isinstance(param_info, dict):
                param_type = param_info.get("type", "string")
            else:
                param_type = str(param_info)
            param_parts.append(f"{param_name}: {param_type}")

        params_str = ", ".join(param_parts)
        function_lines.append(
            f"{name}({params_str})\n  Description: {description}"
        )

    function_lines.append(
        "__no_matching_function__()\n  Description: Use only when no "
        "listed function can perform the requested operation."
    )
    functions_text = "\n\n".join(function_lines)

    return (
        "You are a function calling assistant. Given a user request, "
        "output a JSON function call with the correct function name and "
        "parameter values inferred from the request.\n"
        "If no available function can handle the request, select "
        "\"__no_matching_function__\" with empty parameters.\n"
        "Output only a JSON object with \"name\" and \"parameters\" keys. "
        "Use the function descriptions and parameter types to select the "
        "function that performs the requested operation. Match the operation "
        "and every argument to the request; do not choose an unrelated "
        "function. Copy numeric arguments accurately, including a leading "
        "minus sign and decimal fraction, and preserve string content. "
        "Regex values are patterns, not sample text: use a digit pattern "
        "such as \\d+ for one or more digits and a character class such as "
        "[abc] for one character from a set. "
        "Square brackets make a regex character class; without them, a "
        "sequence is treated as literal text. "
        "String parameters must preserve the full requested content. Escape "
        "embedded quotes and backslashes with JSON escapes, and close the "
        "string only after its full content. Represent an empty string with "
        "no content between its quote delimiters.\n\n"
        f"Available functions:\n\n{functions_text}\n\n"
        f"User request: {prompt}\n"
        "JSON:"
    )

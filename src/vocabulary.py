"""Vocabulary module for mapping token IDs to strings and vice versa."""

import json
from pydantic import BaseModel
from pathlib import Path


class Vocabulary(BaseModel):
    """Handles token ID to string mapping for the LLM vocabulary."""

    token_to_id: dict[str, int]
    id_to_token: dict[int, str]

    def __init__(self, vocab_path: Path) -> None:
        """Load the vocabulary file from the given path.

        Args:
            vocab_path: Path to the vocabulary JSON file.
        """
        with open(vocab_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        super().__init__(token_to_id=data,
                         id_to_token={v: k for k, v in data.items()})

    def token_id_to_string(self, token_id: int) -> str:
        """Convert a token ID to its string representation.

        Args:
            token_id: The token ID to look up.

        Returns:
            The string representation of the token.
        """
        return self.id_to_token.get(token_id, "")

    def string_to_token_ids(self, text: str) -> list[int]:
        """Convert a string to a list of token IDs that start with it.

        Args:
            text: The string to look up.

        Returns:
            A list of token IDs whose text starts with the given string.
        """
        return [
            token_id
            for token, token_id in self.token_to_id.items()
            if token.startswith(text)
        ]

    def get_exact_token_id(self, text: str) -> list[int]:
        """Return token IDs that exactly match the given text.

        Args:
            text: The exact text to match.

        Returns:
            A list containing the token ID if found, otherwise empty list.
        """
        token_id = self.token_to_id.get(text)
        if token_id is not None:
            return [token_id]
        return []

    def get_all_token_ids(self) -> list[int]:
        """Return all token IDs in the vocabulary.

        Returns:
            A list of all token IDs.
        """
        return list(self.id_to_token.keys())

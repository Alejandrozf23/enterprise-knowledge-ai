from typing import Protocol


class TokenCounter(Protocol):
    def count(self, text: str) -> int: ...


class WordCounter:
    """Offline proxy only; not a model tokenizer."""

    def count(self, text: str) -> int:
        return len(text.split())


def count_checked(counter: TokenCounter, text: str) -> int:
    value = counter.count(text)
    if type(value) is not int or value < 0 or (text and value == 0):
        raise ValueError("Invalid token count")
    return value
